import pytest
import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from triton_halo.tma import supports_tma, tile_descriptor

pytestmark = pytest.mark.skipif(not supports_tma(), reason="needs a GPU with TMA (sm_90 or newer)")

# The innermost TMA coordinate must be a multiple of 16 bytes, so an fp32 tile loads AX = 4 halo columns per side even
# when the filter radius is smaller, and windows start at column AX.
AX = 4


@triton.jit
def _copy_window(desc, y_ptr, H, W, sy, R: tl.constexpr, AX: tl.constexpr, BH: tl.constexpr, BW: tl.constexpr):
    # One TMA copy brings the block and its halo; out-of-bounds rows and columns arrive as zeros.
    y0 = tl.program_id(0) * BH
    x0 = tl.program_id(1) * BW
    t = tl.halo.load_tma(desc, [y0 - R, x0 - AX], [BH + 2 * R, BW + 2 * AX], tl.float32)
    v = t.window([R, AX], [BH, BW])
    oy = y0 + tl.arange(0, BH)[:, None]
    ox = x0 + tl.arange(0, BW)[None, :]
    tl.store(y_ptr + oy * sy + ox, v, mask=(oy < H) & (ox < W))


@triton.jit
def _box_sum3(desc, y_ptr, H, W, sy, AX: tl.constexpr, BH: tl.constexpr, BW: tl.constexpr):
    # 3x3 box sum from one zero-padded TMA tile: nine overlapping, unaligned windows.
    y0 = tl.program_id(0) * BH
    x0 = tl.program_id(1) * BW
    t = tl.halo.load_tma(desc, [y0 - 1, x0 - AX], [BH + 2, BW + 2 * AX], tl.float32)
    acc = tl.zeros([BH, BW], tl.float32)
    for dy in tl.static_range(3):
        for dx in tl.static_range(3):
            acc += t.window([dy, AX - 1 + dx], [BH, BW])
    oy = y0 + tl.arange(0, BH)[:, None]
    ox = x0 + tl.arange(0, BW)[None, :]
    tl.store(y_ptr + oy * sy + ox, acc, mask=(oy < H) & (ox < W))


@triton.jit
def _sum_rows(desc, y_ptr, W, AX: tl.constexpr, BW: tl.constexpr, STEPS: tl.constexpr):
    # One mbarrier reused across a loop with alternating phase parity, refilling the same tile each step.
    x0 = tl.program_id(0) * BW
    t = tl.halo.alloc([1, BW + 2 * AX], tl.float32)
    bar = tl.halo.barrier()
    acc = tl.zeros([BW], tl.float32)
    for i in range(STEPS):
        t.load_tma(desc, [i, x0 - AX], bar=bar, phase=i & 1)
        acc += t.window([0, AX], [1, BW]).reshape([BW])
        tl.debug_barrier()  # every thread has read the tile before the next copy overwrites it
    ox = x0 + tl.arange(0, BW)
    tl.store(y_ptr + ox, acc, mask=ox < W)


def _image(H, W):
    # Row stride padded to 16 bytes, as TMA requires; the view itself is H x W.
    return torch.randn(H, -(-W // 4) * 4, device="cuda")[:, :W]


@pytest.mark.parametrize("shape", [(64, 128), (37, 101)])
def test_tma_halo_window(shape):
    H, W = shape
    R, BH, BW = 2, 16, 32
    x = _image(H, W)
    desc = tile_descriptor(x, [BH + 2 * R, BW + 2 * AX])
    y = torch.empty(H, W, device="cuda")
    _copy_window[(triton.cdiv(H, BH), triton.cdiv(W, BW))](desc, y, H, W, y.stride(0), R, AX, BH, BW)
    torch.testing.assert_close(y, x)


@pytest.mark.parametrize("shape", [(64, 128), (37, 101)])
def test_tma_zero_padding(shape):
    H, W = shape
    BH, BW = 16, 32
    x = _image(H, W)
    desc = tile_descriptor(x, [BH + 2, BW + 2 * AX])
    y = torch.empty(H, W, device="cuda")
    _box_sum3[(triton.cdiv(H, BH), triton.cdiv(W, BW))](desc, y, H, W, y.stride(0), AX, BH, BW)
    ref = F.conv2d(
        F.pad(x, (1, 1, 1, 1))[None, None].double(), torch.ones(1, 1, 3, 3, device="cuda", dtype=torch.double))[0, 0]
    torch.testing.assert_close(y, ref.float(), atol=1e-5, rtol=1e-5)


def test_tma_reused_barrier():
    H, W, BW, steps = 40, 96, 32, 9
    x = _image(H, W)
    desc = tile_descriptor(x, [1, BW + 2 * AX])
    y = torch.empty(W, device="cuda")
    _sum_rows[(triton.cdiv(W, BW), )](desc, y, W, AX, BW, steps)
    torch.testing.assert_close(y, x[:steps].sum(0), atol=1e-5, rtol=1e-5)


def test_tma_rejects_unaligned_inner_coordinate():

    @triton.jit
    def bad(desc):
        tl.halo.load_tma(desc, [0, 2], [8, 8], tl.float32)

    desc = tile_descriptor(_image(16, 16), [8, 8])
    with pytest.raises(Exception, match="multiple of 16 bytes"):
        bad[(1, )](desc)
