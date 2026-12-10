"""Convolutions.

* :func:`conv2d` - NHWC implicit-GEMM convolution on tensor cores. Each
  program loads one input tile (with its halo) per channel chunk and feeds
  every filter tap to ``tl.dot`` as a window of that tile: the ``[TH, TW, BK]``
  window *is* the im2col operand, so no im2col matrix is ever formed and each
  input element is read from global memory once per output-channel block
  instead of ``KH * KW`` times.
* :func:`depthwise_conv2d` - NHWC depthwise convolution (MobileNet-style).
* :func:`conv1d` - single-channel 1-D convolution, tile-parallel.
* :func:`paper_conv1d` - the two kernels of Goel et al., "Accelerating Triton
  convolutions by exposing Shared Memory to the Programmer" (HiPCW 2025),
  reproduced verbatim with ``tl.use_smem`` / ``tl.load_smem``.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from ._common import check_impl, launch_fitting

__all__ = ["conv2d", "depthwise_conv2d", "conv1d", "paper_conv1d", "paper_conv2d", "prepare_conv2d_weight"]

# -----------------------------------------------------------------------------
# conv2d (NHWC, implicit GEMM)
# -----------------------------------------------------------------------------


@triton.jit
def _epilogue(acc, b_ptr, y_ptr, n, oh0, ow0, k0, OH, OW, K, syn, syh, syw, TH: tl.constexpr, TW: tl.constexpr,
              BN: tl.constexpr, HAS_BIAS: tl.constexpr, RELU: tl.constexpr):
    rk = k0 + tl.arange(0, BN)
    if HAS_BIAS:
        acc += tl.load(b_ptr + rk, mask=rk < K, other=0.0).to(tl.float32)[None, :]
    if RELU:
        acc = tl.maximum(acc, 0.0)
    m = tl.arange(0, TH * TW)
    oh = oh0 + m // TW
    ow = ow0 + m % TW
    ptrs = y_ptr + n.to(tl.int64) * syn + (oh * syh + ow * syw)[:, None] + rk[None, :]
    mask = ((oh < OH) & (ow < OW))[:, None] & (rk < K)[None, :]
    tl.store(ptrs, acc.to(y_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _conv2d_taps(t, c0, acc, w_ptr, rc, rk, C, K, KH: tl.constexpr, KW: tl.constexpr, SH: tl.constexpr,
                 SW: tl.constexpr, DH: tl.constexpr, DW: tl.constexpr, TH: tl.constexpr, TW: tl.constexpr,
                 BK: tl.constexpr):
    # Every tap reads its im2col operand as a window of the same tile.
    for ky in tl.static_range(KH):
        for kx in tl.static_range(KW):
            a = t.window([ky * DH, kx * DW, 0], [TH, TW, BK], strides=[SH, SW, 1], reshape=[TH * TW, BK])
            w_rows = (ky * KW + kx) * C + c0 + rc
            b = tl.load(w_ptr + w_rows[:, None] * K + rk[None, :], mask=((c0 + rc) < C)[:, None] & (rk < K)[None, :],
                        other=0.0)
            acc = tl.dot(a, b, acc)
    return acc


@triton.jit
def _conv2d_halo(x_ptr, w_ptr, b_ptr, y_ptr, H, W, C, K, OH, OW, sxn, sxh, sxw, syn, syh, syw, KH: tl.constexpr,
                 KW: tl.constexpr, SH: tl.constexpr, SW: tl.constexpr, PH: tl.constexpr, PW: tl.constexpr,
                 DH: tl.constexpr, DW: tl.constexpr, TH: tl.constexpr, TW: tl.constexpr, BN: tl.constexpr,
                 BK: tl.constexpr, CPAD: tl.constexpr, HAS_BIAS: tl.constexpr, RELU: tl.constexpr):
    pid_s = tl.program_id(0)
    k0 = tl.program_id(1) * BN
    n = tl.program_id(2)
    tiles_w = tl.cdiv(OW, TW)
    oh0 = (pid_s // tiles_w) * TH
    ow0 = (pid_s % tiles_w) * TW
    IH: tl.constexpr = (TH - 1) * SH + (KH - 1) * DH + 1
    IW: tl.constexpr = (TW - 1) * SW + (KW - 1) * DW + 1
    x_base = x_ptr + n.to(tl.int64) * sxn
    ih0 = oh0 * SH - PH
    iw0 = ow0 * SW - PW
    rc = tl.arange(0, BK)
    rk = k0 + tl.arange(0, BN)
    acc = tl.zeros([TH * TW, BN], tl.float32)
    # Two tiles, so the copy of the next channel chunk overlaps the MMAs on the current one. They are separate
    # allocations, unrolled by hand, so barrier insertion can tell that filling one never races reads of the other.
    ta = tl.halo.alloc([IH, IW, BK], x_ptr.dtype.element_ty, pad=CPAD)
    tb = tl.halo.alloc([IH, IW, BK], x_ptr.dtype.element_ty, pad=CPAD)
    ta.load(x_base, origin=[ih0, iw0, 0], bounds=[H, W, C], strides=[sxh, sxw, 1], wait=False)
    for c0 in range(0, C, 2 * BK):
        tl.halo.wait()  # ta holds chunk c0, and nobody reads tb any more
        if c0 + BK < C:
            tb.load(x_base, origin=[ih0, iw0, c0 + BK], bounds=[H, W, C], strides=[sxh, sxw, 1], wait=False)
        acc = _conv2d_taps(ta, c0, acc, w_ptr, rc, rk, C, K, KH, KW, SH, SW, DH, DW, TH, TW, BK)
        tl.halo.wait()  # tb holds chunk c0 + BK, and nobody reads ta any more
        if c0 + 2 * BK < C:
            ta.load(x_base, origin=[ih0, iw0, c0 + 2 * BK], bounds=[H, W, C], strides=[sxh, sxw, 1], wait=False)
        if c0 + BK < C:
            acc = _conv2d_taps(tb, c0 + BK, acc, w_ptr, rc, rk, C, K, KH, KW, SH, SW, DH, DW, TH, TW, BK)
    _epilogue(acc, b_ptr, y_ptr, n, oh0, ow0, k0, OH, OW, K, syn, syh, syw, TH, TW, BN, HAS_BIAS, RELU)


@triton.jit
def _conv2d_triton(x_ptr, w_ptr, b_ptr, y_ptr, H, W, C, K, OH, OW, sxn, sxh, sxw, syn, syh, syw, KH: tl.constexpr,
                   KW: tl.constexpr, SH: tl.constexpr, SW: tl.constexpr, PH: tl.constexpr, PW: tl.constexpr,
                   DH: tl.constexpr, DW: tl.constexpr, TH: tl.constexpr, TW: tl.constexpr, BN: tl.constexpr,
                   BK: tl.constexpr, CPAD: tl.constexpr, HAS_BIAS: tl.constexpr, RELU: tl.constexpr):
    """Stock Triton implicit GEMM: the im2col operand of every tap is gathered
    from global memory with masked loads."""
    pid_s = tl.program_id(0)
    k0 = tl.program_id(1) * BN
    n = tl.program_id(2)
    tiles_w = tl.cdiv(OW, TW)
    oh0 = (pid_s // tiles_w) * TH
    ow0 = (pid_s % tiles_w) * TW
    x_base = x_ptr + n.to(tl.int64) * sxn
    m = tl.arange(0, TH * TW)
    oh = oh0 + m // TW
    ow = ow0 + m % TW
    rc = tl.arange(0, BK)
    rk = k0 + tl.arange(0, BN)
    acc = tl.zeros([TH * TW, BN], tl.float32)
    for c0 in range(0, C, BK):
        for ky in tl.static_range(KH):
            for kx in tl.static_range(KW):
                ih = oh * SH - PH + ky * DH
                iw = ow * SW - PW + kx * DW
                a_mask = ((ih >= 0) & (ih < H) & (iw >= 0) & (iw < W))[:, None] & ((c0 + rc) < C)[None, :]
                a = tl.load(x_base + (ih * sxh + iw * sxw)[:, None] + (c0 + rc)[None, :], mask=a_mask, other=0.0)
                w_rows = (ky * KW + kx) * C + c0 + rc
                b = tl.load(w_ptr + w_rows[:, None] * K + rk[None, :],
                            mask=((c0 + rc) < C)[:, None] & (rk < K)[None, :], other=0.0)
                acc = tl.dot(a, b, acc)
    _epilogue(acc, b_ptr, y_ptr, n, oh0, ow0, k0, OH, OW, K, syn, syh, syw, TH, TW, BN, HAS_BIAS, RELU)


def prepare_conv2d_weight(weight: torch.Tensor) -> torch.Tensor:
    """``[K, C, KH, KW]`` (PyTorch layout) -> ``[KH, KW, C, K]`` contiguous."""
    return weight.permute(2, 3, 1, 0).contiguous()


def _pair(v):
    return (v, v) if isinstance(v, int) else tuple(v)


# Shared memory the halo kernel may spend on its two input tiles. The rest of a consumer GPU's ~100 KB goes to the
# pipelined weight tiles.
_TILE_BUDGET = 48 * 1024


def _conv2d_config(C, K, OW, KH, KW, SH, SW, DH, DW, elem_bytes):
    BK = 32 if C >= 32 else 16
    BN = 64 if K >= 64 else max(16, triton.next_power_of_2(K))
    TW = 16 if OW >= 16 else 8
    TH = 128 // TW

    def tiles_bytes(TH, TW, BK):
        IH = (TH - 1) * SH + (KH - 1) * DH + 1
        IW = (TW - 1) * SW + (KW - 1) * DW + 1
        return 2 * IH * IW * (BK + 8) * elem_bytes

    # Strided and large-kernel convolutions read a bigger input tile per output tile: shrink until both fit.
    while tiles_bytes(TH, TW, BK) > _TILE_BUDGET and BK > 16:
        BK //= 2
    while tiles_bytes(TH, TW, BK) > _TILE_BUDGET and TH * TW > 64:
        TH //= 2
    return TH, TW, BN, BK


def conv2d(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None = None, stride=1, padding=0, dilation=1,
           relu: bool = False, impl: str = "halo", weight_prepared: bool = False, config=None) -> torch.Tensor:
    """2-D convolution of an NHWC tensor.

    :param x: ``[N, H, W, C]`` input (fp16 or bf16), channels contiguous. A
        ``channels_last`` NCHW tensor can be passed as ``x.permute(0, 2, 3, 1)``.
    :param weight: ``[K, C, KH, KW]`` (PyTorch layout), or ``[KH, KW, C, K]``
        with ``weight_prepared=True``.
    :param relu: fuse a ReLU after the bias.
    :returns: ``[N, OH, OW, K]``.
    """
    check_impl(impl)
    N, H, W, C = x.shape
    w = weight if weight_prepared else prepare_conv2d_weight(weight)
    KH, KW, Cw, K = w.shape
    if Cw != C:
        raise ValueError(f"input has {C} channels but the weight expects {Cw}")
    if x.stride(3) != 1:
        raise ValueError("x must be channels-contiguous (NHWC)")
    SH, SW = _pair(stride)
    PH, PW = _pair(padding)
    DH, DW = _pair(dilation)
    OH = (H + 2 * PH - DH * (KH - 1) - 1) // SH + 1
    OW = (W + 2 * PW - DW * (KW - 1) - 1) // SW + 1
    y = torch.empty((N, OH, OW, K), device=x.device, dtype=x.dtype)
    TH, TW, BN, BK = config or _conv2d_config(C, K, OW, KH, KW, SH, SW, DH, DW, x.element_size())
    grid = (triton.cdiv(OH, TH) * triton.cdiv(OW, TW), triton.cdiv(K, BN), N)
    kernel = _conv2d_halo if impl == "halo" else _conv2d_triton
    launch_fitting(kernel, grid, x, w, bias if bias is not None else w, y, H, W, C, K, OH, OW, x.stride(0), x.stride(1),
                   x.stride(2), y.stride(0), y.stride(1), y.stride(2), KH, KW, SH, SW, PH, PW, DH, DW, TH, TW, BN, BK,
                   8, bias is not None, relu, num_warps=4, num_stages=2)
    return y


# -----------------------------------------------------------------------------
# Depthwise conv2d (NHWC)
# -----------------------------------------------------------------------------


@triton.jit
def _dwconv_halo(x_ptr, w_ptr, b_ptr, y_ptr, H, W, C, OH, OW, sxn, sxh, sxw, syn, syh, syw, KH: tl.constexpr,
                 KW: tl.constexpr, SH: tl.constexpr, SW: tl.constexpr, PH: tl.constexpr, PW: tl.constexpr,
                 TH: tl.constexpr, TW: tl.constexpr, BC: tl.constexpr, HAS_BIAS: tl.constexpr, RELU: tl.constexpr):
    pid_s = tl.program_id(0)
    c0 = tl.program_id(1) * BC
    n = tl.program_id(2)
    tiles_w = tl.cdiv(OW, TW)
    oh0 = (pid_s // tiles_w) * TH
    ow0 = (pid_s % tiles_w) * TW
    IH: tl.constexpr = (TH - 1) * SH + KH
    IW: tl.constexpr = (TW - 1) * SW + KW
    rc = c0 + tl.arange(0, BC)
    t = tl.halo.load(x_ptr + n.to(tl.int64) * sxn, origin=[oh0 * SH - PH, ow0 * SW - PW, c0], shape=[IH, IW, BC],
                     bounds=[H, W, C], strides=[sxh, sxw, 1], padding="zero")
    acc = tl.zeros([TH, TW, BC], tl.float32)
    for ky in tl.static_range(KH):
        for kx in tl.static_range(KW):
            w = tl.load(w_ptr + (ky * KW + kx) * C + rc, mask=rc < C, other=0.0).to(tl.float32)
            acc += t.window([ky, kx, 0], [TH, TW, BC], strides=[SH, SW, 1]).to(tl.float32) * w[None, None, :]
    if HAS_BIAS:
        acc += tl.load(b_ptr + rc, mask=rc < C, other=0.0).to(tl.float32)[None, None, :]
    if RELU:
        acc = tl.maximum(acc, 0.0)
    oh = oh0 + tl.arange(0, TH)[:, None, None]
    ow = ow0 + tl.arange(0, TW)[None, :, None]
    ptrs = y_ptr + n.to(tl.int64) * syn + oh * syh + ow * syw + rc[None, None, :]
    tl.store(ptrs, acc.to(y_ptr.dtype.element_ty), mask=(oh < OH) & (ow < OW) & (rc < C)[None, None, :])


@triton.jit
def _dwconv_triton(x_ptr, w_ptr, b_ptr, y_ptr, H, W, C, OH, OW, sxn, sxh, sxw, syn, syh, syw, KH: tl.constexpr,
                   KW: tl.constexpr, SH: tl.constexpr, SW: tl.constexpr, PH: tl.constexpr, PW: tl.constexpr,
                   TH: tl.constexpr, TW: tl.constexpr, BC: tl.constexpr, HAS_BIAS: tl.constexpr, RELU: tl.constexpr):
    pid_s = tl.program_id(0)
    c0 = tl.program_id(1) * BC
    n = tl.program_id(2)
    tiles_w = tl.cdiv(OW, TW)
    oh0 = (pid_s // tiles_w) * TH
    ow0 = (pid_s % tiles_w) * TW
    rc = c0 + tl.arange(0, BC)
    oh = oh0 + tl.arange(0, TH)[:, None, None]
    ow = ow0 + tl.arange(0, TW)[None, :, None]
    x_base = x_ptr + n.to(tl.int64) * sxn
    acc = tl.zeros([TH, TW, BC], tl.float32)
    for ky in tl.static_range(KH):
        for kx in tl.static_range(KW):
            ih = oh * SH - PH + ky
            iw = ow * SW - PW + kx
            m = (ih >= 0) & (ih < H) & (iw >= 0) & (iw < W) & (rc < C)[None, None, :]
            v = tl.load(x_base + ih * sxh + iw * sxw + rc[None, None, :], mask=m, other=0.0).to(tl.float32)
            w = tl.load(w_ptr + (ky * KW + kx) * C + rc, mask=rc < C, other=0.0).to(tl.float32)
            acc += v * w[None, None, :]
    if HAS_BIAS:
        acc += tl.load(b_ptr + rc, mask=rc < C, other=0.0).to(tl.float32)[None, None, :]
    if RELU:
        acc = tl.maximum(acc, 0.0)
    ptrs = y_ptr + n.to(tl.int64) * syn + oh * syh + ow * syw + rc[None, None, :]
    tl.store(ptrs, acc.to(y_ptr.dtype.element_ty), mask=(oh < OH) & (ow < OW) & (rc < C)[None, None, :])


def depthwise_conv2d(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None = None, stride=1, padding=0,
                     relu: bool = False, impl: str = "halo") -> torch.Tensor:
    """Depthwise 2-D convolution of an NHWC tensor.

    :param x: ``[N, H, W, C]``.
    :param weight: ``[C, 1, KH, KW]`` (PyTorch layout for ``groups=C``).
    """
    check_impl(impl)
    N, H, W, C = x.shape
    Cw, one, KH, KW = weight.shape
    if Cw != C or one != 1:
        raise ValueError("weight must have shape [C, 1, KH, KW]")
    SH, SW = _pair(stride)
    PH, PW = _pair(padding)
    OH = (H + 2 * PH - KH) // SH + 1
    OW = (W + 2 * PW - KW) // SW + 1
    w = weight[:, 0].permute(1, 2, 0).contiguous()  # [KH, KW, C]
    y = torch.empty((N, OH, OW, C), device=x.device, dtype=x.dtype)
    BC = min(64, triton.next_power_of_2(C))
    TW = 8 if OW >= 8 else 4
    TH = 8
    grid = (triton.cdiv(OH, TH) * triton.cdiv(OW, TW), triton.cdiv(C, BC), N)
    kernel = _dwconv_halo if impl == "halo" else _dwconv_triton
    kernel[grid](x, w, bias if bias is not None else w, y, H, W, C, OH, OW, x.stride(0), x.stride(1), x.stride(2),
                 y.stride(0), y.stride(1), y.stride(2), KH, KW, SH, SW, PH, PW, TH, TW, BC, bias is not None, relu,
                 num_warps=4)
    return y


# -----------------------------------------------------------------------------
# conv1d
# -----------------------------------------------------------------------------


@triton.jit
def _conv1d_halo(x_ptr, w_ptr, y_ptr, L, OL, K: tl.constexpr, S: tl.constexpr, BLOCK: tl.constexpr):
    o0 = tl.program_id(0) * BLOCK
    t = tl.halo.load(x_ptr, origin=[o0 * S], shape=[(BLOCK - 1) * S + K], bounds=[L], strides=[1])
    acc = tl.zeros([BLOCK], tl.float32)
    for k in tl.static_range(K):
        acc += tl.load(w_ptr + k) * t.window([k], [BLOCK], strides=[S]).to(tl.float32)
    o = o0 + tl.arange(0, BLOCK)
    tl.store(y_ptr + o, acc.to(y_ptr.dtype.element_ty), mask=o < OL)


@triton.jit
def _conv1d_triton(x_ptr, w_ptr, y_ptr, L, OL, K: tl.constexpr, S: tl.constexpr, BLOCK: tl.constexpr):
    o = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    acc = tl.zeros([BLOCK], tl.float32)
    for k in tl.static_range(K):
        i = o * S + k
        acc += tl.load(w_ptr + k) * tl.load(x_ptr + i, mask=i < L, other=0.0).to(tl.float32)
    tl.store(y_ptr + o, acc.to(y_ptr.dtype.element_ty), mask=o < OL)


def conv1d(x: torch.Tensor, weight: torch.Tensor, stride: int = 1, impl: str = "halo",
           block: int = 256) -> torch.Tensor:
    """Valid (unpadded) 1-D correlation of a signal with ``weight``, like
    ``torch.nn.functional.conv1d`` on one channel."""
    check_impl(impl)
    L, K = x.numel(), weight.numel()
    OL = (L - K) // stride + 1
    y = torch.empty(OL, device=x.device, dtype=x.dtype)
    w = weight.to(device=x.device, dtype=torch.float32).contiguous()
    kernel = _conv1d_halo if impl == "halo" else _conv1d_triton
    kernel[(triton.cdiv(OL, block), )](x, w, y, L, OL, K, stride, block, num_warps=4)
    return y


# -----------------------------------------------------------------------------
# The paper's kernels (Figures 2 and 3), unchanged
# -----------------------------------------------------------------------------


@triton.jit
def paper_conv_kernel(tensor_ptr, kernel_ptr, output_ptr, KERNEL_SIZE: tl.constexpr, STRIDE: tl.constexpr,
                      NUM_ITERS: tl.constexpr):
    offset = tl.arange(0, KERNEL_SIZE)
    kernel = tl.load(kernel_ptr + offset)

    for j in tl.static_range(NUM_ITERS):
        col = j * STRIDE
        tensor_offset = col + offset
        tensor = tl.load(tensor_ptr + tensor_offset)

        output_patch = kernel * tensor
        output = tl.sum(output_patch)
        tl.store(output_ptr + j, output)


@triton.jit
def paper_fast_conv_kernel(tensor_ptr, kernel_ptr, output_ptr, TENSOR_SIZE: tl.constexpr, KERNEL_SIZE: tl.constexpr,
                           STRIDE: tl.constexpr, NUM_ITERS: tl.constexpr):
    offset = tl.arange(0, KERNEL_SIZE)
    kernel = tl.load(kernel_ptr + offset)

    tl.use_smem()
    tensor = tl.load(tensor_ptr + tl.arange(0, TENSOR_SIZE))
    tl.default_smem()

    for j in tl.static_range(NUM_ITERS):
        col = j * STRIDE
        tensor_smem = tl.load_smem(tensor, [col], [KERNEL_SIZE])

        output_patch = kernel * tensor_smem
        output = tl.sum(output_patch)
        tl.store(output_ptr + j, output)


# The paper leaves nD convolution as future work: its subviews split one dimension. These two kernels are the 2-D
# version of Figures 2 and 3, written with the same hints. Each program computes a [BH, BW] output tile. The hinted
# kernel loads the tile's [BH + K - 1, BW + K - 1] input window (inside a power-of-two [TH, TW] tensor) into shared
# memory once and reads every one of the K * K taps from it with a 2-D load_smem.


@triton.jit
def paper_conv2d_kernel(x_ptr, w_ptr, y_ptr, H, W, K: tl.constexpr, BH: tl.constexpr, BW: tl.constexpr):
    y0 = tl.program_id(0) * BH
    x0 = tl.program_id(1) * BW
    plane = tl.program_id(2).to(tl.int64) * H * W
    rows = y0 + tl.arange(0, BH)[:, None]
    cols = x0 + tl.arange(0, BW)[None, :]
    acc = tl.zeros([BH, BW], tl.float32)
    for dy in tl.static_range(K):
        for dx in tl.static_range(K):
            r = rows + (dy - K // 2)
            c = cols + (dx - K // 2)
            tap = tl.load(x_ptr + plane + r * W + c, mask=(r >= 0) & (r < H) & (c >= 0) & (c < W), other=0.0)
            acc += tl.load(w_ptr + dy * K + dx) * tap
    tl.store(y_ptr + plane + rows * W + cols, acc, mask=(rows < H) & (cols < W))


@triton.jit
def paper_fast_conv2d_kernel(x_ptr, w_ptr, y_ptr, H, W, K: tl.constexpr, BH: tl.constexpr, BW: tl.constexpr,
                             TH: tl.constexpr, TW: tl.constexpr):
    y0 = tl.program_id(0) * BH
    x0 = tl.program_id(1) * BW
    plane = tl.program_id(2).to(tl.int64) * H * W
    ty = tl.arange(0, TH)[:, None]
    tx = tl.arange(0, TW)[None, :]
    r = y0 - K // 2 + ty
    c = x0 - K // 2 + tx
    window = (ty < BH + K - 1) & (tx < BW + K - 1)  # the rest of the power-of-two tensor is never read

    tl.use_smem()
    tile = tl.load(x_ptr + plane + r * W + c, mask=window & (r >= 0) & (r < H) & (c >= 0) & (c < W), other=0.0)
    tl.default_smem()

    acc = tl.zeros([BH, BW], tl.float32)
    for dy in tl.static_range(K):
        for dx in tl.static_range(K):
            acc += tl.load(w_ptr + dy * K + dx) * tl.load_smem(tile, [dy, dx], [BH, BW])
    rows = y0 + tl.arange(0, BH)[:, None]
    cols = x0 + tl.arange(0, BW)[None, :]
    tl.store(y_ptr + plane + rows * W + cols, acc, mask=(rows < H) & (cols < W))


def paper_conv2d(x: torch.Tensor, weight: torch.Tensor, use_smem: bool = True, block=(16, 32)) -> torch.Tensor:
    """2-D zero-padded "same" convolution of ``[..., H, W]`` planes with a ``K x K`` filter, in the style of the paper.

    ``use_smem=True`` runs the kernel written with ``tl.use_smem`` / ``tl.load_smem`` hints, ``False`` the same kernel
    without them.
    """
    K = weight.shape[-1]
    if weight.shape != (K, K) or K % 2 == 0:
        raise ValueError("weight must be an odd K x K filter")
    H, W = x.shape[-2:]
    planes = x.reshape(-1, H, W).contiguous()
    y = torch.empty_like(planes)
    BH, BW = block
    grid = (triton.cdiv(H, BH), triton.cdiv(W, BW), planes.shape[0])
    w = weight.contiguous().to(planes.dtype)
    if use_smem:
        TH, TW = triton.next_power_of_2(BH + K - 1), triton.next_power_of_2(BW + K - 1)
        paper_fast_conv2d_kernel[grid](planes, w, y, H, W, K, BH, BW, TH, TW)
    else:
        paper_conv2d_kernel[grid](planes, w, y, H, W, K, BH, BW)
    return y.reshape(x.shape)


def paper_conv1d(x: torch.Tensor, weight: torch.Tensor, stride: int = 1, use_smem: bool = True) -> torch.Tensor:
    """Run the paper's single-program 1-D convolution kernel.

    ``x.numel()`` and ``weight.numel()`` must be powers of two, as in the paper.
    """
    N, K = x.numel(), weight.numel()
    iters = (N - K) // stride + 1
    y = torch.empty(iters, device=x.device, dtype=torch.float32)
    if use_smem:
        paper_fast_conv_kernel[(1, )](x, weight, y, N, K, stride, iters)
    else:
        paper_conv_kernel[(1, )](x, weight, y, K, stride, iters)
    return y
