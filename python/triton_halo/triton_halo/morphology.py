"""Non-linear neighbourhood filters: erosion, dilation, morphological
gradient and median.

These are where explicit tiles matter most: they are not convolutions, so no
GEMM library covers them, and every output reads its whole neighbourhood.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from ._common import as_planes, check_impl, halo_columns
from ._median_networks import median9, median25
from .filters import _store_tile

__all__ = ["erode", "dilate", "morph_gradient", "median_blur"]


@triton.jit
def _reduce(a, b, OP: tl.constexpr):
    if OP == "min":
        return tl.minimum(a, b)
    else:
        return tl.maximum(a, b)


@triton.jit
def _morph_halo(x_ptr, y_ptr, H, W, sx_p, sx_h, sy_p, sy_h, KH: tl.constexpr, KW: tl.constexpr, AX: tl.constexpr,
                HP: tl.constexpr, OP: tl.constexpr, BH: tl.constexpr, BW: tl.constexpr):
    """Rectangular structuring element, separable through a second tile.
    Replicate padding gives OpenCV's border behaviour for min/max."""
    y0 = tl.program_id(0) * BH
    x0 = tl.program_id(1) * BW
    plane = tl.program_id(2).to(tl.int64)
    RY: tl.constexpr = KH // 2
    RX: tl.constexpr = KW // 2
    TH: tl.constexpr = BH + KH - 1
    src = tl.halo.load(x_ptr + plane * sx_p, origin=[y0 - RY, x0 - AX], shape=[TH, BW + 2 * AX], bounds=[H, W],
                       strides=[sx_h, 1], padding="replicate")
    rows = tl.halo.alloc([TH, BW], src.dtype)

    h = src.window([0, AX - RX], [BH, BW])
    for dx in tl.static_range(1, KW):
        h = _reduce(h, src.window([0, dx + AX - RX], [BH, BW]), OP)
    rows.store(h)
    if KH > 1:
        h2 = src.window([BH, AX - RX], [HP, BW], other=0)
        for dx in tl.static_range(1, KW):
            h2 = _reduce(h2, src.window([BH, dx + AX - RX], [HP, BW], other=0), OP)
        rows.store(h2, [BH, 0], mask_bounds=True)

    acc = rows.window([0, 0], [BH, BW])
    for dy in tl.static_range(1, KH):
        acc = _reduce(acc, rows.window([dy, 0], [BH, BW]), OP)
    _store_tile(y_ptr + plane * sy_p, acc, y0, x0, H, W, sy_h, BH, BW)


@triton.jit
def _morph_triton(x_ptr, y_ptr, H, W, sx_p, sx_h, sy_p, sy_h, KH: tl.constexpr, KW: tl.constexpr, OP: tl.constexpr,
                  BH: tl.constexpr, BW: tl.constexpr):
    y0 = tl.program_id(0) * BH
    x0 = tl.program_id(1) * BW
    plane = tl.program_id(2).to(tl.int64)
    b = x_ptr + plane * sx_p
    r = y0 + tl.arange(0, BH)[:, None]
    c = x0 + tl.arange(0, BW)[None, :]
    acc = tl.load(b + tl.minimum(tl.maximum(r, 0), H - 1) * sx_h + tl.minimum(tl.maximum(c, 0), W - 1))
    for dy in tl.static_range(KH):
        for dx in tl.static_range(KW):
            rr = tl.minimum(tl.maximum(r + (dy - KH // 2), 0), H - 1)
            cc = tl.minimum(tl.maximum(c + (dx - KW // 2), 0), W - 1)
            acc = _reduce(acc, tl.load(b + rr * sx_h + cc), OP)
    _store_tile(y_ptr + plane * sy_p, acc, y0, x0, H, W, sy_h, BH, BW)


def _morph(img, ksize, op, impl):
    check_impl(impl)
    KH, KW = (ksize, ksize) if isinstance(ksize, int) else ksize
    if KH % 2 == 0 or KW % 2 == 0:
        raise ValueError("structuring element sizes must be odd")
    x, restore = as_planes(img)
    P, H, W = x.shape
    y = torch.empty_like(x)
    BH, BW, warps = 32, 64, 8
    grid = (triton.cdiv(H, BH), triton.cdiv(W, BW), P)
    args = (x, y, H, W, x.stride(0), x.stride(1), y.stride(0), y.stride(1), KH, KW)
    if impl == "halo":
        HP = triton.next_power_of_2(max(KH - 1, 1))
        _morph_halo[grid](*args, halo_columns(KW // 2, x.dtype), HP, op, BH, BW, num_warps=warps)
    else:
        _morph_triton[grid](*args, op, BH, BW, num_warps=warps)
    return restore(y)


def erode(img: torch.Tensor, ksize=3, impl: str = "halo") -> torch.Tensor:
    """Minimum over a rectangular ``ksize`` neighbourhood (``cv2.erode``)."""
    return _morph(img, ksize, "min", impl)


def dilate(img: torch.Tensor, ksize=3, impl: str = "halo") -> torch.Tensor:
    """Maximum over a rectangular ``ksize`` neighbourhood (``cv2.dilate``)."""
    return _morph(img, ksize, "max", impl)


def morph_gradient(img: torch.Tensor, ksize=3, impl: str = "halo") -> torch.Tensor:
    """``dilate(img) - erode(img)``."""
    return dilate(img, ksize, impl) - erode(img, ksize, impl)


# -----------------------------------------------------------------------------
# Median
# -----------------------------------------------------------------------------


@triton.jit
def _median_halo(x_ptr, y_ptr, H, W, sx_p, sx_h, sy_p, sy_h, K: tl.constexpr, AX: tl.constexpr, PADDING: tl.constexpr,
                 BH: tl.constexpr, BW: tl.constexpr):
    y0 = tl.program_id(0) * BH
    x0 = tl.program_id(1) * BW
    plane = tl.program_id(2).to(tl.int64)
    R: tl.constexpr = K // 2
    t = tl.halo.load(x_ptr + plane * sx_p, origin=[y0 - R, x0 - AX], shape=[BH + K - 1, BW + 2 * AX], bounds=[H, W],
                     strides=[sx_h, 1], padding=PADDING)
    c: tl.constexpr = AX - R
    if K == 3:
        m = median9(t.window([0, c], [BH, BW]), t.window([0, c + 1], [BH, BW]), t.window([0, c + 2], [BH, BW]),
                    t.window([1, c], [BH, BW]), t.window([1, c + 1], [BH, BW]), t.window([1, c + 2], [BH, BW]),
                    t.window([2, c], [BH, BW]), t.window([2, c + 1], [BH, BW]), t.window([2, c + 2], [BH, BW]))
    else:
        m = median25(t.window([0, c], [BH, BW]), t.window([0, c + 1], [BH, BW]), t.window([0, c + 2], [BH, BW]),
                     t.window([0, c + 3], [BH, BW]), t.window([0, c + 4], [BH, BW]), t.window([1, c], [BH, BW]),
                     t.window([1, c + 1], [BH, BW]), t.window([1, c + 2], [BH, BW]), t.window([1, c + 3], [BH, BW]),
                     t.window([1, c + 4], [BH, BW]), t.window([2, c], [BH, BW]), t.window([2, c + 1], [BH, BW]),
                     t.window([2, c + 2], [BH, BW]), t.window([2, c + 3], [BH, BW]), t.window([2, c + 4], [BH, BW]),
                     t.window([3, c], [BH, BW]), t.window([3, c + 1], [BH, BW]), t.window([3, c + 2], [BH, BW]),
                     t.window([3, c + 3], [BH, BW]), t.window([3, c + 4], [BH, BW]), t.window([4, c], [BH, BW]),
                     t.window([4, c + 1], [BH, BW]), t.window([4, c + 2], [BH, BW]), t.window([4, c + 3], [BH, BW]),
                     t.window([4, c + 4], [BH, BW]))
    _store_tile(y_ptr + plane * sy_p, m, y0, x0, H, W, sy_h, BH, BW)


@triton.jit
def _clamped(b, r, c, H, W, sx_h):
    return tl.load(b + tl.minimum(tl.maximum(r, 0), H - 1) * sx_h + tl.minimum(tl.maximum(c, 0), W - 1))


@triton.jit
def _median_triton(x_ptr, y_ptr, H, W, sx_p, sx_h, sy_p, sy_h, K: tl.constexpr, BH: tl.constexpr, BW: tl.constexpr):
    y0 = tl.program_id(0) * BH
    x0 = tl.program_id(1) * BW
    plane = tl.program_id(2).to(tl.int64)
    b = x_ptr + plane * sx_p
    r = y0 + tl.arange(0, BH)[:, None] - K // 2
    c = x0 + tl.arange(0, BW)[None, :] - K // 2
    if K == 3:
        m = median9(_clamped(b, r, c, H, W, sx_h), _clamped(b, r, c + 1, H, W, sx_h), _clamped(b, r, c + 2, H, W, sx_h),
                    _clamped(b, r + 1, c, H, W, sx_h), _clamped(b, r + 1, c + 1, H, W, sx_h),
                    _clamped(b, r + 1, c + 2, H, W, sx_h), _clamped(b, r + 2, c, H, W, sx_h),
                    _clamped(b, r + 2, c + 1, H, W, sx_h), _clamped(b, r + 2, c + 2, H, W, sx_h))
    else:
        m = median25(_clamped(b, r, c, H, W, sx_h), _clamped(b, r, c + 1, H, W, sx_h),
                     _clamped(b, r, c + 2, H, W, sx_h), _clamped(b, r, c + 3, H, W, sx_h),
                     _clamped(b, r, c + 4, H, W, sx_h), _clamped(b, r + 1, c, H, W, sx_h),
                     _clamped(b, r + 1, c + 1, H, W, sx_h), _clamped(b, r + 1, c + 2, H, W, sx_h),
                     _clamped(b, r + 1, c + 3, H, W, sx_h), _clamped(b, r + 1, c + 4, H, W, sx_h),
                     _clamped(b, r + 2, c, H, W, sx_h), _clamped(b, r + 2, c + 1, H, W, sx_h),
                     _clamped(b, r + 2, c + 2, H, W, sx_h), _clamped(b, r + 2, c + 3, H, W, sx_h),
                     _clamped(b, r + 2, c + 4, H, W, sx_h), _clamped(b, r + 3, c, H, W, sx_h),
                     _clamped(b, r + 3, c + 1, H, W, sx_h), _clamped(b, r + 3, c + 2, H, W, sx_h),
                     _clamped(b, r + 3, c + 3, H, W, sx_h), _clamped(b, r + 3, c + 4, H, W, sx_h),
                     _clamped(b, r + 4, c, H, W, sx_h), _clamped(b, r + 4, c + 1, H, W, sx_h),
                     _clamped(b, r + 4, c + 2, H, W, sx_h), _clamped(b, r + 4, c + 3, H, W, sx_h),
                     _clamped(b, r + 4, c + 4, H, W, sx_h))
    _store_tile(y_ptr + plane * sy_p, m, y0, x0, H, W, sy_h, BH, BW)


def median_blur(img: torch.Tensor, ksize: int = 3, impl: str = "halo") -> torch.Tensor:
    """Median over a ``ksize x ksize`` window (3 or 5) with replicated borders
    (``cv2.medianBlur``)."""
    check_impl(impl)
    if ksize not in (3, 5):
        raise ValueError("median_blur supports ksize 3 and 5")
    x, restore = as_planes(img)
    P, H, W = x.shape
    y = torch.empty_like(x)
    BH, BW, warps = (32, 64, 8) if ksize == 3 else (16, 64, 4)
    grid = (triton.cdiv(H, BH), triton.cdiv(W, BW), P)
    args = (x, y, H, W, x.stride(0), x.stride(1), y.stride(0), y.stride(1), ksize)
    if impl == "halo":
        _median_halo[grid](*args, halo_columns(ksize // 2, x.dtype), "replicate", BH, BW, num_warps=warps)
    else:
        _median_triton[grid](*args, BH, BW, num_warps=warps)
    return restore(y)
