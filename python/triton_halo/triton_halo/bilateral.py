"""Edge-preserving bilateral filter."""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl

from ._common import as_planes, check_impl, halo_columns, padding_mode
from .filters import _load_shifted, _store_tile

__all__ = ["bilateral_filter"]


@triton.jit
def _bilateral_halo(x_ptr, y_ptr, H, W, sx_p, sx_h, sy_p, sy_h, cs, cr, K: tl.constexpr, AX: tl.constexpr,
                    PADDING: tl.constexpr, BH: tl.constexpr, BW: tl.constexpr):
    y0 = tl.program_id(0) * BH
    x0 = tl.program_id(1) * BW
    plane = tl.program_id(2).to(tl.int64)
    R: tl.constexpr = K // 2
    t = tl.halo.load(x_ptr + plane * sx_p, origin=[y0 - R, x0 - AX], shape=[BH + K - 1, BW + 2 * AX], bounds=[H, W],
                     strides=[sx_h, 1], padding=PADDING)
    center = t.window([R, AX], [BH, BW]).to(tl.float32)
    num = tl.zeros([BH, BW], tl.float32)
    den = tl.zeros([BH, BW], tl.float32)
    for dy in tl.static_range(K):
        for dx in tl.static_range(K):
            v = t.window([dy, dx + AX - R], [BH, BW]).to(tl.float32)
            d = v - center
            w = tl.exp2(-(((dy - R) * (dy - R) + (dx - R) * (dx - R)) * cs) - d * d * cr)
            num += w * v
            den += w
    _store_tile(y_ptr + plane * sy_p, num / den, y0, x0, H, W, sy_h, BH, BW)


@triton.jit
def _bilateral_triton(x_ptr, y_ptr, H, W, sx_p, sx_h, sy_p, sy_h, cs, cr, K: tl.constexpr, PADDING: tl.constexpr,
                      BH: tl.constexpr, BW: tl.constexpr):
    y0 = tl.program_id(0) * BH
    x0 = tl.program_id(1) * BW
    plane = tl.program_id(2).to(tl.int64)
    b = x_ptr + plane * sx_p
    R: tl.constexpr = K // 2
    rows = y0 + tl.arange(0, BH)[:, None]
    cols = x0 + tl.arange(0, BW)[None, :]
    center = _load_shifted(b, rows, cols, H, W, sx_h, PADDING)
    num = tl.zeros([BH, BW], tl.float32)
    den = tl.zeros([BH, BW], tl.float32)
    for dy in tl.static_range(K):
        for dx in tl.static_range(K):
            v = _load_shifted(b, rows + (dy - R), cols + (dx - R), H, W, sx_h, PADDING)
            d = v - center
            w = tl.exp2(-(((dy - R) * (dy - R) + (dx - R) * (dx - R)) * cs) - d * d * cr)
            num += w * v
            den += w
    _store_tile(y_ptr + plane * sy_p, num / den, y0, x0, H, W, sy_h, BH, BW)


def bilateral_filter(img: torch.Tensor, ksize: int, sigma_color: float, sigma_space: float, padding: str = "reflect",
                     impl: str = "halo") -> torch.Tensor:
    """Bilateral filter over a ``ksize x ksize`` window (``cv2.bilateralFilter``
    with a square window)."""
    check_impl(impl)
    if ksize % 2 == 0:
        raise ValueError("ksize must be odd")
    pad = padding_mode(padding)
    x, restore = as_planes(img)
    P, H, W = x.shape
    y = torch.empty((P, H, W), device=x.device, dtype=img.dtype if img.dtype.is_floating_point else torch.float32)
    log2e = 1.0 / math.log(2.0)
    cs = log2e / (2.0 * sigma_space * sigma_space)
    cr = log2e / (2.0 * sigma_color * sigma_color)
    BH, BW, warps = 16, 64, 4
    grid = (triton.cdiv(H, BH), triton.cdiv(W, BW), P)
    args = (x, y, H, W, x.stride(0), x.stride(1), y.stride(0), y.stride(1), cs, cr, ksize)
    if impl == "halo":
        _bilateral_halo[grid](*args, halo_columns(ksize // 2, x.dtype), pad, BH, BW, num_warps=warps)
    else:
        _bilateral_triton[grid](*args, pad, BH, BW, num_warps=warps)
    return restore(y)
