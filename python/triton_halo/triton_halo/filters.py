"""Linear image filters: dense and separable 2-D correlation, box, Gaussian,
Sobel and Laplacian.

Every filter has two implementations selected with ``impl``:

* ``"halo"`` loads one shared-memory tile per program (tile + halo, with
  hardware boundary handling) and reads every tap as a shifted window of it.
  Separable filters run both passes inside the program, through a second tile.
* ``"triton"`` is the same algorithm written in stock Triton: one masked
  global load per tap, with boundary handling in index arithmetic. Separable
  filters run as two kernels with an intermediate image in global memory,
  since stock Triton cannot share a computed tile between threads.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from ._common import as_planes, check_impl, halo_columns, padding_mode

__all__ = ["filter2d", "sep_filter2d", "box_blur", "gaussian_blur", "gaussian_kernel1d", "sobel", "laplacian"]

# -----------------------------------------------------------------------------
# Shared Triton helpers
# -----------------------------------------------------------------------------


@triton.jit
def _remap(i, n, PADDING: tl.constexpr):
    """Map a coordinate outside [0, n) back inside, for stock Triton loads."""
    if PADDING == "replicate":
        i = tl.minimum(tl.maximum(i, 0), n - 1)
    elif PADDING == "reflect":
        i = tl.where(i < 0, -i, i)
        i = tl.where(i >= n, 2 * n - 2 - i, i)
    return i


@triton.jit
def _load_shifted(base, rows, cols, H, W, stride_h, PADDING: tl.constexpr):
    """Stock Triton load of x[rows, cols] with boundary handling."""
    if PADDING == "zero":
        mask = (rows >= 0) & (rows < H) & (cols >= 0) & (cols < W)
        return tl.load(base + rows * stride_h + cols, mask=mask, other=0.0).to(tl.float32)
    r = _remap(rows, H, PADDING)
    c = _remap(cols, W, PADDING)
    return tl.load(base + r * stride_h + c).to(tl.float32)


@triton.jit
def _store_tile(base, acc, y0, x0, H, W, stride_h, BH: tl.constexpr, BW: tl.constexpr):
    rows = y0 + tl.arange(0, BH)[:, None]
    cols = x0 + tl.arange(0, BW)[None, :]
    tl.store(base + rows * stride_h + cols, acc.to(base.dtype.element_ty), mask=(rows < H) & (cols < W))


# -----------------------------------------------------------------------------
# Dense correlation
# -----------------------------------------------------------------------------


@triton.jit
def _filter2d_halo(x_ptr, y_ptr, w_ptr, H, W, sx_p, sx_h, sy_p, sy_h, KH: tl.constexpr, KW: tl.constexpr,
                   AX: tl.constexpr, PADDING: tl.constexpr, BH: tl.constexpr, BW: tl.constexpr):
    y0 = tl.program_id(0) * BH
    x0 = tl.program_id(1) * BW
    plane = tl.program_id(2).to(tl.int64)
    RY: tl.constexpr = KH // 2
    RX: tl.constexpr = KW // 2
    t = tl.halo.load(x_ptr + plane * sx_p, origin=[y0 - RY, x0 - AX], shape=[BH + KH - 1, BW + 2 * AX], bounds=[H, W],
                     strides=[sx_h, 1], padding=PADDING)
    acc = tl.zeros([BH, BW], tl.float32)
    for dy in tl.static_range(KH):
        for dx in tl.static_range(KW):
            w = tl.load(w_ptr + dy * KW + dx)
            acc += w * t.window([dy, dx + AX - RX], [BH, BW]).to(tl.float32)
    _store_tile(y_ptr + plane * sy_p, acc, y0, x0, H, W, sy_h, BH, BW)


@triton.jit
def _filter2d_triton(x_ptr, y_ptr, w_ptr, H, W, sx_p, sx_h, sy_p, sy_h, KH: tl.constexpr, KW: tl.constexpr,
                     PADDING: tl.constexpr, BH: tl.constexpr, BW: tl.constexpr):
    y0 = tl.program_id(0) * BH
    x0 = tl.program_id(1) * BW
    plane = tl.program_id(2).to(tl.int64)
    x_base = x_ptr + plane * sx_p
    rows = y0 + tl.arange(0, BH)[:, None]
    cols = x0 + tl.arange(0, BW)[None, :]
    acc = tl.zeros([BH, BW], tl.float32)
    for dy in tl.static_range(KH):
        for dx in tl.static_range(KW):
            w = tl.load(w_ptr + dy * KW + dx)
            acc += w * _load_shifted(x_base, rows + (dy - KH // 2), cols + (dx - KW // 2), H, W, sx_h, PADDING)
    _store_tile(y_ptr + plane * sy_p, acc, y0, x0, H, W, sy_h, BH, BW)


def _tile_config(dtype: torch.dtype, taps: int):
    # Wider rows keep global accesses coalesced; more rows amortize the halo.
    if taps >= 81:
        return 16, 64, 4
    return 32, 64, 8


def _out_dtype(img: torch.Tensor) -> torch.dtype:
    return img.dtype if img.dtype.is_floating_point else torch.float32


def filter2d(img: torch.Tensor, weight: torch.Tensor, padding: str = "reflect", impl: str = "halo",
             out: torch.Tensor | None = None) -> torch.Tensor:
    """Correlate every plane of ``img`` with the odd-sized kernel ``weight``.

    ``img`` has shape ``[H, W]``, ``[C, H, W]`` or ``[N, C, H, W]``;
    ``weight`` is ``[KH, KW]``. Matches ``cv2.filter2D`` /
    ``torch.nn.functional.conv2d`` (correlation, no kernel flip).
    """
    check_impl(impl)
    pad = padding_mode(padding)
    KH, KW = weight.shape
    if KH % 2 == 0 or KW % 2 == 0:
        raise ValueError("filter2d needs odd kernel sizes")
    x, restore = as_planes(img)
    P, H, W = x.shape
    y = torch.empty((P, H, W), device=x.device, dtype=_out_dtype(img)) if out is None else out.view(P, H, W)
    w = weight.to(device=x.device, dtype=torch.float32).contiguous()
    BH, BW, warps = _tile_config(x.dtype, KH * KW)
    grid = (triton.cdiv(H, BH), triton.cdiv(W, BW), P)
    if impl == "halo":
        _filter2d_halo[grid](x, y, w, H, W, x.stride(0), x.stride(1), y.stride(0), y.stride(1), KH, KW,
                             halo_columns(KW // 2, x.dtype), pad, BH, BW, num_warps=warps)
    else:
        _filter2d_triton[grid](x, y, w, H, W, x.stride(0), x.stride(1), y.stride(0), y.stride(1), KH, KW, pad, BH, BW,
                               num_warps=warps)
    return restore(y)


# -----------------------------------------------------------------------------
# Separable correlation
# -----------------------------------------------------------------------------


@triton.jit
def _sep_filter_halo(x_ptr, y_ptr, kx_ptr, ky_ptr, H, W, sx_p, sx_h, sy_p, sy_h, KH: tl.constexpr, KW: tl.constexpr,
                     AX: tl.constexpr, HP: tl.constexpr, PADDING: tl.constexpr, BH: tl.constexpr, BW: tl.constexpr):
    """Both passes in one program: rows of the halo tile are filtered
    horizontally into a second tile, which is then filtered vertically."""
    y0 = tl.program_id(0) * BH
    x0 = tl.program_id(1) * BW
    plane = tl.program_id(2).to(tl.int64)
    RY: tl.constexpr = KH // 2
    RX: tl.constexpr = KW // 2
    TH: tl.constexpr = BH + KH - 1
    src = tl.halo.load(x_ptr + plane * sx_p, origin=[y0 - RY, x0 - AX], shape=[TH, BW + 2 * AX], bounds=[H, W],
                       strides=[sx_h, 1], padding=PADDING)
    rows = tl.halo.alloc([TH, BW], tl.float32)

    # Horizontal pass over all TH rows: a [BH, BW] block plus the last KH - 1
    # rows, padded to the power of two HP.
    h = tl.zeros([BH, BW], tl.float32)
    for dx in tl.static_range(KW):
        h += tl.load(kx_ptr + dx) * src.window([0, dx + AX - RX], [BH, BW]).to(tl.float32)
    rows.store(h)
    if KH > 1:
        h2 = tl.zeros([HP, BW], tl.float32)
        for dx in tl.static_range(KW):
            h2 += tl.load(kx_ptr + dx) * src.window([BH, dx + AX - RX], [HP, BW], other=0.0).to(tl.float32)
        rows.store(h2, [BH, 0], mask_bounds=True)

    acc = tl.zeros([BH, BW], tl.float32)
    for dy in tl.static_range(KH):
        acc += tl.load(ky_ptr + dy) * rows.window([dy, 0], [BH, BW])
    _store_tile(y_ptr + plane * sy_p, acc, y0, x0, H, W, sy_h, BH, BW)


@triton.jit
def _sep_pass_triton(x_ptr, y_ptr, k_ptr, H, W, sx_p, sx_h, sy_p, sy_h, K: tl.constexpr, VERTICAL: tl.constexpr,
                     PADDING: tl.constexpr, BH: tl.constexpr, BW: tl.constexpr):
    y0 = tl.program_id(0) * BH
    x0 = tl.program_id(1) * BW
    plane = tl.program_id(2).to(tl.int64)
    x_base = x_ptr + plane * sx_p
    rows = y0 + tl.arange(0, BH)[:, None]
    cols = x0 + tl.arange(0, BW)[None, :]
    acc = tl.zeros([BH, BW], tl.float32)
    for k in tl.static_range(K):
        if VERTICAL:
            v = _load_shifted(x_base, rows + (k - K // 2), cols, H, W, sx_h, PADDING)
        else:
            v = _load_shifted(x_base, rows, cols + (k - K // 2), H, W, sx_h, PADDING)
        acc += tl.load(k_ptr + k) * v
    _store_tile(y_ptr + plane * sy_p, acc, y0, x0, H, W, sy_h, BH, BW)


def sep_filter2d(img: torch.Tensor, kernel_x: torch.Tensor, kernel_y: torch.Tensor, padding: str = "reflect",
                 impl: str = "halo", out: torch.Tensor | None = None) -> torch.Tensor:
    """Separable correlation: rows with ``kernel_x``, then columns with ``kernel_y``.

    Equivalent to :func:`filter2d` with ``weight = outer(kernel_y, kernel_x)``.
    """
    check_impl(impl)
    pad = padding_mode(padding)
    KH, KW = kernel_y.numel(), kernel_x.numel()
    if KH % 2 == 0 or KW % 2 == 0:
        raise ValueError("sep_filter2d needs odd kernel sizes")
    x, restore = as_planes(img)
    P, H, W = x.shape
    y = torch.empty((P, H, W), device=x.device, dtype=_out_dtype(img)) if out is None else out.view(P, H, W)
    kx = kernel_x.to(device=x.device, dtype=torch.float32).contiguous()
    ky = kernel_y.to(device=x.device, dtype=torch.float32).contiguous()
    BH, BW, warps = 32, 64, 8
    grid = (triton.cdiv(H, BH), triton.cdiv(W, BW), P)
    if impl == "halo":
        HP = triton.next_power_of_2(max(KH - 1, 1))
        _sep_filter_halo[grid](x, y, kx, ky, H, W, x.stride(0), x.stride(1), y.stride(0), y.stride(1), KH, KW,
                               halo_columns(KW // 2, x.dtype), HP, pad, BH, BW, num_warps=warps)
    else:
        tmp = torch.empty((P, H, W), device=x.device, dtype=torch.float32)
        _sep_pass_triton[grid](x, tmp, kx, H, W, x.stride(0), x.stride(1), tmp.stride(0), tmp.stride(1), KW, False, pad,
                               BH, BW, num_warps=warps)
        _sep_pass_triton[grid](tmp, y, ky, H, W, tmp.stride(0), tmp.stride(1), y.stride(0), y.stride(1), KH, True, pad,
                               BH, BW, num_warps=warps)
    return restore(y)


# -----------------------------------------------------------------------------
# Named filters
# -----------------------------------------------------------------------------


def box_blur(img: torch.Tensor, ksize: int, padding: str = "reflect", impl: str = "halo") -> torch.Tensor:
    """Mean over a ``ksize x ksize`` window."""
    k = torch.full((ksize, ), 1.0 / ksize)
    return sep_filter2d(img, k, k, padding=padding, impl=impl)


def gaussian_kernel1d(ksize: int, sigma: float, device=None) -> torch.Tensor:
    if sigma <= 0:
        sigma = 0.3 * ((ksize - 1) * 0.5 - 1) + 0.8  # OpenCV's default
    x = torch.arange(ksize, dtype=torch.float64, device=device) - (ksize - 1) / 2
    k = torch.exp(-x * x / (2 * sigma * sigma))
    return (k / k.sum()).float()


def gaussian_blur(img: torch.Tensor, ksize: int, sigma: float = 0.0, padding: str = "reflect",
                  impl: str = "halo") -> torch.Tensor:
    """Gaussian blur with a ``ksize x ksize`` kernel (separable)."""
    # Built on the image's device: no host-to-device copy per call, and the call can be captured in a CUDA graph.
    k = gaussian_kernel1d(ksize, sigma, device=img.device)
    return sep_filter2d(img, k, k, padding=padding, impl=impl)


@triton.jit
def _sobel_halo(x_ptr, y_ptr, H, W, sx_p, sx_h, sy_p, sy_h, AX: tl.constexpr, PADDING: tl.constexpr, BH: tl.constexpr,
                BW: tl.constexpr):
    y0 = tl.program_id(0) * BH
    x0 = tl.program_id(1) * BW
    plane = tl.program_id(2).to(tl.int64)
    t = tl.halo.load(x_ptr + plane * sx_p, origin=[y0 - 1, x0 - AX], shape=[BH + 2, BW + 2 * AX], bounds=[H, W],
                     strides=[sx_h, 1], padding=PADDING)
    c0: tl.constexpr = AX - 1
    tl_ = t.window([0, c0], [BH, BW]).to(tl.float32)
    tc = t.window([0, c0 + 1], [BH, BW]).to(tl.float32)
    tr = t.window([0, c0 + 2], [BH, BW]).to(tl.float32)
    ml = t.window([1, c0], [BH, BW]).to(tl.float32)
    mr = t.window([1, c0 + 2], [BH, BW]).to(tl.float32)
    bl = t.window([2, c0], [BH, BW]).to(tl.float32)
    bc = t.window([2, c0 + 1], [BH, BW]).to(tl.float32)
    br = t.window([2, c0 + 2], [BH, BW]).to(tl.float32)
    gx = (tr + 2.0 * mr + br) - (tl_ + 2.0 * ml + bl)
    gy = (bl + 2.0 * bc + br) - (tl_ + 2.0 * tc + tr)
    _store_tile(y_ptr + plane * sy_p, tl.sqrt(gx * gx + gy * gy), y0, x0, H, W, sy_h, BH, BW)


@triton.jit
def _sobel_triton(x_ptr, y_ptr, H, W, sx_p, sx_h, sy_p, sy_h, PADDING: tl.constexpr, BH: tl.constexpr,
                  BW: tl.constexpr):
    y0 = tl.program_id(0) * BH
    x0 = tl.program_id(1) * BW
    plane = tl.program_id(2).to(tl.int64)
    b = x_ptr + plane * sx_p
    r = y0 + tl.arange(0, BH)[:, None]
    c = x0 + tl.arange(0, BW)[None, :]
    tl_ = _load_shifted(b, r - 1, c - 1, H, W, sx_h, PADDING)
    tc = _load_shifted(b, r - 1, c, H, W, sx_h, PADDING)
    tr = _load_shifted(b, r - 1, c + 1, H, W, sx_h, PADDING)
    ml = _load_shifted(b, r, c - 1, H, W, sx_h, PADDING)
    mr = _load_shifted(b, r, c + 1, H, W, sx_h, PADDING)
    bl = _load_shifted(b, r + 1, c - 1, H, W, sx_h, PADDING)
    bc = _load_shifted(b, r + 1, c, H, W, sx_h, PADDING)
    br = _load_shifted(b, r + 1, c + 1, H, W, sx_h, PADDING)
    gx = (tr + 2.0 * mr + br) - (tl_ + 2.0 * ml + bl)
    gy = (bl + 2.0 * bc + br) - (tl_ + 2.0 * tc + tr)
    _store_tile(y_ptr + plane * sy_p, tl.sqrt(gx * gx + gy * gy), y0, x0, H, W, sy_h, BH, BW)


def sobel(img: torch.Tensor, padding: str = "reflect", impl: str = "halo") -> torch.Tensor:
    """Gradient magnitude ``sqrt(gx^2 + gy^2)`` of the 3x3 Sobel operator."""
    check_impl(impl)
    pad = padding_mode(padding)
    x, restore = as_planes(img)
    P, H, W = x.shape
    y = torch.empty((P, H, W), device=x.device, dtype=_out_dtype(img))
    BH, BW, warps = 32, 64, 8
    grid = (triton.cdiv(H, BH), triton.cdiv(W, BW), P)
    args = (x, y, H, W, x.stride(0), x.stride(1), y.stride(0), y.stride(1))
    if impl == "halo":
        _sobel_halo[grid](*args, halo_columns(1, x.dtype), pad, BH, BW, num_warps=warps)
    else:
        _sobel_triton[grid](*args, pad, BH, BW, num_warps=warps)
    return restore(y)


def laplacian(img: torch.Tensor, padding: str = "reflect", impl: str = "halo") -> torch.Tensor:
    """4-neighbour Laplacian."""
    k = torch.tensor([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]])
    return filter2d(img, k, padding=padding, impl=impl)
