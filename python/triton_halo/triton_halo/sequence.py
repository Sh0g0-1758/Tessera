"""Sequence-model kernels over ``[batch, channels, time]`` tensors.

These are the temporal building blocks of non-transformer sequence models: the short causal convolution of Mamba-style
state-space layers, the dilated causal convolutions of TCN / WaveNet stacks, rolling-window extrema, and a fused gated
residual block. Each one comes in two versions sharing all their code except the shared-memory hints:

* ``impl="halo"`` loads a ``[channels, time + halo]`` tile once inside a ``tl.use_smem()`` region and reads every tap
  as a 2-D ``tl.load_smem`` subview of it;
* ``impl="triton"`` is the same kernel in stock Triton, issuing one global load per tap.

The tile is twice the output block along time, so it is a power of two and starts on a 16-byte boundary (vectorized
global loads). Only the ``(K - 1) * dilation`` halo columns the taps need are actually loaded from memory.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from ._common import check_impl

__all__ = ["causal_conv1d", "rolling_max", "rolling_min", "gated_tcn_block"]

_ACTIVATIONS = {None: 0, "silu": 1, "relu": 2}


@triton.jit
def _activate(x, ACT: tl.constexpr):
    if ACT == 1:
        x = x * tl.sigmoid(x)
    elif ACT == 2:
        x = tl.maximum(x, 0.0)
    return x


@triton.jit
def _depthwise_kernel(x_ptr, w_ptr, b_ptr, y_ptr, R, D, L, K: tl.constexpr, DIL: tl.constexpr, OP: tl.constexpr,
                      ACT: tl.constexpr, HAS_BIAS: tl.constexpr, HINT: tl.constexpr, BD: tl.constexpr,
                      BT: tl.constexpr):
    """y[r, t] = OP over k of x[r, t - (K - 1 - k) * DIL], rows r = b * D + d. OP 0: weighted sum, 1: max, 2: min."""
    r = tl.program_id(1) * BD + tl.arange(0, BD)[:, None]
    d = r % D
    t0 = tl.program_id(0) * BT
    row_ptr = x_ptr + r.to(tl.int64) * L
    HALO: tl.constexpr = (K - 1) * DIL
    if OP == 0:
        acc = tl.zeros([BD, BT], tl.float32)
    elif OP == 1:
        acc = tl.full([BD, BT], float("-inf"), tl.float32)
    else:
        acc = tl.full([BD, BT], float("inf"), tl.float32)
    rmask = r < R

    if HINT:
        # The [BD, 2 * BT] tile covers [t0 - BT, t0 + BT): the output block plus up to BT columns of history. Only the
        # history the taps read is loaded, rounded out to 8 elements to keep the mask constant over a vector.
        tt = tl.arange(0, 2 * BT)[None, :]
        s = t0 - BT + tt
        need = tt >= BT - ((HALO + 7) // 8) * 8
        tl.use_smem()
        tile = tl.load(row_ptr + s, mask=rmask & need & (s >= 0) & (s < L), other=0.0)
        tl.default_smem()
        for k in tl.static_range(K):
            v = tl.load_smem(tile, [0, BT - HALO + k * DIL], [BD, BT]).to(tl.float32)
            if OP == 0:
                acc += tl.load(w_ptr + d * K + k).to(tl.float32) * v
            elif OP == 1:
                acc = tl.maximum(acc, v)
            else:
                acc = tl.minimum(acc, v)
    else:
        t = t0 + tl.arange(0, BT)[None, :]
        for k in tl.static_range(K):
            s = t - HALO + k * DIL
            v = tl.load(row_ptr + s, mask=rmask & (s >= 0) & (s < L), other=0.0).to(tl.float32)
            if OP == 0:
                acc += tl.load(w_ptr + d * K + k).to(tl.float32) * v
            elif OP == 1:
                acc = tl.maximum(acc, v)
            else:
                acc = tl.minimum(acc, v)

    if HAS_BIAS:
        acc += tl.load(b_ptr + d).to(tl.float32)
    acc = _activate(acc, ACT)
    t = t0 + tl.arange(0, BT)[None, :]
    tl.store(y_ptr + r.to(tl.int64) * L + t, acc.to(y_ptr.dtype.element_ty), mask=rmask & (t < L))


def _depthwise_config(halo):
    # Long rows of time per program keep global accesses wide; the tile needs at least `halo` columns of history.
    BT = max(256, min(1024, triton.next_power_of_2(max(halo, 1))))
    BT = max(BT, triton.next_power_of_2(halo))
    BD = max(1, 2048 // BT)
    return BD, BT, 4 if BD * BT <= 2048 else 8


def _launch_depthwise(x, weight, bias, K, dilation, op, activation, impl):
    impl = check_impl(impl)
    if x.dim() < 2:
        raise ValueError("x must be [..., time]")
    if not x.is_contiguous():
        x = x.contiguous()
    L = x.shape[-1]
    D = x.shape[-2] if x.dim() >= 3 else 1
    R = x.numel() // L
    if dilation < 1 or K < 1:
        raise ValueError("kernel size and dilation must be positive")
    y = torch.empty_like(x)
    halo = (K - 1) * dilation
    BD, BT, nw = _depthwise_config(halo)
    if BT > 4096:
        raise ValueError(f"receptive field {halo + 1} is too long for one tile (at most 4097)")
    grid = (triton.cdiv(L, BT), triton.cdiv(R, BD))
    dummy = x
    _depthwise_kernel[grid](x, weight if weight is not None else dummy, bias if bias is not None else dummy, y, R, D, L,
                            K, dilation, op, _ACTIVATIONS[activation], bias is not None, impl == "halo", BD, BT,
                            num_warps=nw)
    return y


def causal_conv1d(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None = None, dilation: int = 1,
                  activation: str | None = None, impl: str = "halo") -> torch.Tensor:
    """Depthwise causal 1-D convolution, as in Mamba's short convolution and TCN layers.

    ``x`` is ``[batch, channels, time]`` (or ``[channels, time]``), ``weight`` is ``[channels, K]``::

        y[b, c, t] = act(bias[c] + sum_k weight[c, k] * x[b, c, t - (K - 1 - k) * dilation])

    with zeros before the start of the sequence. ``activation`` is ``None``, ``"silu"`` or ``"relu"``.
    """
    if activation not in _ACTIVATIONS:
        raise ValueError(f"activation must be one of {list(_ACTIVATIONS)}")
    D = x.shape[-2] if x.dim() >= 3 else (x.shape[0] if x.dim() == 2 else 1)
    if weight.dim() != 2 or weight.shape[0] != D:
        raise ValueError(f"weight must be [{D}, K], got {list(weight.shape)}")
    weight = weight.contiguous()
    if bias is not None:
        bias = bias.contiguous()
    return _launch_depthwise(x, weight, bias, weight.shape[1], dilation, 0, activation, impl)


def rolling_max(x: torch.Tensor, window: int, impl: str = "halo") -> torch.Tensor:
    """Trailing rolling maximum over the last dimension: ``y[..., t] = max(x[..., t - window + 1 : t + 1])``.

    The window is truncated at the start of the sequence."""
    return _rolling(x, window, 1, impl)


def rolling_min(x: torch.Tensor, window: int, impl: str = "halo") -> torch.Tensor:
    """Trailing rolling minimum over the last dimension; see :func:`rolling_max`."""
    return _rolling(x, window, 2, impl)


def _rolling(x, window, op, impl):
    if not x.is_floating_point():
        raise ValueError("rolling extrema support floating-point inputs")
    # Positions before the sequence start read as 0 in the kernel; shifting by the row minimum would be wrong for
    # -inf, so instead the leading window - 1 outputs are recomputed exactly below.
    y = _launch_depthwise(x, None, None, window, 1, op, None, impl)
    head = min(window - 1, x.shape[-1])
    if head:
        ref = torch.cummax(x[..., :head], dim=-1).values if op == 1 else torch.cummin(x[..., :head], dim=-1).values
        y[..., :head] = ref
    return y


# ---------------------------------------------------------------------------------------------------------------------
# Fused gated residual block (WaveNet / gated TCN):
#
#     h = sum_k Wf[k] @ x[:, t - (K - 1 - k) * DIL]        g = sum_k Wg[k] @ x[:, t - (K - 1 - k) * DIL]
#     y = x + Wo @ (tanh(h) * sigmoid(g))
#
# One program computes a [C, BT] block of y in a single kernel. The taps feed tl.dot directly from the shared tile.


@triton.jit
def _gated_block_kernel(x_ptr, wf_ptr, wg_ptr, wo_ptr, y_ptr, L, C: tl.constexpr, K: tl.constexpr, DIL: tl.constexpr,
                        HINT: tl.constexpr, BT: tl.constexpr):
    b = tl.program_id(1).to(tl.int64)
    t0 = tl.program_id(0) * BT
    xb = x_ptr + b * C * L
    c = tl.arange(0, C)
    ci = c[:, None]
    co = c[None, :]
    HALO: tl.constexpr = (K - 1) * DIL
    h = tl.zeros([C, BT], tl.float32)
    g = tl.zeros([C, BT], tl.float32)
    if HINT:
        tt = tl.arange(0, 2 * BT)[None, :]
        s = t0 - BT + tt
        need = tt >= BT - ((HALO + 7) // 8) * 8
        tl.use_smem()
        tile = tl.load(xb + ci * L + s, mask=need & (s >= 0) & (s < L), other=0.0)
        tl.default_smem()
        for k in tl.static_range(K):
            xs = tl.load_smem(tile, [0, BT - HALO + k * DIL], [C, BT])
            wf = tl.load(wf_ptr + k * C * C + ci * C + co)
            wg = tl.load(wg_ptr + k * C * C + ci * C + co)
            h = tl.dot(wf, xs, h)
            g = tl.dot(wg, xs, g)
        res = tl.load_smem(tile, [0, BT], [C, BT])
    else:
        t = t0 + tl.arange(0, BT)[None, :]
        for k in tl.static_range(K):
            s = t - HALO + k * DIL
            xs = tl.load(xb + ci * L + s, mask=(s >= 0) & (s < L), other=0.0)
            wf = tl.load(wf_ptr + k * C * C + ci * C + co)
            wg = tl.load(wg_ptr + k * C * C + ci * C + co)
            h = tl.dot(wf, xs, h)
            g = tl.dot(wg, xs, g)
        res = tl.load(xb + ci * L + t, mask=t < L, other=0.0)
    th = 2 * tl.sigmoid(2 * h) - 1
    z = (th * tl.sigmoid(g)).to(x_ptr.dtype.element_ty)
    wo = tl.load(wo_ptr + ci * C + co)
    y = tl.dot(wo, z) + res.to(tl.float32)
    t = t0 + tl.arange(0, BT)[None, :]
    tl.store(y_ptr + b * C * L + ci * L + t, y.to(y_ptr.dtype.element_ty), mask=t < L)


def gated_tcn_block(x: torch.Tensor, w_filter: torch.Tensor, w_gate: torch.Tensor, w_out: torch.Tensor,
                    dilation: int = 1, impl: str = "halo", block_t: int = 64) -> torch.Tensor:
    """Fused gated residual block of a WaveNet / TCN stack, in one kernel.

    ``x`` is ``[batch, C, time]`` in fp16 or bf16, with C a power of two from 16 to 128. ``w_filter`` and ``w_gate``
    are ``[C, C, K]`` (as ``torch.nn.Conv1d`` stores them), ``w_out`` is ``[C, C]`` (a 1x1 convolution)::

        y = x + w_out @ (tanh(causal_conv(x, w_filter)) * sigmoid(causal_conv(x, w_gate)))
    """
    impl = check_impl(impl)
    B, C, L = x.shape
    K = w_filter.shape[-1]
    if C & (C - 1) or not 16 <= C <= 128:
        raise ValueError("C must be a power of two between 16 and 128")
    if x.dtype not in (torch.float16, torch.bfloat16):
        raise ValueError("x must be fp16 or bf16")
    halo = (K - 1) * dilation
    elem = x.element_size()
    # The [C, 2 * BT] tile shares shared memory with tl.dot's operand conversions: keep it within 32 KB.
    BT = max(16, min(block_t, (32 * 1024) // (2 * C * elem)))
    BT = max(BT, triton.next_power_of_2(max(halo, 1)))
    if 2 * BT * C * elem > 32 * 1024:
        raise ValueError(
            f"receptive field {halo + 1} is too long for C={C}: at most {(32 * 1024) // (2 * C * elem) + 1}")
    x = x.contiguous()
    wf = w_filter.permute(2, 0, 1).contiguous().to(x.dtype)  # [K, C_out, C_in]
    wg = w_gate.permute(2, 0, 1).contiguous().to(x.dtype)
    wo = w_out.reshape(C, C).contiguous().to(x.dtype)
    y = torch.empty_like(x)
    grid = (triton.cdiv(L, BT), B)
    _gated_block_kernel[grid](x, wf, wg, wo, y, L, C, K, dilation, impl == "halo", BT, num_warps=4)
    return y
