"""The source-level hints: tl.use_smem / tl.load_smem (with strict=True) and tl.fixed_order."""

import random

import pytest
import torch
import triton
import triton.language as tl


@triton.jit
def _subview_kernel(x_ptr, y_ptr, O0: tl.constexpr, O1: tl.constexpr, S0: tl.constexpr, S1: tl.constexpr,
                    R0: tl.constexpr, R1: tl.constexpr, COMPUTED: tl.constexpr):
    i = tl.arange(0, S0)[:, None]
    j = tl.arange(0, S1)[None, :]
    tl.use_smem()
    t = tl.load(x_ptr + i * S1 + j)
    tl.default_smem()
    if COMPUTED:
        t = t * 2  # load_smem also reads tensors computed in registers
    v = tl.load_smem(t, [O0, O1], [R0, R1], strict=True)
    tl.store(y_ptr + tl.arange(0, R0)[:, None] * R1 + tl.arange(0, R1)[None, :], v)


def _cases(n, seed=0):
    rng = random.Random(seed)
    dtypes = [torch.float32, torch.float16, torch.bfloat16, torch.int8, torch.int32]
    for _ in range(n):
        S0, S1 = 2**rng.randint(0, 5), 2**rng.randint(2, 7)
        R0, R1 = 2**rng.randint(0, S0.bit_length() - 1), 2**rng.randint(0, S1.bit_length() - 1)
        yield (rng.choice(dtypes), S0, S1, R0, R1, rng.randint(0, S0 - R0), rng.randint(0, S1 - R1),
               rng.choice([1, 2, 4, 8]), rng.random() < 0.3)


@pytest.mark.parametrize("dtype,S0,S1,R0,R1,O0,O1,num_warps,computed", list(_cases(40)))
def test_load_smem_subview_fuzz(dtype, S0, S1, R0, R1, O0, O1, num_warps, computed):
    # Random 2-D tiles and subviews at unaligned offsets: every read must equal the slice, and strict=True proves it
    # was lowered as a subview rather than a fallback copy.
    if dtype.is_floating_point:
        x = torch.randn(S0, S1, device="cuda").to(dtype)
    else:
        x = torch.randint(-100, 100, (S0, S1), device="cuda", dtype=dtype)
    y = torch.empty(R0, R1, device="cuda", dtype=dtype)
    _subview_kernel[(1, )](x, y, O0, O1, S0, S1, R0, R1, computed, num_warps=num_warps)
    ref = x[O0:O0 + R0, O1:O1 + R1] * (2 if computed else 1)
    assert torch.equal(y, ref)


@triton.jit
def _dynamic_kernel(x_ptr, y_ptr, off, STRICT: tl.constexpr):
    tl.use_smem()
    t = tl.load(x_ptr + tl.arange(0, 64))
    tl.default_smem()
    tl.store(y_ptr + tl.arange(0, 32), tl.load_smem(t, [off], [32], strict=STRICT))


def test_load_smem_dynamic_falls_back():
    x = torch.arange(64.0, device="cuda")
    y = torch.empty(32, device="cuda")
    _dynamic_kernel[(1, )](x, y, 40, False)
    assert torch.equal(y, torch.cat([x[40:], torch.zeros(8, device="cuda")]))  # past the end reads zero


def test_load_smem_strict_rejects_dynamic_offset(capfd):
    x = torch.arange(64.0, device="cuda")
    y = torch.empty(32, device="cuda")
    with pytest.raises(RuntimeError, match="PassManager::run failed"):
        _dynamic_kernel[(1, )](x, y, 5, True)
    # The diagnostic, with the source location of the read, goes to stderr like every MLIR error.
    assert "load_smem(strict=True) cannot be a subview: offset 0 is not a compile-time constant" in capfd.readouterr(
    ).err


@triton.jit
def _reduce_kernel(x_ptr, s_ptr, m_ptr, a_ptr, N: tl.constexpr, BM: tl.constexpr, FIXED: tl.constexpr):
    r = tl.program_id(0) * BM + tl.arange(0, BM)
    x = tl.load(x_ptr + r[:, None] * N + tl.arange(0, N)[None, :])
    if FIXED:
        tl.fixed_order()
    s = tl.sum(x, axis=1)
    m = tl.max(x, axis=1)
    a = tl.argmax(x, axis=1)
    if FIXED:
        tl.default_order()
    tl.store(s_ptr + r, s)
    tl.store(m_ptr + r, m)
    tl.store(a_ptr + r, a)


def _reduce_all_configs(x, fixed):
    M, N = x.shape
    outs = []
    for BM in (1, 2, 4):
        for nw in (1, 2, 4, 8, 16):
            s, m = torch.empty(M, device="cuda"), torch.empty(M, device="cuda")
            a = torch.empty(M, device="cuda", dtype=torch.int32)
            _reduce_kernel[(M // BM, )](x, s, m, a, N, BM, fixed, num_warps=nw)
            outs.append((s, m, a))
    return outs


def test_fixed_order_is_bitwise_reproducible():
    torch.manual_seed(0)
    # Values over eight orders of magnitude make the sum sensitive to its order.
    x = (torch.randn(64, 2048, device="cuda") * torch.logspace(-4, 4, 2048, device="cuda")).contiguous()
    outs = _reduce_all_configs(x, fixed=True)
    s0, m0, a0 = outs[0]
    for s, m, a in outs[1:]:
        assert torch.equal(s.view(torch.int32), s0.view(torch.int32))
        assert torch.equal(m, m0) and torch.equal(a, a0)
    torch.testing.assert_close(s0.double(), x.double().sum(1), atol=0.05, rtol=1e-6)
    assert torch.equal(m0, x.amax(1)) and torch.equal(a0.long(), x.argmax(1))
    # Without the hint the sums depend on the configuration: the reason the hint exists.
    stock = {tuple(s.view(torch.int32).tolist()) for s, _, _ in _reduce_all_configs(x, fixed=False)}
    assert len(stock) > 1


@triton.jit
def _helper_sum(x):
    return tl.sum(x, axis=0)


@triton.jit
def _region_reaches_callees(x_ptr, y_ptr, N: tl.constexpr, FIXED: tl.constexpr):
    x = tl.load(x_ptr + tl.arange(0, N))
    if FIXED:
        tl.fixed_order()
        s = _helper_sum(x)
        tl.default_order()
    else:
        s = _helper_sum(x)
    tl.store(y_ptr + tl.program_id(0), s + _helper_sum(x) * 0)  # the same helper outside the region stays as it was


def test_fixed_order_reaches_called_functions():
    x = torch.randn(1024, device="cuda")
    y = torch.empty(1, device="cuda")
    k = _region_reaches_callees.warmup(x, y, 1024, True, grid=(1, ))
    assert k.asm["ttir"].count("tt.reshape") == 9  # log2(1024) - 1 pairwise steps, in the region's call only
    _region_reaches_callees[(1, )](x, y, 1024, True)
    torch.testing.assert_close(y[0].double(), x.double().sum(), atol=1e-4, rtol=1e-5)
