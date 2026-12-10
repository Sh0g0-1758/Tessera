"""The source-level hints: tl.use_smem / tl.load_smem (with strict=True)."""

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
