import pytest
import torch
import torch.nn.functional as F

import triton_halo as th

IMPLS = ["halo", "triton"]


def causal_ref(x, w, b, dil, act):
    K, L = w.shape[1], x.shape[-1]
    y = F.conv1d(x.double(),
                 w.double()[:, None], None if b is None else b.double(), padding=(K - 1) * dil, dilation=dil,
                 groups=x.shape[1])[..., :L]
    return {None: y, "silu": F.silu(y), "relu": F.relu(y)}[act]


@pytest.mark.parametrize("impl", IMPLS)
@pytest.mark.parametrize("B,D,L,K,dil,act,dtype",
                         [(2, 37, 1000, 4, 1, "silu", torch.float16),  # Mamba's short convolution
                          (1, 64, 4096, 3, 64, None, torch.float32),  # TCN layer
                          (3, 5, 333, 2, 128, "relu", torch.float32),  # receptive field longer than the sequence
                          (2, 16, 2048, 16, 1, None, torch.bfloat16), (1, 8, 8192, 2, 512, None, torch.float16),
                          (1, 3, 1, 4, 1, None, torch.float32),  # a single time step
                          ])
def test_causal_conv1d(impl, B, D, L, K, dil, act, dtype):
    torch.manual_seed(0)
    x = torch.randn(B, D, L, device="cuda", dtype=dtype)
    w = torch.randn(D, K, device="cuda", dtype=dtype)
    b = torch.randn(D, device="cuda", dtype=dtype)
    tol = 1e-4 if dtype == torch.float32 else 3e-2
    y = th.causal_conv1d(x, w, b, dilation=dil, activation=act, impl=impl)
    torch.testing.assert_close(y.double(), causal_ref(x, w, b, dil, act), atol=4 * tol, rtol=tol)


def test_causal_conv1d_rejects_bad_weight():
    x = torch.randn(1, 4, 16, device="cuda")
    with pytest.raises(ValueError, match="weight must be"):
        th.causal_conv1d(x, torch.randn(3, 2, device="cuda"))


@pytest.mark.parametrize("impl", IMPLS)
@pytest.mark.parametrize("window", [1, 2, 5, 16, 64, 100])
def test_rolling(impl, window):
    torch.manual_seed(0)
    x = torch.randn(3, 7, 999, device="cuda")
    lo = F.pad(x, (window - 1, 0), value=float("-inf")).unfold(-1, window, 1).amax(-1)
    hi = F.pad(x, (window - 1, 0), value=float("inf")).unfold(-1, window, 1).amin(-1)
    torch.testing.assert_close(th.rolling_max(x, window, impl=impl), lo)
    torch.testing.assert_close(th.rolling_min(x, window, impl=impl), hi)


@pytest.mark.parametrize("impl", IMPLS)
@pytest.mark.parametrize("B,C,L,K,dil", [(2, 32, 1000, 2, 1), (1, 64, 4096, 2, 16), (2, 16, 777, 3, 4),
                                         (1, 128, 2048, 2, 32)])
def test_gated_tcn_block(impl, B, C, L, K, dil):
    torch.manual_seed(0)
    x = torch.randn(B, C, L, device="cuda", dtype=torch.float16) * 0.5
    wf, wg = (torch.randn(C, C, K, device="cuda") / C**0.5 for _ in range(2))
    wo = torch.randn(C, C, device="cuda") / C**0.5
    xd, pad = x.double(), (K - 1) * dil
    h = F.conv1d(F.pad(xd, (pad, 0)), wf.half().double(), dilation=dil)
    g = F.conv1d(F.pad(xd, (pad, 0)), wg.half().double(), dilation=dil)
    z = (torch.tanh(h) * torch.sigmoid(g)).half().double()
    ref = xd + torch.einsum("oc,bct->bot", wo.half().double(), z)
    y = th.gated_tcn_block(x, wf, wg, wo, dilation=dil, impl=impl)
    torch.testing.assert_close(y.double(), ref, atol=3e-2, rtol=3e-2)


def test_gated_tcn_block_rejects_long_receptive_field():
    x = torch.randn(1, 128, 4096, device="cuda", dtype=torch.float16)
    w = torch.randn(128, 128, 2, device="cuda")
    with pytest.raises(ValueError, match="receptive field"):
        th.gated_tcn_block(x, w, w, w[..., 0], dilation=1024)
