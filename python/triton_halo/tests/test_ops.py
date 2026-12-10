import pytest
import torch
import torch.nn.functional as F

import triton_halo as th

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")

IMPLS = ["halo", "triton"]
TORCH_PAD = {"zero": "constant", "replicate": "replicate", "reflect": "reflect"}
SHAPES = [(64, 64), (37, 101), (130, 257)]


def ref_filter2d(x, w, padding):
    kh, kw = w.shape
    planes = x.reshape(-1, 1, *x.shape[-2:]).float()
    planes = F.pad(planes, (kw // 2, kw // 2, kh // 2, kh // 2), mode=TORCH_PAD[padding])
    return F.conv2d(planes, w.float()[None, None]).reshape(x.shape)


@pytest.mark.parametrize("impl", IMPLS)
@pytest.mark.parametrize("padding", ["zero", "replicate", "reflect"])
@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("ksize", [3, 5, 7])
def test_filter2d(impl, padding, shape, ksize):
    torch.manual_seed(0)
    x = torch.randn(2, *shape, device="cuda")
    w = torch.randn(ksize, ksize, device="cuda")
    y = th.filter2d(x, w, padding=padding, impl=impl)
    torch.testing.assert_close(y, ref_filter2d(x, w, padding), atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("impl", IMPLS)
@pytest.mark.parametrize("padding", ["zero", "reflect"])
@pytest.mark.parametrize("ksizes", [(3, 3), (5, 3), (7, 9), (15, 15)])
def test_sep_filter2d(impl, padding, ksizes):
    torch.manual_seed(0)
    x = torch.randn(3, 99, 211, device="cuda")
    kx = torch.randn(ksizes[0], device="cuda")
    ky = torch.randn(ksizes[1], device="cuda")
    y = th.sep_filter2d(x, kx, ky, padding=padding, impl=impl)
    torch.testing.assert_close(y, ref_filter2d(x, torch.outer(ky, kx), padding), atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("impl", IMPLS)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_gaussian_blur(impl, dtype):
    torch.manual_seed(0)
    x = torch.rand(1, 3, 120, 160, device="cuda", dtype=dtype)
    y = th.gaussian_blur(x, 7, 1.5, impl=impl)
    k = th.gaussian_kernel1d(7, 1.5).cuda()
    ref = ref_filter2d(x.float(), torch.outer(k, k), "reflect")
    torch.testing.assert_close(y.float(), ref, atol=2e-3 if dtype == torch.float16 else 1e-5, rtol=1e-3)


@pytest.mark.parametrize("impl", IMPLS)
def test_sobel(impl):
    torch.manual_seed(0)
    x = torch.rand(97, 133, device="cuda")
    gx = ref_filter2d(x, torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]], device="cuda"), "reflect")
    gy = ref_filter2d(x, torch.tensor([[-1., -2., -1.], [0., 0., 0.], [1., 2., 1.]], device="cuda"), "reflect")
    torch.testing.assert_close(th.sobel(x, impl=impl), torch.sqrt(gx * gx + gy * gy), atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("impl", IMPLS)
@pytest.mark.parametrize("dtype", [torch.float32, torch.uint8])
@pytest.mark.parametrize("ksize", [3, 5, (3, 7)])
def test_morphology(impl, dtype, ksize):
    torch.manual_seed(0)
    x = (torch.rand(2, 77, 150, device="cuda") * 255).to(dtype)
    kh, kw = (ksize, ksize) if isinstance(ksize, int) else ksize
    xf = x.float()[:, None]
    dil = F.max_pool2d(xf, (kh, kw), stride=1, padding=(kh // 2, kw // 2))[:, 0].to(dtype)
    ero = (-F.max_pool2d(-xf, (kh, kw), stride=1, padding=(kh // 2, kw // 2)))[:, 0].to(dtype)
    torch.testing.assert_close(th.dilate(x, ksize, impl=impl), dil, atol=0, rtol=0)
    torch.testing.assert_close(th.erode(x, ksize, impl=impl), ero, atol=0, rtol=0)


@pytest.mark.parametrize("impl", IMPLS)
@pytest.mark.parametrize("dtype", [torch.float32, torch.uint8])
@pytest.mark.parametrize("ksize", [3, 5])
def test_median(impl, dtype, ksize):
    torch.manual_seed(0)
    x = (torch.rand(2, 65, 131, device="cuda") * 255).to(dtype)
    r = ksize // 2
    xp = F.pad(x.float()[:, None], (r, r, r, r), mode="replicate")
    ref = xp.unfold(2, ksize, 1).unfold(3, ksize, 1).reshape(*x.shape, -1).median(-1).values.to(dtype)
    torch.testing.assert_close(th.median_blur(x, ksize, impl=impl), ref, atol=0, rtol=0)


@pytest.mark.parametrize("impl", IMPLS)
def test_bilateral(impl):
    torch.manual_seed(0)
    x = torch.rand(70, 90, device="cuda")
    k, sc, ss = 5, 0.1, 2.0
    r = k // 2
    xp = F.pad(x[None, None], (r, r, r, r), mode="reflect")
    patches = xp.unfold(2, k, 1).unfold(3, k, 1)[0, 0]  # [H, W, k, k]
    dy, dx = torch.meshgrid(torch.arange(k) - r, torch.arange(k) - r, indexing="ij")
    ws = torch.exp(-(dy**2 + dx**2).float().cuda() / (2 * ss * ss))
    wr = torch.exp(-(patches - x[..., None, None])**2 / (2 * sc * sc))
    ref = (patches * ws * wr).sum((-1, -2)) / (ws * wr).sum((-1, -2))
    torch.testing.assert_close(th.bilateral_filter(x, k, sc, ss, impl=impl), ref, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("impl", IMPLS)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("cfg", [
    # N, C, H, W, K, ksize, stride, padding, dilation
    (2, 64, 28, 28, 128, 3, 1, 1, 1),
    (1, 32, 17, 23, 48, 3, 1, 1, 1),
    (1, 64, 32, 32, 64, 3, 2, 1, 1),
    (1, 32, 20, 20, 32, 3, 1, 2, 2),
    (1, 16, 30, 30, 64, 5, 1, 2, 1),
    (2, 128, 14, 14, 256, 1, 1, 0, 1),
])
def test_conv2d(impl, dtype, cfg):
    torch.manual_seed(0)
    N, C, H, W, K, ks, s, p, d = cfg
    x = torch.randn(N, C, H, W, device="cuda", dtype=dtype)
    w = torch.randn(K, C, ks, ks, device="cuda", dtype=dtype) / (C * ks * ks)**0.5
    b = torch.randn(K, device="cuda", dtype=dtype)
    ref = F.relu(F.conv2d(x.float(), w.float(), b.float(), stride=s, padding=p, dilation=d))
    y = th.conv2d(x.permute(0, 2, 3, 1).contiguous(), w, b, stride=s, padding=p, dilation=d, relu=True, impl=impl)
    torch.testing.assert_close(y.permute(0, 3, 1, 2).float(), ref, atol=3e-2, rtol=3e-2)


@pytest.mark.parametrize("impl", IMPLS)
@pytest.mark.parametrize("cfg", [(2, 32, 56, 56, 3, 1, 1), (1, 96, 28, 28, 3, 2, 1), (1, 64, 15, 17, 5, 1, 2)])
def test_depthwise_conv2d(impl, cfg):
    torch.manual_seed(0)
    N, C, H, W, ks, s, p = cfg
    x = torch.randn(N, C, H, W, device="cuda", dtype=torch.float16)
    w = torch.randn(C, 1, ks, ks, device="cuda", dtype=torch.float16)
    ref = F.conv2d(x.float(), w.float(), stride=s, padding=p, groups=C)
    y = th.depthwise_conv2d(x.permute(0, 2, 3, 1).contiguous(), w, stride=s, padding=p, impl=impl)
    torch.testing.assert_close(y.permute(0, 3, 1, 2).float(), ref, atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize("impl", IMPLS)
@pytest.mark.parametrize("K,S", [(3, 1), (16, 2), (128, 1), (31, 3)])
def test_conv1d(impl, K, S):
    torch.manual_seed(0)
    x = torch.randn(10000, device="cuda")
    w = torch.randn(K, device="cuda")
    # In fp64: cuDNN computes fp32 convolutions in TF32 by default, which is less exact than the kernels under test.
    ref = F.conv1d(x[None, None].double(), w[None, None].double(), stride=S)[0, 0].float()
    torch.testing.assert_close(th.conv1d(x, w, stride=S, impl=impl), ref, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("use_smem", [False, True])
@pytest.mark.parametrize("K,S", [(8, 1), (16, 2), (32, 1)])
def test_paper_conv1d(use_smem, K, S):
    torch.manual_seed(0)
    x = torch.randn(256, device="cuda")
    w = torch.randn(K, device="cuda")
    ref = F.conv1d(x[None, None], w[None, None], stride=S)[0, 0]
    torch.testing.assert_close(th.paper_conv1d(x, w, stride=S, use_smem=use_smem), ref, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("use_smem", [False, True])
@pytest.mark.parametrize("K", [1, 3, 5, 9])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_paper_conv2d(use_smem, K, dtype):
    # The paper's hints in 2-D: a 2-D tile under use_smem, read with 2-D, unaligned load_smem subviews.
    torch.manual_seed(0)
    x = torch.randn(2, 61, 77, device="cuda").to(dtype)
    w = torch.randn(K, K, device="cuda")
    ref = F.conv2d(x[:, None].double(), w.to(dtype)[None, None].double(), padding=K // 2)[:, 0]
    tol = 1e-4 if dtype == torch.float32 else 2e-2
    torch.testing.assert_close(th.paper_conv2d(x, w, use_smem=use_smem).double(), ref, atol=tol, rtol=tol)


def test_paper_conv2d_lowers_to_subviews():
    # The hinted kernel lowers the way the paper describes: one local_alloc, then memdesc_subslice + local_load per tap.
    from triton_halo import conv

    x = torch.randn(1, 40, 40, device="cuda")
    y = torch.empty_like(x)
    w = torch.randn(3, 3, device="cuda")
    ir = conv.paper_fast_conv2d_kernel.warmup(x, w, y, 40, 40, 3, 16, 32, 32, 64, grid=(1, )).asm["ttgir"]
    assert ir.count("ttg.local_alloc") == 1
    assert ir.count("ttg.memdesc_subslice") == 9
    assert ir.count("ttg.local_load") == 9
    assert "halo." not in ir
