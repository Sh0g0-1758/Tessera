"""Benchmarks for the sequence-model kernels: tl.halo hints vs the same kernel in stock Triton, eager PyTorch and
torch.compile (Inductor). Run from outside the triton source tree: python bench/sequence.py [--quick]."""

import argparse
import statistics
import sys

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

import triton_halo as th

ROUNDS = 5


def bench(fns, rounds=ROUNDS):
    # Interleaved rounds and medians: the laptop GPU this was written on changes clocks under thermal load.
    times = {k: [] for k in fns}
    for _ in range(rounds):
        for k, f in fns.items():
            times[k].append(triton.testing.do_bench_cudagraph(f, rep=50))
    return {k: statistics.median(v) * 1e3 for k, v in times.items()}


def causal_eager(x, w, dil, act):
    K = w.shape[1]
    y = F.conv1d(x, w[:, None], padding=(K - 1) * dil, dilation=dil, groups=x.shape[1])[..., :x.shape[-1]]
    return F.silu(y) if act == "silu" else y


def rolling_eager(x, W):
    return F.pad(x, (W - 1, 0), value=float("-inf")).unfold(-1, W, 1).amax(-1)


def gated_eager(x, wf, wg, wo, dil):
    pad = (wf.shape[-1] - 1) * dil
    xp = F.pad(x, (pad, 0))
    z = torch.tanh(F.conv1d(xp, wf, dilation=dil)) * torch.sigmoid(F.conv1d(xp, wg, dilation=dil))
    return x + F.conv1d(z, wo[..., None])


def row(name, r, ref="triton"):
    cells = " | ".join(f"{r[k]:.0f}" for k in r)
    print(f"| {name} | {cells} | {r[ref] / r['halo']:.2f}x | {r['compile'] / r['halo']:.2f}x |")
    sys.stdout.flush()


@triton.jit
def layer_norm(x_ptr, y_ptr, N: tl.constexpr, FIXED: tl.constexpr):
    r = tl.program_id(0)
    x = tl.load(x_ptr + r * N + tl.arange(0, N)).to(tl.float32)
    if FIXED:
        tl.fixed_order()
    mean = tl.sum(x, 0) / N
    d = x - mean
    var = tl.sum(d * d, 0) / N
    if FIXED:
        tl.default_order()
    tl.store(y_ptr + r * N + tl.arange(0, N), (d * tl.rsqrt(var + 1e-5)).to(y_ptr.dtype.element_ty))


def fixed_order_section():
    print("\n## tl.fixed_order(): LayerNorm, 16384 rows x 1024 (fp16)\n")
    x = torch.randn(16384, 1024, device="cuda", dtype=torch.float16) * 3 + 1
    y = torch.empty_like(x)
    patterns = {}
    for fixed in (False, True):
        outs = set()
        for nw in (1, 2, 4, 8):
            layer_norm[(x.shape[0], )](x, y, 1024, fixed, num_warps=nw)
            outs.add(y.cpu().numpy().tobytes())
        patterns[fixed] = len(outs)
    r = bench({(f, nw): (lambda f=f, nw=nw: layer_norm[(x.shape[0], )](x, y, 1024, f, num_warps=nw))
               for f in (False, True)
               for nw in (2, 4, 8)})
    print(
        "| | distinct outputs for num_warps 1, 2, 4, 8 | num_warps=2 | num_warps=4 | num_warps=8 |\n|---|---|---|---|---|"
    )
    for f, name in ((False, "tl.sum"), (True, "tl.sum in tl.fixed_order()")):
        print(f"| {name} | {patterns[f]} | " + " | ".join(f"{r[(f, nw)]:.0f} us" for nw in (2, 4, 8)) + " |")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    torch.manual_seed(0)
    dev = "cuda"
    print(f"# {torch.cuda.get_device_name()}, times in microseconds (median of {ROUNDS} interleaved rounds)\n")
    hdr = "| case | halo | triton | eager | compile | vs triton | vs compile |\n|---|---|---|---|---|---|---|"

    print("## Depthwise causal conv1d (fp16, [B, C, T])\n")
    print(hdr)
    cases = [("Mamba-130m short conv, B8 C1536 T2048 K4 +SiLU", 8, 1536, 2048, 4, 1, "silu"),
             ("Mamba short conv, B1 C1536 T2048 K4 +SiLU (L2 resident)", 1, 1536, 2048, 4, 1, "silu"),
             ("long series, B4 C256 T16384 K16", 4, 256, 16384, 16, 1, None),
             ("long series, B4 C256 T16384 K64", 4, 256, 16384, 64, 1, None),
             ("TCN layer, B4 C256 T16384 K3 d=64", 4, 256, 16384, 3, 64, None),
             ("TCN layer, B4 C256 T16384 K8 d=32", 4, 256, 16384, 8, 32, None)]
    for name, B, C, T, K, dil, act in cases[:3] if args.quick else cases:
        x = torch.randn(B, C, T, device=dev, dtype=torch.float16)
        w = torch.randn(C, K, device=dev, dtype=torch.float16)
        comp = torch.compile(lambda x, w, dil=dil, act=act: causal_eager(x, w, dil, act))
        comp(x, w)
        row(
            name,
            bench({
                "halo": lambda: th.causal_conv1d(x, w, dilation=dil, activation=act), "triton":
                lambda: th.causal_conv1d(x, w, dilation=dil, activation=act, impl="triton"), "eager":
                lambda: causal_eager(x, w, dil, act), "compile": lambda: comp(x, w)
            }))

    print("\n## Rolling max over time (fp32, 1024 series x 8192 steps)\n")
    print(hdr)
    x = torch.randn(1024, 8192, device=dev)
    for W in (8, 32) if args.quick else (8, 16, 32, 64, 128):
        comp = torch.compile(lambda x, W=W: rolling_eager(x, W))
        comp(x)
        row(
            f"window {W}",
            bench({
                "halo": lambda: th.rolling_max(x, W), "triton": lambda: th.rolling_max(x, W, impl="triton"), "eager":
                lambda: rolling_eager(x, W), "compile": lambda: comp(x)
            }))

    print("\n## Fused gated TCN block (fp16, B8 T8192): y = x + Wo (tanh(Wf * x) . sigmoid(Wg * x))\n")
    print(hdr)
    for C, K, dil in [(32, 2, 1), (64, 2, 8)] if args.quick else [(32, 2, 1), (32, 3, 16), (64, 2, 8), (64, 3, 32),
                                                                  (128, 2, 16)]:
        x = torch.randn(8, C, 8192, device=dev, dtype=torch.float16) * 0.5
        wf = torch.randn(C, C, K, device=dev, dtype=torch.float16) / C**0.5
        wg = torch.randn(C, C, K, device=dev, dtype=torch.float16) / C**0.5
        wo = torch.randn(C, C, device=dev, dtype=torch.float16) / C**0.5
        comp = torch.compile(lambda x, dil=dil, wf=wf, wg=wg, wo=wo: gated_eager(x, wf, wg, wo, dil))
        comp(x)
        row(
            f"C{C} K{K} d={dil}",
            bench({
                "halo": lambda: th.gated_tcn_block(x, wf, wg, wo, dil), "triton":
                lambda: th.gated_tcn_block(x, wf, wg, wo, dil, impl="triton"), "eager":
                lambda: gated_eager(x, wf, wg, wo, dil), "compile": lambda: comp(x)
            }))

    fixed_order_section()


if __name__ == "__main__":
    main()
