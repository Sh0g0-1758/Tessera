"""Benchmark triton_halo against the same algorithms in stock Triton and
against PyTorch (cuDNN where it applies).

    python bench/run.py                 # everything
    python bench/run.py --only median   # cases whose name contains "median"

Writes bench/results/<gpu>.csv and .md, and one plot per group.
"""

from __future__ import annotations

import argparse
import csv
import math
import pathlib
import statistics

import torch
import torch.nn.functional as F
import triton

import triton_halo as th

TORCH_PAD = {"zero": "constant", "replicate": "replicate", "reflect": "reflect"}
RESULTS = pathlib.Path(__file__).parent / "results"
ROUNDS = 5


def _pad(x, ry, rx, padding):
    return F.pad(x, (rx, rx, ry, ry), mode=TORCH_PAD[padding])


# --- PyTorch references -------------------------------------------------------


def torch_filter2d(x, w, padding):
    kh, kw = w.shape
    p = x.reshape(-1, 1, *x.shape[-2:])
    return F.conv2d(_pad(p, kh // 2, kw // 2, padding), w.to(x.dtype)[None, None]).reshape(x.shape)


def torch_sep(x, kx, ky, padding):
    p = x.reshape(-1, 1, *x.shape[-2:])
    p = F.conv2d(_pad(p, 0, kx.numel() // 2, padding), kx.to(x.dtype).view(1, 1, 1, -1))
    p = F.conv2d(_pad(p, ky.numel() // 2, 0, padding), ky.to(x.dtype).view(1, 1, -1, 1))
    return p.reshape(x.shape)


SOBEL = [[[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]], [[-1., -2., -1.], [0., 0., 0.], [1., 2., 1.]]]


def torch_sobel(x, k):
    g = F.conv2d(_pad(x.reshape(-1, 1, *x.shape[-2:]), 1, 1, "reflect"), k)
    return g.square().sum(1).sqrt().reshape(x.shape)


def torch_dilate(x, k):
    p = _pad(x.reshape(-1, 1, *x.shape[-2:]), k // 2, k // 2, "replicate")
    return F.max_pool2d(p, k, stride=1).reshape(x.shape)


def torch_median(x, k):
    p = _pad(x.reshape(-1, 1, *x.shape[-2:]), k // 2, k // 2, "replicate")
    return p.unfold(2, k, 1).unfold(3, k, 1).reshape(*x.shape, -1).median(-1).values


def torch_bilateral(x, k, sc, ss):
    r = k // 2
    p = _pad(x.reshape(-1, 1, *x.shape[-2:]), r, r, "reflect")
    patches = p.unfold(2, k, 1).unfold(3, k, 1)[:, 0]
    dy, dx = torch.meshgrid(torch.arange(k, device=x.device) - r, torch.arange(k, device=x.device) - r, indexing="ij")
    ws = torch.exp(-(dy * dy + dx * dx).float() / (2 * ss * ss))
    c = x.reshape(-1, *x.shape[-2:])[..., None, None]
    w = ws * torch.exp(-(patches - c).square() / (2 * sc * sc))
    return ((patches * w).sum((-1, -2)) / w.sum((-1, -2))).reshape(x.shape)


# --- cases --------------------------------------------------------------------


class Case:

    def __init__(self, group, name, bytes_moved, impls, flops=0):
        self.group, self.name, self.bytes, self.impls, self.flops = group, name, bytes_moved, impls, flops


def image_cases():
    cases = []
    for (h, w) in [(1080, 1920), (2160, 3840)]:
        res = f"{w}x{h}"
        x = torch.rand(3, h, w, device="cuda")
        io = 2 * x.numel() * 4
        for k in (3, 5, 7):
            wt = torch.randn(k, k, device="cuda")
            cases.append(
                Case(
                    "filter2d", f"filter2d {k}x{k} f32 {res}", io, {
                        "halo": lambda x=x, wt=wt: th.filter2d(x, wt, impl="halo"),
                        "triton": lambda x=x, wt=wt: th.filter2d(x, wt, impl="triton"),
                        "torch": lambda x=x, wt=wt: torch_filter2d(x, wt, "reflect"),
                    }))
        for k in (5, 9, 15, 31):
            g = th.gaussian_kernel1d(k, k / 6).cuda()
            cases.append(
                Case(
                    "gaussian", f"gaussian {k}x{k} f32 {res}", io, {
                        "halo": lambda x=x, k=k: th.gaussian_blur(x, k, k / 6, impl="halo"),
                        "triton": lambda x=x, k=k: th.gaussian_blur(x, k, k / 6, impl="triton"),
                        "torch": lambda x=x, g=g: torch_sep(x, g, g, "reflect"),
                    }))
        ks = torch.tensor(SOBEL, device="cuda")[:, None]
        cases.append(
            Case(
                "sobel", f"sobel f32 {res}", io, {
                    "halo": lambda x=x: th.sobel(x, impl="halo"),
                    "triton": lambda x=x: th.sobel(x, impl="triton"),
                    "torch": lambda x=x, ks=ks: torch_sobel(x, ks),
                }))
        xu = (x * 255).to(torch.uint8)
        for k in (3, 7, 15):
            cases.append(
                Case(
                    "morphology", f"dilate {k}x{k} u8 {res}", 2 * xu.numel(), {
                        "halo": lambda xu=xu, k=k: th.dilate(xu, k, impl="halo"), "triton":
                        lambda xu=xu, k=k: th.dilate(xu, k, impl="triton"), "torch":
                        lambda x=x, k=k: torch_dilate(x, k),  # max_pool2d has no uint8 kernel
                    }))
        for k in (3, 5):
            cases.append(
                Case(
                    "median", f"median {k}x{k} u8 {res}", 2 * xu.numel(), {
                        "halo": lambda xu=xu, k=k: th.median_blur(xu, k, impl="halo"),
                        "triton": lambda xu=xu, k=k: th.median_blur(xu, k, impl="triton"),
                        "torch": lambda xu=xu, k=k: torch_median(xu, k),
                    }))
        g = x[0]
        cases.append(
            Case(
                "bilateral", f"bilateral 5x5 f32 {res}", 2 * g.numel() * 4, {
                    "halo": lambda g=g: th.bilateral_filter(g, 5, 0.1, 2.0, impl="halo"),
                    "triton": lambda g=g: th.bilateral_filter(g, 5, 0.1, 2.0, impl="triton"),
                    "torch": lambda g=g: torch_bilateral(g, 5, 0.1, 2.0),
                }))
    return cases


# Tile configs (TH, TW, BN, BK) searched for both conv2d implementations, so neither is held to the other's best shape.
CONV2D_CONFIGS = [(th_, tw, bn, bk)
                  for tw in (8, 16)
                  for th_ in (4, 8, 16)
                  for bn in (32, 64, 128)
                  for bk in (16, 32, 64)
                  if 64 <= th_ * tw <= 256]


def tuned_conv2d(run):
    """Return a zero-argument function that runs ``run(config)`` with the fastest config, picked on first call."""
    best = []

    def fn():
        if not best:
            timings = []
            for cfg in CONV2D_CONFIGS:
                try:
                    timings.append((triton.testing.do_bench_cudagraph(lambda cfg=cfg: run(cfg), rep=30), cfg))
                except Exception:  # does not fit this GPU
                    continue
            best.append(min(timings)[1])
        return run(best[0])

    return fn


def conv_cases():
    cases = []
    # ResNet / UNet style layers, NHWC fp16.
    for (n, c, h, w, k, ks, s) in [(8, 64, 56, 56, 64, 3, 1), (8, 128, 28, 28, 128, 3, 1), (8, 256, 14, 14, 256, 3, 1),
                                   (8, 64, 112, 112, 128, 3, 2), (1, 32, 256, 256, 32, 3, 1),
                                   (4, 16, 128, 128, 64, 5, 1)]:
        x = torch.randn(n, h, w, c, device="cuda", dtype=torch.float16)
        wt = torch.randn(k, c, ks, ks, device="cuda", dtype=torch.float16) * 0.05
        xn = x.permute(0, 3, 1, 2)  # channels_last view for cuDNN
        p = ks // 2
        oh, ow = (h + 2 * p - ks) // s + 1, (w + 2 * p - ks) // s + 1
        flops = 2 * n * oh * ow * k * c * ks * ks
        io = (x.numel() + wt.numel() + n * oh * ow * k) * 2
        wp = th.prepare_conv2d_weight(wt)
        wcl = wt.to(memory_format=torch.channels_last)
        impls = {
            impl:
            tuned_conv2d(lambda cfg, x=x, wp=wp, s=s, p=p, impl=impl: th.conv2d(x, wp, stride=s, padding=p, impl=impl,
                                                                                weight_prepared=True, config=cfg))
            for impl in ("halo", "triton")
        }
        impls["torch"] = lambda xn=xn, wcl=wcl, s=s, p=p: F.conv2d(xn, wcl, stride=s, padding=p)
        cases.append(Case("conv2d", f"conv2d N{n} C{c} {h}x{w} K{k} {ks}x{ks} s{s}", io, impls, flops))
    for (n, c, h, w, ks, s) in [(8, 32, 112, 112, 3, 1), (8, 144, 56, 56, 3, 1), (8, 192, 28, 28, 5, 1),
                                (8, 96, 112, 112, 3, 2)]:
        x = torch.randn(n, h, w, c, device="cuda", dtype=torch.float16)
        wt = torch.randn(c, 1, ks, ks, device="cuda", dtype=torch.float16)
        xn = x.permute(0, 3, 1, 2)
        p = ks // 2
        oh, ow = (h + 2 * p - ks) // s + 1, (w + 2 * p - ks) // s + 1
        io = (x.numel() + n * oh * ow * c) * 2
        cases.append(
            Case(
                "depthwise", f"depthwise N{n} C{c} {h}x{w} {ks}x{ks} s{s}", io, {
                    "halo": lambda x=x, wt=wt, s=s, p=p: th.depthwise_conv2d(x, wt, stride=s, padding=p, impl="halo"),
                    "triton":
                    lambda x=x, wt=wt, s=s, p=p: th.depthwise_conv2d(x, wt, stride=s, padding=p, impl="triton"),
                    "torch": lambda xn=xn, wt=wt, s=s, p=p, c=c: F.conv2d(xn, wt, stride=s, padding=p, groups=c),
                }))
    for k in (3, 15, 63, 127):
        x = torch.randn(1 << 24, device="cuda")
        wt = torch.randn(k, device="cuda")
        cases.append(
            Case(
                "conv1d", f"conv1d L=16M K={k}", 2 * x.numel() * 4, {
                    "halo": lambda x=x, wt=wt: th.conv1d(x, wt, impl="halo"),
                    "triton": lambda x=x, wt=wt: th.conv1d(x, wt, impl="triton"),
                    "torch": lambda x=x, wt=wt: F.conv1d(x[None, None], wt[None, None]),
                }, 2 * x.numel() * k))
    return cases


def paper_cases():
    """Tables I and II of the paper: 1D convolution of a 2048-element tensor,
    the original kernel versus the version that stages the input with use_smem."""
    cases = []
    x = torch.randn(2048, device="cuda")
    for s in (1, 2):
        for k in (2, 4, 8, 16, 32, 64, 128):
            wt = torch.randn(k, device="cuda")
            cases.append(
                Case(
                    f"paper-s{s}", f"paper K={k} S={s}", 2 * x.numel() * 4, {
                        "halo": lambda wt=wt, s=s: th.paper_conv1d(x, wt, stride=s, use_smem=True),
                        "triton": lambda wt=wt, s=s: th.paper_conv1d(x, wt, stride=s, use_smem=False),
                    }))
    return cases


# --- driver -------------------------------------------------------------------


def bench(fn):
    """Median GPU time in ms. Replayed from a CUDA graph so that host-side launch overhead (Python argument handling,
    tensor allocation) doesn't swamp small kernels: the paper's cases run for microseconds."""
    fn()
    torch.cuda.synchronize()
    return triton.testing.do_bench_cudagraph(fn, rep=200, return_mode="median")


def plot(rows, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    groups = sorted({r["group"] for r in rows})
    for g in groups:
        rs = [r for r in rows if r["group"] == g]
        impls = [i for i in ("halo", "triton", "torch") if any(r.get(i) for r in rs)]
        fig, ax = plt.subplots(figsize=(max(6, 0.9 * len(rs) + 2), 4))
        width = 0.8 / len(impls)
        colors = {"halo": "#2a6fdb", "triton": "#9aa4b2", "torch": "#e0803c"}
        for j, impl in enumerate(impls):
            xs = [i + j * width for i in range(len(rs))]
            ax.bar(xs, [r["torch"] / r[impl] if r.get("torch") else r["triton"] / r[impl] for r in rs], width,
                   label=impl, color=colors[impl])
        ax.axhline(1.0, color="black", lw=0.8)
        ax.set_xticks([i + width * (len(impls) - 1) / 2 for i in range(len(rs))])
        ax.set_xticklabels([r["name"].replace(f"{g} ", "") for r in rs], rotation=30, ha="right", fontsize=8)
        base = "torch" if "torch" in impls else "triton"
        ax.set_ylabel(f"speedup over {base} (higher is better)")
        ax.set_title(g)
        ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(path / f"{g}.png", dpi=130)
        plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    ap.add_argument("--suite", default="all", choices=["all", "image", "conv", "paper"])
    args = ap.parse_args()
    suites = {"image": image_cases, "conv": conv_cases, "paper": paper_cases}
    names = list(suites) if args.suite == "all" else [args.suite]
    gpu = torch.cuda.get_device_name().replace(" ", "_")
    rows = []
    for s in names:
        for case in suites[s]():
            if args.only not in case.name:
                continue
            row = {"group": case.group, "name": case.name}
            # Laptop GPUs change clocks with power and temperature, so the implementations take turns over several
            # rounds: a clock drift then affects all of them alike instead of whichever happened to run last.
            times = {impl: [] for impl in case.impls}
            for _ in range(ROUNDS):
                for impl, fn in case.impls.items():
                    if times[impl] is None:
                        continue
                    try:
                        times[impl].append(bench(fn))
                    except Exception as e:  # report and keep going
                        print(f"  {case.name} [{impl}] failed: {type(e).__name__}: {str(e).splitlines()[0][:120]}")
                        times[impl] = None
            for impl, ts in times.items():
                row[impl] = statistics.median(ts) if ts else math.nan
            ms = row["halo"]
            row["halo_GBps"] = case.bytes / ms / 1e6
            row["halo_TFLOPs"] = case.flops / ms / 1e9 if case.flops else math.nan
            line = "  ".join(f"{i}={row[i]:.4f}ms" for i in case.impls)
            print(f"{case.name:44s} {line}  ({row['halo_GBps']:.0f} GB/s)", flush=True)
            rows.append(row)
            torch.cuda.empty_cache()
    RESULTS.mkdir(exist_ok=True)
    tag = gpu + (f"-{args.suite}" if args.suite != "all" else "")
    keys = ["group", "name", "halo", "triton", "torch", "halo_GBps", "halo_TFLOPs"]
    with open(RESULTS / f"{tag}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    with open(RESULTS / f"{tag}.md", "w") as f:
        f.write(f"Results on {torch.cuda.get_device_name()} (median ms, lower is better).\n\n")
        f.write("| case | halo | stock Triton | PyTorch | vs Triton | vs PyTorch |\n|---|---:|---:|---:|---:|---:|\n")
        for r in rows:
            t, p = r.get("triton", math.nan), r.get("torch", math.nan)
            f.write(f"| {r['name']} | {r['halo']:.4f} | {t:.4f} | {p:.4f} | {t / r['halo']:.2f}x | "
                    f"{p / r['halo']:.2f}x |\n")
    plot(rows, RESULTS)


if __name__ == "__main__":
    main()
