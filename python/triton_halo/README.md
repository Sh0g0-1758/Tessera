# triton-halo

Image-processing and convolution kernels written in Triton, built on
programmer-visible shared-memory tiles (`tl.halo`). This fork adds the tiles
to the compiler.

Stock Triton gives the programmer no shared memory of their own. A 5x5 filter
in plain `tl` issues 25 overlapping global loads per output tile and relies on
L1 to merge them. The halo of each tile is handled with a mask or clamp on
every one of those loads. `tl.halo` adds one primitive instead: load a block
of an image *together with its halo* into shared memory once, then read any
number of overlapping windows from it as ordinary tensors.

```python
t = tl.halo.load(img, origin=[y0 - 2, x0 - 2], shape=[BH + 4, BW + 4],
                 bounds=[H, W], strides=[stride_h, 1], padding="reflect")
acc = tl.zeros([BH, BW], tl.float32)
for dy in tl.static_range(5):
    for dx in tl.static_range(5):
        acc += w[dy * 5 + dx] * t.window([dy, dx], [BH, BW])
```

## What the compiler extension provides

| | |
|---|---|
| **Halo tiles of any shape** | Tiles such as `[BH+4, BW+4]` don't have to be powers of two, and rows can be padded to avoid bank conflicts. They are backed by a flat buffer, so Triton's allocator and barrier insertion work on them unchanged. |
| **Border handling in the load** | `padding="zero" \| "replicate" \| "reflect"`. Coordinates are remapped once per element as the tile is filled, not on every tap. |
| **Async copies** | `cp.async` (sm_80+), vectorized up to 16 B, with zero-fill for out-of-bounds elements. The vector width comes from axis analysis of the base, strides and origin. |
| **TMA** | `tile.load_tma(desc, coords)` issues `cp.async.bulk.tensor` with an mbarrier on sm_90+ (including sm_120). `triton_halo.tma.tile_descriptor` builds the descriptor on the host. The innermost coordinate must be 16-byte aligned, which the hardware requires, so a halo is widened to an aligned column count. |
| **Windows** | `tile.window(offsets, shape, strides=..., other=...)` reads at any offset (static or dynamic, aligned or not), with any element stride (strided convolutions, dilation) and any result layout. Unaligned windows are built from aligned vector loads, so neighbouring taps share loads. |
| **Tensor cores** | A `[TH, TW, C]` window of an NHWC tile can be returned directly as the `[TH*TW, C]` operand of `tl.dot`. That makes an implicit-GEMM convolution with no im2col buffer. |
| **Writable tiles** | `tile.store` makes multi-stage kernels possible (separable filters, morphology) without a round trip through global memory. |
| **Paper API** | `tl.use_smem`, `tl.default_smem` and `tl.load_smem` reproduce the interface from *Accelerating Triton convolutions by exposing Shared Memory to the Programmer* (HiPCW 2025), lowered the way the paper describes (see below). |

It is a regular `tl` feature: it composes with `tl.dot`, autotuning and
`static_range`. It needs sm_80 or newer, including consumer Blackwell (sm_120).

## The paper's hints

A tensor loaded between `tl.use_smem()` and `tl.default_smem()` lives in shared
memory, and `tl.load_smem(tensor, offsets, shape)` reads a sub-tensor of it:

```python
tl.use_smem()
tensor = tl.load(tensor_ptr + tl.arange(0, TENSOR_SIZE))
tl.default_smem()

for j in tl.static_range(NUM_ITERS):
    tensor_smem = tl.load_smem(tensor, [j * STRIDE], [KERNEL_SIZE])
    output = tl.sum(kernel * tensor_smem)
```

As in the paper, a TTGIR pass (`halo-materialize-smem`) gives the hinted tensor
a shared layout, writes it to shared memory once with `ttg.local_alloc`, and
turns each `load_smem` into a subview (`ttg.memdesc_subslice`) followed by
`ttg.local_load`. Those are stock TritonGPU ops; the kernel above (the paper's
Figure 3, `paper_fast_conv_kernel` in `conv.py`) compiles to one `local_alloc`
and a `memdesc_subslice` / `local_load` pair per iteration.

The paper names one limitation: a subview could only split one dimension, so
there was no 2-D convolution. That is lifted here. Subviews split any number of
dimensions, and their offsets need not be multiples of their shape (upstream
requires that). The buffer is unswizzled, so an address is affine in the
coordinates and a view can start anywhere. The lowering adds the view's origin
to the base pointer, and vectorizes no wider than the origin's alignment. The
2-D version of the paper's kernel uses the same three hints:

```python
tl.use_smem()
tile = tl.load(x_ptr + plane + r * W + c, mask=..., other=0.0)  # [TH, TW] input window
tl.default_smem()

for dy in tl.static_range(K):
    for dx in tl.static_range(K):
        acc += tl.load(w_ptr + dy * K + dx) * tl.load_smem(tile, [dy, dx], [BH, BW])
```

Reads a subview cannot express (offsets that are not constants, or that run
past the tensor and read zeros) fall back to a bounds-checked `tl.halo` window.

Same kernel with and without the hints, on 3x2160x3840 f32 (`paper_conv2d`):

| K | without hints | with hints | speedup | cuDNN |
|---|---|---|---|---|
| 3x3 | 1330 us | 1321 us | 1.01x | 2824 us |
| 5x5 | 2225 us | 1646 us | 1.35x | 5921 us |
| 7x7 | 4159 us | 2462 us | 1.69x | 9525 us |
| 9x9 | 5715 us | 3098 us | 1.84x | 13244 us |

## How this differs from existing work

* **Gluon** (Triton's low-level dialect) exposes shared memory and TMA im2col,
  but you write layouts, barriers and warp roles by hand. Its im2col TMA path
  is Hopper/Blackwell datacenter only. `tl.halo` stays in the tile-level
  language and lets the compiler choose layouts.
* **TLX** (Meta) adds warp specialization and explicit buffers for GEMM and
  attention pipelines. It has no notion of a halo, border modes or
  arbitrary-offset windows.
* **The HiPCW 2025 paper** showed that exposing shared memory pays off for 1D
  convolution. Its `load_smem` subviews are 1D, power-of-two and aligned. Here
  the same API is one front end over N-d, non-power-of-two tiles with
  dynamic, unaligned, strided windows and border modes. The library adds
  non-linear filters, which have no GEMM formulation at all.
* **cuDNN / PyTorch** covers linear convolutions only. Median, morphology and
  bilateral filtering fall back to `unfold`, which materializes every window.

## The library

```python
import triton_halo as th

th.filter2d(img, kernel, padding="reflect")      # any KxK, f32/f16/u8
th.sep_filter2d(img, kx, ky)                     # both passes fused in shared memory
th.gaussian_blur(img, 9, 2.0); th.box_blur(img, 5)
th.sobel(img); th.laplacian(img)
th.erode(img, 5); th.dilate(img, (3, 7)); th.morph_gradient(img)
th.median_blur(img, 5)                           # sorting networks over windows
th.bilateral_filter(img, 5, 0.1, 2.0)
th.conv2d(x_nhwc, w, bias, stride, padding, dilation, relu=True)   # tensor cores
th.depthwise_conv2d(x_nhwc, w, stride=2, padding=1)
th.conv1d(x, w, stride=2)
```

Every operator also takes `impl="triton"`, which runs the same algorithm in
stock Triton. The benchmarks use it as the baseline.

## Sequence models

`triton_halo.sequence` holds the temporal building blocks of non-transformer sequence models, over
`[batch, channels, time]` tensors. They are written with the paper's hints rather than `tl.halo` tiles:
`causal_conv1d` (Mamba's short convolution, TCN layers, with dilation and a fused activation), `rolling_max` /
`rolling_min`, and `gated_tcn_block`, a fused WaveNet-style residual block built on `tl.dot`. Each loads a
`[channels, time + history]` tile once and reads every tap as a 2-D `tl.load_smem` view at an unaligned offset.
Results against stock Triton, eager PyTorch and `torch.compile` are in
[`bench/results/sequence_NVIDIA_GeForce_RTX_5050_Laptop_GPU.md`](bench/results/sequence_NVIDIA_GeForce_RTX_5050_Laptop_GPU.md)
(`python bench/sequence.py`).

## Benchmarks

`python bench/run.py` measures every operator against stock Triton and PyTorch
(cuDNN for convolutions). It writes `bench/results/<gpu>.{csv,md,png}`.

Measured on an RTX 5050 Laptop GPU (consumer Blackwell, sm_120, 8 GB). Times are
GPU time from CUDA-graph replay, so host launch overhead is excluded. Each
number is the median of 5 rounds, and within a round the implementations take
turns, so clock changes on the laptop hit all of them equally. Both conv2d
implementations are autotuned over the same tile configs. Full table:
[`bench/results/NVIDIA_GeForce_RTX_5050_Laptop_GPU.md`](bench/results/NVIDIA_GeForce_RTX_5050_Laptop_GPU.md).

Speedup of `tl.halo` over the same algorithm in stock Triton, and over PyTorch,
at 3840x2160:

| operator | vs stock Triton | vs PyTorch |
|---|---:|---:|
| Gaussian blur 5x5 / 15x15 / 31x31 | 1.56x / 1.52x / 1.38x | 5.2x / 5.1x / 4.4x |
| filter2d 5x5 / 7x7 | 1.08x / 1.10x | 3.3x / 3.7x |
| dilate 7x7 / 15x15 (u8) | 2.03x / 4.45x | 12x / 19x |
| median 5x5 (u8) | 1.28x | 80x |
| bilateral 5x5 | 1.09x | 90x |
| conv1d, K = 15 to 127 | 1.09x to 1.13x | 1.8x to 1.9x |

The paper's 1-D kernels (Tables I and II, 2048 elements): the `use_smem`
version is 1.2x to 2.0x faster than the original at every kernel size and
stride (1.31x at K=128 up to 2.01x at K=2 for stride 2), the same direction as
the paper reports on an A10.

**Where it does not help, and why.** Shared-memory tiles pay off when a kernel
re-reads its input. So the gain grows with the filter radius, and it is largest
for operators that read many overlapping windows per output (separable passes
fused in shared memory, morphology, median):

* *3x3 stencils* (filter2d 3x3, Sobel, dilate 3x3, median 3x3) tie with stock
  Triton (0.86x to 1.16x). With a radius of 1 the L1 cache already merges the
  overlapping loads.
* *conv2d with many channels* (the ResNet layers) is compute-bound. On this GPU
  cuBLAS reaches about 16 TFLOPs on a large fp16 GEMM, and cuDNN, stock Triton
  and `tl.halo` all run these layers at 12 to 16 TFLOPs. Cutting input traffic
  does not move a compute-bound kernel: `tl.halo` is 0.83x to 0.99x of stock
  Triton and 0.72x to 0.90x of cuDNN there. Windows feed `tl.dot` through
  `ldmatrix`, and the channel loop double-buffers its tiles
  (`tile.load(..., wait=False)` / `tl.halo.wait()`).
* *conv2d with few channels* is memory-bound, and there `tl.halo` wins: 1.19x
  over stock Triton and 1.17x over cuDNN at C=32, 256x256.
* *Depthwise convolution*: cuDNN is 1.4x to 1.9x faster than both Triton
  versions. Halo beats stock Triton on the stride-1 3x3 and 5x5 layers (1.2x),
  ties on one, and loses at stride 2 (0.84x).

![gaussian](bench/results/gaussian.png)
![morphology](bench/results/morphology.png)


## Install

Build the fork (from the repository root), then install this package without
dependencies. Otherwise pip resolves `torch`'s pinned `triton` and replaces the
fork with stock Triton:

```
pip install -e . --no-build-isolation      # the compiler fork
pip install -e python/triton_halo --no-deps
```

## Tests

```
pytest tests/          # every op, both impls, all paddings, against PyTorch
lit test/Halo          # dialect round-trip, verifier and pass tests (from the build dir)
```
