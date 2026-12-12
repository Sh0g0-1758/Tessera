# Tessera

Tessera is a fork of [Triton](https://github.com/triton-lang/triton). A kernel's author knows things its compiler can
only infer: which data will be reread, and which results must never drift. Tessera lets the author say so, as hints
in the source, and the compiler either honours each hint or explains why it can't.

Open-source ML compilers are tuned for matmuls and attention. Everything else is left to heuristics, and its
performance is hard to predict:

* temporal convolutions: Mamba's short convolution, TCN and WaveNet stacks;
* windowed features over time series, such as rolling extrema;
* stencils and image filters;
* any kernel whose numerics must not move when a heuristic does.

Stock Triton cannot say "load this tile once, then read it at every offset the filter needs", nor "this sum must
be bitwise reproducible". Tessera says both as tile-level hints, without descending to a lower-level language. Here
is a depthwise causal convolution, the building block of Mamba and TCNs:

```python
@triton.jit
def causal_conv(x_ptr, w_ptr, y_ptr, L, K: tl.constexpr, DIL: tl.constexpr, BC: tl.constexpr, BT: tl.constexpr):
    c = tl.program_id(1) * BC + tl.arange(0, BC)[:, None]
    t0 = tl.program_id(0) * BT
    HIST: tl.constexpr = (K - 1) * DIL                # history each output needs, at most BT
    s = t0 - BT + tl.arange(0, 2 * BT)[None, :]       # [BC, 2 * BT]: the output block and the BT steps before it

    tl.use_smem()                                     # loads in this region stay in shared memory
    tile = tl.load(x_ptr + c * L + s, mask=(s >= t0 - HIST) & (s >= 0) & (s < L), other=0.0)  # only the history read
    tl.default_smem()

    acc = tl.zeros([BC, BT], tl.float32)
    for k in tl.static_range(K):                      # each tap is a view of the tile, at an unaligned offset
        tap = tl.load_smem(tile, [0, BT - HIST + k * DIL], [BC, BT], strict=True)
        acc += tl.load(w_ptr + c * K + k) * tap
    t = t0 + tl.arange(0, BT)[None, :]
    tl.store(y_ptr + c * L + t, acc, mask=t < L)
```

Without the hints, each of the K taps is its own masked global load of nearly the same data. With them, the input
crosses from global memory once, and every tap is a view of it in shared memory. `strict=True` makes that a
guarantee: a tap that cannot be a view fails to compile, rather than quietly falling back to a copy.

The second promise, a sum that never drifts, is a region around the reduction:

```python
tl.fixed_order()
total = tl.sum(x, axis=0)
tl.default_order()
```

Inside the region, elements are added in one fixed order whatever `num_warps` or layout the autotuner chooses, so
retuning a kernel can no longer change its result.

## The hints

| Hint | What the compiler does |
|---|---|
| `tl.use_smem()` / `tl.default_smem()` | A tensor loaded in the region is written to shared memory once (`ttg.local_alloc`); every later use reads it back (`ttg.local_load`). |
| `tl.load_smem(t, offsets, shape)` | Reads a sub-tensor of `t` as a shared-memory view (`ttg.memdesc_subslice` + `ttg.local_load`). Offsets may be any compile-time constant, in any dimension, aligned or not. `t` may also be a computed tensor, which makes `load_smem` a way to shift registers by a constant without touching global memory. |
| `strict=True` | If a read cannot be a view, because an offset is not a compile-time constant or the view overruns the tensor, compilation stops and names the reason, rather than settling for a bounds-checked copy. |
| `MLIR_ENABLE_DIAGNOSTICS=remarks` | Each shared-memory hint reports how it was lowered, for example `load_smem: subview of the shared tile at [0, 5]`, or `load_smem: falls back to a bounds-checked copy of the tensor, because offset 1 is not a compile-time constant`. |
| `tl.fixed_order()` / `tl.default_order()` | Reductions in the region combine elements in a fixed pairwise tree over their logical indices. The bits are the same for any `num_warps`, layout or number of rows per program, so autotuning cannot move the numerics. The reduced length must stay fixed: a reduction split across loop iterations still accumulates in loop order. Covers `tl.sum`, `tl.max`, `tl.reduce` and everything built on them, including other `@jit` functions called inside the region. |
| `tl.halo.*` | Explicit tiles, for when a hint is not enough: border modes (zero, replicate, reflect), `cp.async` and TMA fills, windows at any offset or stride, and `ldmatrix` reads for `tl.dot`. |

## Explicit tiles: `tl.halo`

Hints suit kernels that already exist: mark a load, read views of it. Some kernels are built around their
shared-memory tile from the start (stencils, image filters, convolutions with borders), and for those `tl.halo` hands
you the tile itself: a block of shared memory you allocate, fill from global memory together with its halo, and read
back as many overlapping windows as you need.

```python
# A 5x5 filter over a [BH, BW] output block: load the block plus a 2-pixel halo once, reflecting at the image border.
t = tl.halo.load(img_ptr, origin=[y0 - 2, x0 - 2], shape=[BH + 4, BW + 4],
                 bounds=[H, W], strides=[stride_h, 1], padding="reflect")
acc = tl.zeros([BH, BW], tl.float32)
for dy in tl.static_range(5):
    for dx in tl.static_range(5):
        acc += tl.load(w_ptr + dy * 5 + dx) * t.window([dy, dx], [BH, BW])
```

Tiles go further than hints in three ways. Their shape is free: `[BH + 4, BW + 4]` need not be a power of two, so a
halo costs exactly what it covers. Their borders are settled once, as the tile fills, and never again on any tap. And
their windows can stride, for strided and dilated convolutions, landing directly in the layout a `tl.dot` operand
expects.

### Filling a tile

| Call | What it does |
|---|---|
| `tl.halo.load(ptr, origin, shape, bounds, strides, padding="zero", pad=0)` | Allocates a tile and copies `ptr[origin + i]` for every `i` in `shape`. `origin` may be negative and the tile may overrun `bounds`; such elements follow `padding`: `"zero"`, `"replicate"` (clamp to the edge) or `"reflect"` (mirror without repeating the edge, as in `cv2.BORDER_REFLECT_101`). Each thread copies the widest vector alignment analysis can prove: `cp.async` for 4, 8 or 16 bytes, ordinary loads below that. The tile is complete when the call returns. |
| `tl.halo.alloc(shape, dtype, pad=0, num_buffers=1)` | Allocates an empty tile. `pad` adds elements after each row, so that rows begin on different banks. `num_buffers` allocates several buffers of one shape; `t.index(i)` selects one. |
| `t.load(ptr, origin, bounds, strides, padding, wait=True)` | Refills a tile. With `wait=False` the copy is only issued, so a loop can fill one buffer while computing on another; call `tl.halo.wait()` before reading it. |
| `tl.halo.wait()` | Waits for every copy issued with `wait=False`. It is also a barrier, so tiles read before it may be refilled after it. |
| `tl.halo.load_tma(desc, coords, shape, dtype)` / `t.load_tma(desc, coords, bar, phase)` | Fills a tile with one TMA copy (`cp.async.bulk.tensor`, sm_90 and newer, sm_120 included). `triton_halo.tma.tile_descriptor(tensor, box)` builds the descriptor on the host. Out-of-bounds elements read as zero. The hardware requires the innermost coordinate to be a multiple of 16 bytes, so a halo widens to an aligned column count. A `tl.halo.barrier()` and the phase parity let one barrier serve a whole loop. |

### Reading a tile

| Call | What it does |
|---|---|
| `t.window(offsets, shape, strides=None, other=None, reshape=None)` | Returns the register tensor `t[offsets + w * strides]` for every index `w` of `shape`. `offsets` may be runtime values, aligned or not. `strides` steps through the tile, for strided and dilated convolutions. `other` fills elements outside the tile; without it, the window must lie inside. `reshape` returns the window in another row-major shape: a `[TH, TW, C]` window of an NHWC tile, reshaped to `[TH * TW, C]`, is the A operand of an implicit-GEMM convolution, with no im2col buffer. |
| `t.store(value, offsets=None, mask_bounds=False)` | Writes a register tensor into the tile. With `mask_bounds=True`, elements past the tile are dropped, so a power-of-two block can fill a tile of any shape piece by piece. Writable tiles let multi-stage kernels, such as separable filters and morphology, keep intermediates in shared memory rather than round-tripping through global memory. |

A double-buffered implicit-GEMM loop over channels (`triton_halo.conv` does the same with two separate tiles):

```python
tiles = tl.halo.alloc([TH, TW, BK], tl.float16, num_buffers=2)
tiles.index(0).load(x_ptr, origin=[y0, x0, 0], bounds=[H, W, C], strides=[W * C, C, 1])
for k in range(0, C, BK):
    tl.halo.wait()                                   # this buffer is ready, the other is free
    nxt = tiles.index((k // BK + 1) % 2)
    nxt.load(x_ptr, origin=[y0, x0, k + BK], bounds=[H, W, C], strides=[W * C, C, 1], wait=False)
    a = tiles.index((k // BK) % 2).window([0, 0, 0], [TH, TW, BK], reshape=[TH * TW, BK])
    acc = tl.dot(a, tl.load(w_ptrs + k * N), acc)
```

### How tiles compile

Every tile call becomes an op of the `halo` dialect (`halo.load`, `halo.tma_load`, `halo.window`, `halo.store`) over
a flat `ttg.local_alloc` buffer, so Triton's own shared-memory allocator and barrier insertion handle tiles with no
changes of their own.

Fills are as wide as the facts allow. `halo-assign-vector-width` runs axis analysis over the base pointer, origin,
bounds and strides, and gives each copy the widest vector it can prove; border modes remap each coordinate once, as
the tile fills.

Windows take whatever shape their users need. A window computes the address of every element it reads, so it can
produce any register layout, and `halo-fold-window-layouts` folds layout conversions into it rather than paying for a
round trip through shared memory. At a constant, unaligned offset, a window is assembled from aligned vector loads,
which neighbouring taps then share. A 16-bit window feeding `tl.dot` as its A operand is read with `ldmatrix.x4`
whenever its offsets and row pitches allow.

## How it compiles

The hints meet the compiler at three points.

At TTIR, `halo-fixed-order-reduce` rewrites each marked `tt.reduce` over N elements as log2(N) reductions of size 2.
Each step reshapes the reduced axis from `[n]` to `[n/2, 2]` and reduces the pair, so at every level element 2i meets
2i+1. The tree depends on N alone, never on how elements are spread across threads. Neighbours usually share a
thread, so the first levels move no data: on LayerNorm the cost is 0 to 7%, within run-to-run noise.

At TTGIR, `halo-materialize-smem` lowers the hints to stock TritonGPU ops; only a non-strict read that cannot be a
view becomes a `halo.window` copy. Each hinted tensor receives an affine, unswizzled shared layout, and tiles with two
or more dimensions and rows of at least 64 bytes gain 16 bytes of padding per row, so a column of consecutive rows
spans different banks.

At lowering, one rule changes. Upstream combines a view's origin with the coordinates inside it by XOR, which forces
a view to start at a multiple of its own shape. For views of an affine `local_alloc`, Tessera adds the origin instead,
and vectorizes no wider than the origin's alignment allows. It does so only when a constant origin truly overlaps the
view's address bits; every other view, upstream's pipelining buffers included, lowers exactly as before, and the
verifier rejects unaligned views of anything but a `local_alloc`.

## Results

Every number below comes from one NVIDIA GeForce RTX 5050 (Blackwell, sm_120). The sequence kernels run twice, with
and without the hints (`impl="halo"` against `impl="triton"`), so "vs Triton" measures the hints and nothing else.
The image filters set a kernel built on `tl.halo` tiles against a stock-Triton kernel for the same filter. "PyTorch"
is the faster of eager PyTorch and `torch.compile` (Inductor). Times are in microseconds, each the median of 5
interleaved rounds; clocks drift under sustained load, so the ratios deserve more trust than the absolute times. The
full tables, with eager and Inductor kept apart, are in
[`python/triton_halo/bench/results`](python/triton_halo/bench/results).

### Sequence models

Depthwise causal convolutions and rolling maxima, from `triton_halo.causal_conv1d` and `triton_halo.rolling_max`:

| Workload | Tessera | stock Triton | PyTorch | vs Triton | vs PyTorch |
|---|---|---|---|---|---|
| Mamba short conv, B8 C1536 T2048 K4 + SiLU | 868 | 948 | 3157 | 1.09x | 3.6x |
| same, B1 (fits in L2, decode-sized) | 33 | 47 | 117 | 1.45x | 3.6x |
| causal conv, B4 C256 T16384, K16 | 671 | 1251 | 2788 | 1.86x | 4.2x |
| causal conv, B4 C256 T16384, K64 | 1193 | 4067 | 19914 | 3.41x | 17x |
| rolling max, 1024 series x 8192 steps, window 32 | 575 | 1143 | 1611 | 1.99x | 2.8x |
| rolling max, window 64 | 724 | 1996 | 2751 | 2.76x | 3.8x |
| rolling max, window 128 | 960 | 3525 | 3788 | 3.67x | 3.9x |

At window 64, `torch.compile` runs 3.7x slower than eager PyTorch (10.3 ms against 2.8 ms), so that row compares
against eager.

### Reproducible reductions

A LayerNorm over 16384 rows of 1024 fp16 values, run at four values of `num_warps`:

| | distinct results over num_warps 1, 2, 4, 8 | best time |
|---|---|---|
| `tl.sum` | 4 | 318 us (num_warps=4) |
| `tl.sum` inside `tl.fixed_order()` | 1 | 302 us (num_warps=4) |

The fixed order gave one answer where `tl.sum` gave four, and in this run it was also the faster of the two; other
runs measured it up to 7% slower, within run-to-run noise.

### Images

Three filters on 3-channel 3840x2160 images, against stock Triton and eager PyTorch:

| Filter | vs Triton | vs PyTorch |
|---|---|---|
| 15x15 dilation, u8 | 4.45x | 19x |
| 15x15 Gaussian, f32 | 1.52x | 5.1x |
| 5x5 median, u8 | 1.28x | 80x |

PyTorch has no median filter and no uint8 max-pooling, so those baselines are `unfold` + `median` and `max_pool2d`
on float32: the usual way to write them, and slow for exactly that reason. A 2-D convolution written with
`load_smem` runs 1.35x to 1.84x faster than without hints, for filters from 5x5 to 9x9;
[`python/triton_halo/README.md`](python/triton_halo/README.md) has the details.

## Correctness

Each hint is tested twice: once as IR, once as numbers. The IR tests live in `test/Halo`. On the GPU, a randomized
test reads 2-D views at random unaligned offsets, across five dtypes, several values of `num_warps`, and both loaded
and computed tensors. It compiles with `strict=True`, so a read that did not become a view fails loudly instead of
passing quietly.

`tl.fixed_order()` is held to bitwise identity across 15 configurations (`num_warps` from 1 to 16, with 1, 2 or 4
rows per program), on data spanning eight orders of magnitude. On the same data, stock `tl.sum` produced 5 different
results.

Every library kernel is checked against a PyTorch reference, in both its hinted and its unhinted form. Upstream's
own lit suite passes in full, and no upstream test file is modified: every Tessera test is new.

```
lit build/cmake.linux-x86_64-cpython-3.12/test          # 320 lit tests including test/Halo (2 unsupported on sm_120)
cd python/triton_halo && pytest tests                   # 243 tests
```

## Build

Tessera needs an NVIDIA GPU and CUDA. It is developed and tested on sm_120 (Blackwell); `cp.async` fills need sm_80
or newer, TMA fills sm_90 or newer. Build the fork first, then install the kernel library without dependencies, or pip
will replace the fork with the Triton that torch pins.

```
MAX_JOBS=6 pip install -e . --no-build-isolation
pip install -e python/triton_halo --no-deps
TORCHINDUCTOR_COMPILE_THREADS=1 python python/triton_halo/bench/sequence.py
```

`TORCHINDUCTOR_COMPILE_THREADS=1` keeps Inductor's compilation in-process; its worker processes cannot otherwise
find the GPU backend of an editable Triton build.

## Acknowledgements

The shared-memory hints extend the interface introduced in *Accelerating Triton convolutions by exposing Shared
Memory to the Programmer* (Goel, Dev, Ramachandran, HiPCW 2025).
