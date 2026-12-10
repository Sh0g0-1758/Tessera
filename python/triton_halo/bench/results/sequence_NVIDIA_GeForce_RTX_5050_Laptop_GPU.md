# NVIDIA GeForce RTX 5050 Laptop GPU, times in microseconds (median of 5 interleaved rounds)

## Depthwise causal conv1d (fp16, [B, C, T])

| case | halo | triton | eager | compile | vs triton | vs compile |
|---|---|---|---|---|---|---|
| Mamba-130m short conv, B8 C1536 T2048 K4 +SiLU | 868 | 948 | 3573 | 3157 | 1.09x | 3.64x |
| Mamba short conv, B1 C1536 T2048 K4 +SiLU (L2 resident) | 33 | 47 | 153 | 117 | 1.45x | 3.59x |
| long series, B4 C256 T16384 K16 | 671 | 1251 | 2795 | 2788 | 1.86x | 4.15x |
| long series, B4 C256 T16384 K64 | 1193 | 4067 | 19914 | 20250 | 3.41x | 16.97x |
| TCN layer, B4 C256 T16384 K3 d=64 | 529 | 474 | 1760 | 1852 | 0.90x | 3.50x |
| TCN layer, B4 C256 T16384 K8 d=32 | 634 | 660 | 2133 | 2063 | 1.04x | 3.25x |

## Rolling max over time (fp32, 1024 series x 8192 steps)

| case | halo | triton | eager | compile | vs triton | vs compile |
|---|---|---|---|---|---|---|
| window 8 | 465 | 517 | 1593 | 957 | 1.11x | 2.06x |
| window 16 | 507 | 722 | 1675 | 1148 | 1.42x | 2.27x |
| window 32 | 575 | 1143 | 2066 | 1611 | 1.99x | 2.80x |
| window 64 | 724 | 1996 | 2751 | 10257 | 2.76x | 14.18x |
| window 128 | 960 | 3525 | 4190 | 3788 | 3.67x | 3.94x |

## Fused gated TCN block (fp16, B8 T8192): y = x + Wo (tanh(Wf * x) . sigmoid(Wg * x))

| case | halo | triton | eager | compile | vs triton | vs compile |
|---|---|---|---|---|---|---|
| C32 K2 d=1 | 59 | 61 | 446 | 306 | 1.03x | 5.17x |
| C32 K3 d=16 | 72 | 73 | 426 | 391 | 1.01x | 5.43x |
| C64 K2 d=8 | 229 | 210 | 1215 | 987 | 0.92x | 4.32x |
| C64 K3 d=32 | 281 | 278 | 1163 | 991 | 0.99x | 3.53x |
| C128 K2 d=16 | 1681 | 1019 | 3010 | 2323 | 0.61x | 1.38x |

## tl.fixed_order(): LayerNorm, 16384 rows x 1024 (fp16)

| | distinct outputs for num_warps 1, 2, 4, 8 | num_warps=2 | num_warps=4 | num_warps=8 |
|---|---|---|---|---|
| tl.sum | 4 | 373 us | 318 us | 558 us |
| tl.sum in tl.fixed_order() | 1 | 395 us | 302 us | 526 us |
