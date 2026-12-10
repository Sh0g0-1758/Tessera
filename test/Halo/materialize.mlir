// RUN: triton-opt %s -split-input-file --halo-materialize-smem | FileCheck %s

// The lowering of Goel et al. (HiPCW 2025): a tensor loaded under tl.use_smem() is written to shared memory once with
// ttg.local_alloc, and each later use reads it back with ttg.local_load.
#blocked = #ttg.blocked<{sizePerThread = [4], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:80", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK: #[[$SHARED:.*]] = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
  // CHECK-LABEL: @hinted_tensor
  tt.func @hinted_tensor(%p: tensor<512x!tt.ptr<f32>, #blocked>, %q: tensor<512x!tt.ptr<f32>, #blocked>) {
    // CHECK: %[[V:.*]] = tt.load %{{.*}} : tensor<512x!tt.ptr<f32>, #blocked>
    // CHECK-NEXT: %[[A:.*]] = ttg.local_alloc %[[V]] : (tensor<512xf32, #blocked>) -> !ttg.memdesc<512xf32, #[[$SHARED]], #smem>
    // CHECK-NEXT: %[[L1:.*]] = ttg.local_load %[[A]] : !ttg.memdesc<512xf32, #[[$SHARED]], #smem> -> tensor<512xf32, #blocked>
    // CHECK-NEXT: tt.store %{{.*}}, %[[L1]]
    // CHECK-NEXT: %[[L2:.*]] = ttg.local_load %[[A]]
    // CHECK-NEXT: tt.store %{{.*}}, %[[L2]]
    // CHECK-NOT: halo.
    %v = tt.load %p {halo.smem} : tensor<512x!tt.ptr<f32>, #blocked>
    tt.store %q, %v : tensor<512x!tt.ptr<f32>, #blocked>
    tt.store %q, %v : tensor<512x!tt.ptr<f32>, #blocked>
    tt.return
  }
}

// -----

// tl.load_smem with constant offsets becomes memdesc_subslice + local_load. Offsets need not be multiples of the read's
// shape, since the buffer is unswizzled.
#blocked = #ttg.blocked<{sizePerThread = [4], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:80", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: @load_smem_1d
  tt.func @load_smem_1d(%p: tensor<512x!tt.ptr<f32>, #blocked>) -> tensor<32xf32, #blocked1> {
    %c2 = arith.constant 2 : i32
    // CHECK: %[[A:.*]] = ttg.local_alloc
    // CHECK: %[[S:.*]] = ttg.memdesc_subslice %[[A]][2] : !ttg.memdesc<512xf32, #{{.*}}, #smem> -> !ttg.memdesc<32xf32, #{{.*}}, #smem, 512>
    // CHECK-NEXT: ttg.local_load %[[S]] : !ttg.memdesc<32xf32, #{{.*}}, #smem, 512> -> tensor<32xf32, #blocked1>
    %v = tt.load %p {halo.smem} : tensor<512x!tt.ptr<f32>, #blocked>
    %r = halo.load_smem %v[%c2] : tensor<512xf32, #blocked> -> tensor<32xf32, #blocked1>
    tt.return %r : tensor<32xf32, #blocked1>
  }
}

// -----

// The paper's subviews split one dimension; these split two, so 2-D stencils use the same hints. Rows of 2-D tiles are
// padded by 16 bytes, which keeps addresses affine and spreads a column of rows over the banks.
#blocked = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:80", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK: #[[$SHARED2:.*]] = #ttg.padded_shared<[64:+4] {order = [1, 0], shape = [32, 64]}>
  // CHECK-LABEL: @load_smem_2d
  tt.func @load_smem_2d(%p: tensor<32x64x!tt.ptr<f32>, #blocked>) -> tensor<16x32xf32, #blocked> {
    %c1 = arith.constant 1 : i32
    %c3 = arith.constant 3 : i32
    // CHECK: %[[S:.*]] = ttg.memdesc_subslice %{{.*}}[1, 3] : !ttg.memdesc<32x64xf32, #[[$SHARED2]], #smem> -> !ttg.memdesc<16x32xf32, #[[$SHARED2]], #smem, 32x64>
    // CHECK-NEXT: ttg.local_load %[[S]]
    %v = tt.load %p {halo.smem} : tensor<32x64x!tt.ptr<f32>, #blocked>
    %r = halo.load_smem %v[%c1, %c3] : tensor<32x64xf32, #blocked> -> tensor<16x32xf32, #blocked>
    tt.return %r : tensor<16x32xf32, #blocked>
  }
}

// -----

// A dynamic offset cannot be a subview: the read falls back to a bounds-checked window of a halo tile.
#blocked = #ttg.blocked<{sizePerThread = [4], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:80", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: @load_smem_dynamic
  tt.func @load_smem_dynamic(%p: tensor<512x!tt.ptr<f32>, #blocked>, %off: i32) -> tensor<32xf32, #blocked1> {
    // CHECK: halo.store
    // CHECK: halo.window {{.*}} {other = 0.000000e+00 : f32
    // CHECK-NOT: ttg.memdesc_subslice
    %v = tt.load %p : tensor<512x!tt.ptr<f32>, #blocked>
    %r = halo.load_smem %v[%off] : tensor<512xf32, #blocked> -> tensor<32xf32, #blocked1>
    tt.return %r : tensor<32xf32, #blocked1>
  }
}
