// RUN: triton-opt %s --allocate-shared-memory-nv --convert-triton-gpu-to-llvm=compute-capability=80 -reconcile-unrealized-casts | FileCheck %s

// A subview of an unswizzled buffer may start at any offset. Its origin is added to the base pointer, and loads are no
// wider than the origin's alignment: two f32 here, where the layout alone would allow four.

#blocked = #ttg.blocked<{sizePerThread = [4], threadsPerWarp = [32], warpsPerCTA = [1], order = [0]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "cuda:80", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: @unaligned_subview
  tt.func @unaligned_subview(%out: tensor<128x!tt.ptr<f32>, #blocked>) {
    // CHECK: %[[BASE:.*]] = llvm.getelementptr %{{.*}}[%{{.*}}] : (!llvm.ptr<3>, i32) -> !llvm.ptr<3>, f32
    // CHECK-COUNT-2: llvm.load %{{.*}} <alignment = 8> : !llvm.ptr<3> -> vector<2xi32>
    // CHECK-NOT: llvm.load {{.*}} -> vector<4xi32>
    %src = ttg.local_alloc : () -> !ttg.memdesc<512xf32, #shared, #smem, mutable>
    %view = ttg.memdesc_subslice %src[2] : !ttg.memdesc<512xf32, #shared, #smem, mutable> -> !ttg.memdesc<128xf32, #shared, #smem, mutable, 512>
    %v = ttg.local_load %view : !ttg.memdesc<128xf32, #shared, #smem, mutable, 512> -> tensor<128xf32, #blocked>
    tt.store %out, %v : tensor<128x!tt.ptr<f32>, #blocked>
    tt.return
  }
}
