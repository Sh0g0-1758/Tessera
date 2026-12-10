// RUN: triton-opt %s -split-input-file --allocate-shared-memory-nv --convert-triton-gpu-to-llvm=compute-capability=80 -reconcile-unrealized-casts | FileCheck %s

// A window that feeds the A operand of mma.sync is read with one ldmatrix.x4 per 16x16 block. Each lane computes the
// tile address of its own row, so the rows of a window over [TH, TW, C] pixels need not be contiguous.

#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
#mma = #ttg.nvidia_mma<{versionMajor = 2, warpsPerCTA = [4, 1], instrShape = [16, 8]}>
#dot_a = #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>
#dot_b = #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:80", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: @window_to_dot_operand
  tt.func @window_to_dot_operand(%out: !tt.ptr<f32>) {
    %tile = ttg.local_alloc : () -> !ttg.memdesc<4328x1xf16, #shared, #smem, mutable>
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    // 64x32 per CTA, 16x32 per warp: two 16x16 blocks, so two ldmatrix.x4 and no scalar shared loads.
    // CHECK-COUNT-2: nvvm.ldmatrix %{{.*}}, num = 4, layout = <row>, shape = <m = 8, n = 8>, element_type = <b16>
    // CHECK-NOT: nvvm.ldmatrix
    // CHECK-NOT: llvm.load {{.*}} : !llvm.ptr<3>
    // CHECK: nvvm.mma.sync
    %a = halo.window %tile[%c1, %c1, %c0] {pitches = array<i64: 720, 40, 1>, shape = array<i64: 6, 18, 32>, strides = array<i64: 1, 1, 1>, window = array<i64: 4, 16, 32>} : !ttg.memdesc<4328x1xf16, #shared, #smem, mutable> -> tensor<64x32xf16, #dot_a>
    %b = arith.constant dense<0.000000e+00> : tensor<32x16xf16, #dot_b>
    %zero = arith.constant dense<0.000000e+00> : tensor<64x16xf32, #mma>
    %d = tt.dot %a, %b, %zero : tensor<64x32xf16, #dot_a> * tensor<32x16xf16, #dot_b> -> tensor<64x16xf32, #mma>
    %ptrs = tt.splat %out : !tt.ptr<f32> -> tensor<64x16x!tt.ptr<f32>, #mma>
    tt.store %ptrs, %d : tensor<64x16x!tt.ptr<f32>, #mma>
    tt.return
  }
}

// -----

#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
#mma = #ttg.nvidia_mma<{versionMajor = 2, warpsPerCTA = [4, 1], instrShape = [16, 8]}>
#dot_a = #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>
#dot_b = #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:80", "ttg.threads-per-warp" = 32 : i32} {
  // A channel offset that is not a multiple of 8 breaks ldmatrix's 16-byte row alignment: plain loads instead.
  // CHECK-LABEL: @unaligned_channels
  // CHECK-NOT: nvvm.ldmatrix
  // CHECK: llvm.load {{.*}} : !llvm.ptr<3>
  // CHECK-NOT: nvvm.ldmatrix
  // CHECK: nvvm.mma.sync
  tt.func @unaligned_channels(%out: !tt.ptr<f32>) {
    %tile = ttg.local_alloc : () -> !ttg.memdesc<4328x1xf16, #shared, #smem, mutable>
    %c0 = arith.constant 0 : i32
    %c4 = arith.constant 4 : i32
    %a = halo.window %tile[%c0, %c0, %c4] {pitches = array<i64: 720, 40, 1>, shape = array<i64: 6, 18, 40>, strides = array<i64: 1, 1, 1>, window = array<i64: 4, 16, 32>} : !ttg.memdesc<4328x1xf16, #shared, #smem, mutable> -> tensor<64x32xf16, #dot_a>
    %b = arith.constant dense<0.000000e+00> : tensor<32x16xf16, #dot_b>
    %zero = arith.constant dense<0.000000e+00> : tensor<64x16xf32, #mma>
    %d = tt.dot %a, %b, %zero : tensor<64x32xf16, #dot_a> * tensor<32x16xf16, #dot_b> -> tensor<64x16xf32, #mma>
    %ptrs = tt.splat %out : !tt.ptr<f32> -> tensor<64x16x!tt.ptr<f32>, #mma>
    tt.store %ptrs, %d : tensor<64x16x!tt.ptr<f32>, #mma>
    tt.return
  }
}
