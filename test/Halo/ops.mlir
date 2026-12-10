// RUN: triton-opt %s | triton-opt | FileCheck %s

#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
#blocked = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [2, 16], warpsPerCTA = [4, 1], order = [1, 0]}>

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:80", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: @roundtrip
  tt.func @roundtrip(%x: !tt.ptr<f32>, %y0: i32, %x0: i32, %h: i32, %w: i32, %s: i32) {
    %c1 = arith.constant 1 : i32
    %tile = ttg.local_alloc : () -> !ttg.memdesc<1312x1xf32, #shared, #smem, mutable>
    // CHECK: halo.load %{{.*}}, %{{.*}}[%{{.*}}, %{{.*}}] bounds[%{{.*}}, %{{.*}}] strides[%{{.*}}, %{{.*}}] {padding = 2 : i32, pitches = array<i64: 72, 1>, shape = array<i64: 18, 66>}
    halo.load %x, %tile[%y0, %x0] bounds [%h, %w] strides [%s, %c1] {padding = 2 : i32, pitches = array<i64: 72, 1>, shape = array<i64: 18, 66>, vec = 1 : i32} : !tt.ptr<f32> -> !ttg.memdesc<1312x1xf32, #shared, #smem, mutable>
    // CHECK: halo.load {{.*}} {async, padding = 2 : i32, pitches = array<i64: 72, 1>, shape = array<i64: 18, 66>}
    halo.load %x, %tile[%y0, %x0] bounds [%h, %w] strides [%s, %c1] {async, padding = 2 : i32, pitches = array<i64: 72, 1>, shape = array<i64: 18, 66>} : !tt.ptr<f32> -> !ttg.memdesc<1312x1xf32, #shared, #smem, mutable>
    ttg.async_wait {num = 0 : i32}
    %c0 = arith.constant 0 : i32
    %c3 = arith.constant 3 : i32
    // CHECK: halo.window %{{.*}}[%{{.*}}, %{{.*}}] {{.*}}window = array<i64: 16, 64>{{.*}} -> tensor<16x64xf32, #blocked>
    %v = halo.window %tile[%c0, %c3] {pitches = array<i64: 72, 1>, shape = array<i64: 18, 66>, strides = array<i64: 1, 1>, window = array<i64: 16, 64>} : !ttg.memdesc<1312x1xf32, #shared, #smem, mutable> -> tensor<16x64xf32, #blocked>
    // CHECK: halo.store %{{.*}}, %{{.*}}[%{{.*}}, %{{.*}}] {{.*}}masked
    halo.store %v, %tile[%c0, %c0] {masked, pitches = array<i64: 72, 1>, shape = array<i64: 18, 66>} : tensor<16x64xf32, #blocked> -> !ttg.memdesc<1312x1xf32, #shared, #smem, mutable>
    tt.return
  }
}
