// RUN: triton-opt %s -split-input-file -verify-diagnostics

#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:80", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @too_small(%x: !tt.ptr<f32>, %i: i32) {
    %tile = ttg.local_alloc : () -> !ttg.memdesc<64x1xf32, #shared, #smem, mutable>
    // expected-error @+1 {{tile needs 1188 elements but its buffer has 64}}
    halo.load %x, %tile[%i, %i] bounds [%i, %i] strides [%i, %i] {pitches = array<i64: 66, 1>, shape = array<i64: 18, 66>} : !tt.ptr<f32> -> !ttg.memdesc<64x1xf32, #shared, #smem, mutable>
    tt.return
  }
}

// -----

#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:80", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @overlap(%x: !tt.ptr<f32>, %i: i32) {
    %tile = ttg.local_alloc : () -> !ttg.memdesc<4096x1xf32, #shared, #smem, mutable>
    // expected-error @+1 {{overlaps dimension 1}}
    halo.load %x, %tile[%i, %i] bounds [%i, %i] strides [%i, %i] {pitches = array<i64: 32, 1>, shape = array<i64: 18, 66>} : !tt.ptr<f32> -> !ttg.memdesc<4096x1xf32, #shared, #smem, mutable>
    tt.return
  }
}

// -----

#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:80", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @bad_vec(%x: !tt.ptr<f32>, %i: i32) {
    %tile = ttg.local_alloc : () -> !ttg.memdesc<4096x1xf32, #shared, #smem, mutable>
    // expected-error @+1 {{vec}}
    halo.load %x, %tile[%i, %i] bounds [%i, %i] strides [%i, %i] {pitches = array<i64: 66, 1>, shape = array<i64: 18, 66>, vec = 4 : i32} : !tt.ptr<f32> -> !ttg.memdesc<4096x1xf32, #shared, #smem, mutable>
    tt.return
  }
}

