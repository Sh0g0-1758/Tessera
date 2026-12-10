// RUN: triton-opt %s --halo-materialize-smem -verify-diagnostics -split-input-file

// load_smem(strict=True) with a dynamic offset cannot be a subview: an error instead of a silent copy.
#blocked = #ttg.blocked<{sizePerThread = [4], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:80", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @strict_dynamic(%p: tensor<512x!tt.ptr<f32>, #blocked>, %off: i32) -> tensor<32xf32, #blocked1> {
    %v = tt.load %p : tensor<512x!tt.ptr<f32>, #blocked>
    // expected-error @+1 {{load_smem(strict=True) cannot be a subview: offset 0 is not a compile-time constant}}
    %r = halo.load_smem %v[%off] {strict} : tensor<512xf32, #blocked> -> tensor<32xf32, #blocked1>
    tt.return %r : tensor<32xf32, #blocked1>
  }
}

// -----

// Running past the end of the tensor is the other reason. Remarks report every decision.
#blocked = #ttg.blocked<{sizePerThread = [4], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:80", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @past_the_end(%p: tensor<512x!tt.ptr<f32>, #blocked>) -> (tensor<32xf32, #blocked1>, tensor<32xf32, #blocked1>) {
    %c3 = arith.constant 3 : i32
    %c500 = arith.constant 500 : i32
    %v = tt.load %p : tensor<512x!tt.ptr<f32>, #blocked>
    // expected-remark @+1 {{load_smem: subview of the shared tile at [3]}}
    %a = halo.load_smem %v[%c3] : tensor<512xf32, #blocked> -> tensor<32xf32, #blocked1>
    // expected-error @+1 {{load_smem(strict=True) cannot be a subview: offset 0 = 500 reads [500, 532) of a dimension of size 512}}
    %b = halo.load_smem %v[%c500] {strict} : tensor<512xf32, #blocked> -> tensor<32xf32, #blocked1>
    tt.return %a, %b : tensor<32xf32, #blocked1>, tensor<32xf32, #blocked1>
  }
}
