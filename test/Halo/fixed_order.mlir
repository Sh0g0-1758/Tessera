// RUN: triton-opt %s -split-input-file --halo-fixed-order-reduce | FileCheck %s

// tl.fixed_order(): a reduction over 8 elements becomes three pairwise steps, each reducing a size-2 axis, so element 2i
// is combined with element 2i + 1 whatever the layout.
// CHECK-LABEL: @row_sum
tt.func @row_sum(%x: tensor<4x8xf32>) -> tensor<4xf32> {
  // CHECK: %[[R0:.*]] = tt.reshape %{{.*}} : tensor<4x8xf32> -> tensor<4x4x2xf32>
  // CHECK: %[[S0:.*]] = "tt.reduce"(%[[R0]]) <{axis = 2 : i32}>
  // CHECK: tt.reduce.return
  // CHECK: (tensor<4x4x2xf32>) -> tensor<4x4xf32>
  // CHECK: %[[R1:.*]] = tt.reshape %[[S0]] : tensor<4x4xf32> -> tensor<4x2x2xf32>
  // CHECK: %[[S1:.*]] = "tt.reduce"(%[[R1]]) <{axis = 2 : i32}>
  // CHECK: (tensor<4x2x2xf32>) -> tensor<4x2xf32>
  // CHECK: %[[S2:.*]] = "tt.reduce"(%[[S1]]) <{axis = 1 : i32}>
  // CHECK: (tensor<4x2xf32>) -> tensor<4xf32>
  // CHECK-NOT: halo.fixed_order
  // CHECK: tt.return %[[S2]]
  %r = "tt.reduce"(%x) <{axis = 1 : i32}> ({
  ^bb0(%a: f32, %b: f32):
    %s = arith.addf %a, %b : f32
    tt.reduce.return %s : f32
  }) {halo.fixed_order} : (tensor<4x8xf32>) -> tensor<4xf32>
  tt.return %r : tensor<4xf32>
}

// -----

// Reductions with several operands (argmax) split every operand alike. Unmarked reductions are left alone.
// CHECK-LABEL: @argmax
tt.func @argmax(%v: tensor<4xf32>, %i: tensor<4xi32>, %w: tensor<4xf32>) -> (f32, i32, f32) {
  // CHECK: tt.reshape %{{.*}} : tensor<4xf32> -> tensor<2x2xf32>
  // CHECK: tt.reshape %{{.*}} : tensor<4xi32> -> tensor<2x2xi32>
  // CHECK: "tt.reduce"(%{{.*}}, %{{.*}}) <{axis = 1 : i32}>
  // CHECK: "tt.reduce"(%{{.*}}, %{{.*}}) <{axis = 0 : i32}>
  // CHECK: "tt.reduce"(%{{.*}}) <{axis = 0 : i32}>
  // CHECK: (tensor<4xf32>) -> f32
  %r:2 = "tt.reduce"(%v, %i) <{axis = 0 : i32}> ({
  ^bb0(%a: f32, %ai: i32, %b: f32, %bi: i32):
    %gt = arith.cmpf ogt, %a, %b : f32
    %m = arith.select %gt, %a, %b : f32
    %mi = arith.select %gt, %ai, %bi : i32
    tt.reduce.return %m, %mi : f32, i32
  }) {halo.fixed_order} : (tensor<4xf32>, tensor<4xi32>) -> (f32, i32)
  %u = "tt.reduce"(%w) <{axis = 0 : i32}> ({
  ^bb0(%a: f32, %b: f32):
    %s = arith.addf %a, %b : f32
    tt.reduce.return %s : f32
  }) : (tensor<4xf32>) -> f32
  tt.return %r#0, %r#1, %u : f32, i32, f32
}
