#ifndef HALO_PASSES
#define HALO_PASSES

include "mlir/Pass/PassBase.td"

def HaloAssignVectorWidth : Pass<"halo-assign-vector-width", "mlir::ModuleOp"> {
  let summary = "pick the copy width of each halo.load from alignment facts";

  let description = [{
    Uses axis analysis on the base pointer, origin, bounds and strides of each
    `halo.load` to choose the widest copy (4, 8 or 16 bytes) that keeps every
    vector contiguous and aligned in both global and shared memory.
  }];

  let dependentDialects = ["mlir::triton::halo::HaloDialect"];
}

def HaloFoldWindowLayouts : Pass<"halo-fold-window-layouts", "mlir::ModuleOp"> {
  let summary = "let halo.window produce the layout its users want";

  let description = [{
    `halo.window` computes the address of every element it reads, so it can
    produce any distributed layout directly. This pass folds layout
    conversions of a window result into the window, which removes the round
    trip through shared memory that a dot operand would otherwise need.
  }];

  let dependentDialects = [
    "mlir::triton::gpu::TritonGPUDialect",
    "mlir::triton::halo::HaloDialect",
  ];
}

#endif // HALO_PASSES
