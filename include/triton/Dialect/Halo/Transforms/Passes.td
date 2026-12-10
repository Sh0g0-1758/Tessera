#ifndef HALO_PASSES
#define HALO_PASSES

include "mlir/Pass/PassBase.td"

def HaloMaterializeSmem : Pass<"halo-materialize-smem", "mlir::ModuleOp"> {
  let summary = "place values marked by tl.use_smem() and read by "
                "tl.load_smem() in shared-memory tiles";

  let description = [{
    Implements the source-level shared-memory hints.

    A load issued inside a `tl.use_smem()` region carries the `halo.smem`
    attribute. Its value is written once into a shared-memory tile, and every
    use reads it back from the tile.

    As in Goel et al. (HiPCW 2025), the value is written to shared memory with
    `ttg.local_alloc`, every use reads it back with `ttg.local_load`, and every
    `halo.load_smem` becomes `ttg.memdesc_subslice` + `ttg.local_load`.
    Subviews may split any number of dimensions at unaligned offsets. Reads
    that cannot be subviews fall back to a `halo.window` of a tile copy.

    The pass runs right after conversion to TritonGPU, so the reads take the
    layouts the conversion assigned.
  }];

  let dependentDialects = [
    "mlir::triton::gpu::TritonGPUDialect",
    "mlir::triton::halo::HaloDialect",
  ];
}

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

def HaloFixedOrderReduce : Pass<"halo-fixed-order-reduce", "mlir::ModuleOp"> {
  let summary = "give reductions in a tl.fixed_order() region a canonical "
                "combination order";

  let description = [{
    Rewrites each `tt.reduce` carrying `halo.fixed_order` over an axis of size
    N into log2(N) steps that reshape the axis to [N/2, 2] and reduce the size-2
    axis. Element 2i is combined with element 2i + 1 only, so the order is a
    function of the logical indices and not of the layout: results are bitwise
    identical for every num_warps, block size and layout. The combine region
    must be commutative.
  }];

  let dependentDialects = ["mlir::triton::TritonDialect"];
}

#endif // HALO_PASSES
