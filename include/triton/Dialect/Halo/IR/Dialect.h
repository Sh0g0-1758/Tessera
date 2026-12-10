#ifndef TRITON_DIALECT_HALO_IR_DIALECT_H_
#define TRITON_DIALECT_HALO_IR_DIALECT_H_

#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"

#include "triton/Dialect/Halo/IR/Dialect.h.inc"
#include "triton/Dialect/Halo/IR/OpsEnums.h.inc"

#define GET_OP_CLASSES
#include "triton/Dialect/Halo/IR/Ops.h.inc"

namespace mlir::triton::halo {

/// Discardable attribute that `tl.use_smem()` puts on loads issued inside a
/// shared-memory region. `halo-materialize-smem` keeps such values in a tile.
constexpr llvm::StringLiteral kSmemAttrName = "halo.smem";

/// Discardable attribute that `tl.fixed_order()` puts on reductions issued in
/// its region. `halo-fixed-order-reduce` gives them a canonical order.
constexpr llvm::StringLiteral kFixedOrderAttrName = "halo.fixed_order";

/// Bytes every tile buffer reserves past its footprint, so that aligned vector
/// reads of a shifted window may run past the end of the last row.
constexpr int64_t kTileSlackBytes = 64;

/// Number of elements a tile of `shape` with row `pitches` spans in memory.
int64_t getTileFootprint(ArrayRef<int64_t> shape, ArrayRef<int64_t> pitches);

/// The flat shared-memory descriptor type that backs a tile of `numElements`.
gpu::MemDescType getTileMemDescType(MLIRContext *ctx, Type elementType,
                                    int64_t numElements, unsigned numCTAs);

} // namespace mlir::triton::halo

#endif // TRITON_DIALECT_HALO_IR_DIALECT_H_
