#include "triton/Analysis/AxisInfo.h"
#include "triton/Dialect/Halo/IR/Dialect.h"
#include "triton/Dialect/Halo/Transforms/Passes.h"

#include "mlir/IR/Builders.h"

namespace mlir::triton::halo {

#define GEN_PASS_DEF_HALOASSIGNVECTORWIDTH
#include "triton/Dialect/Halo/Transforms/Passes.h.inc"

namespace {

// Largest power of two known to divide `value` (in elements), or 1.
int64_t divisibility(ModuleAxisInfoAnalysis &axis, Value value) {
  AxisInfo *info = axis.getAxisInfo(value);
  if (!info)
    return 1;
  if (auto cst = info->getConstantValue()) {
    int64_t v = cst->getSExtValue();
    return v == 0 ? (int64_t(1) << 30) : (v & -v);
  }
  return std::max<int64_t>(1, info->getDivisibility(0));
}

bool isConstantOne(ModuleAxisInfoAnalysis &axis, Value value) {
  AxisInfo *info = axis.getAxisInfo(value);
  return info && info->getConstantValue() &&
         info->getConstantValue()->getSExtValue() == 1;
}

class AssignVectorWidth
    : public impl::HaloAssignVectorWidthBase<AssignVectorWidth> {
public:
  void runOnOperation() override {
    ModuleOp mod = getOperation();
    ModuleAxisInfoAnalysis axis(mod);

    mod.walk([&](LoadOp load) {
      unsigned rank = load.getTileRank();
      int64_t elemBytes = std::max<int64_t>(
          1, load.getDst().getType().getElementTypeBitWidth() / 8);

      int64_t vec = 1;
      bool boundsAligned = false;
      // Vectors run along the innermost dimension, which must be contiguous
      // in global memory too.
      if (isConstantOne(axis, load.getStrides()[rank - 1])) {
        // cp.async moves 4, 8 or 16 bytes.
        int64_t limit = 16 / elemBytes;
        // Shared-memory side: the vector must not straddle a row.
        int64_t inner = load.getShape()[rank - 1];
        limit = std::min(limit, inner & -inner);
        for (int64_t pitch : load.getPitches().drop_back())
          limit = std::min(limit, pitch & -pitch);
        // Global side: the first element of every vector must be aligned.
        int64_t baseElems = divisibility(axis, load.getBase()) / elemBytes;
        limit = std::min(limit, std::max<int64_t>(1, baseElems));
        limit = std::min(limit, divisibility(axis, load.getOrigin()[rank - 1]));
        for (unsigned d = 0; d + 1 < rank; ++d)
          limit = std::min(limit, divisibility(axis, load.getStrides()[d]));
        if (load.getDstOffset())
          limit = std::min(limit, divisibility(axis, load.getDstOffset()));
        vec = std::max<int64_t>(1, limit);
        boundsAligned =
            divisibility(axis, load.getBounds()[rank - 1]) % vec == 0;
      }

      OpBuilder b(load);
      load.setVecAttr(b.getI32IntegerAttr(vec));
      if (boundsAligned)
        load.setBoundsAlignedAttr(b.getUnitAttr());
      else
        load.removeBoundsAlignedAttr();
    });
  }
};

} // namespace

} // namespace mlir::triton::halo
