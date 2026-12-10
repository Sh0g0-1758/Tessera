// Implements tl.fixed_order(): reductions in the region combine their elements
// in one canonical order, whatever layout, number of warps or block size the
// kernel is compiled with.
//
// tt.reduce leaves the order to the backend, which follows the layout: each
// thread folds its own elements first, then lanes, then warps. A float sum is
// not associative, so changing num_warps or an autotuning config changes the
// last bits of the result. This pass rewrites a marked reduction over an axis
// of size N into log2(N) pairwise steps:
//
//   x[N] -> reshape [N/2, 2] -> reduce the size-2 axis -> x'[N/2] -> ... ->
//   x''[2] -> reduce
//
// Each step combines element 2i with element 2i + 1 and nothing else, so the
// combination tree (pairwise summation) is fixed by the logical indices alone.
// Adjacent elements usually live in the same thread, so the first steps move
// no data. The combine region must be commutative (sum, max, min, and
// argmin/argmax with their tie-breaking are), since which operand of a pair is
// passed first may still follow the layout.

#include "triton/Dialect/Halo/IR/Dialect.h"
#include "triton/Dialect/Halo/Transforms/Passes.h"

#include "mlir/IR/Builders.h"
#include "mlir/IR/IRMapping.h"
#include "triton/Dialect/Triton/IR/Dialect.h"

namespace mlir::triton::halo {

#define GEN_PASS_DEF_HALOFIXEDORDERREDUCE
#include "triton/Dialect/Halo/Transforms/Passes.h.inc"

namespace {

// A tt.reduce of `operands` over `axis` with the combine region of `like`.
triton::ReduceOp reduceLike(OpBuilder &b, Location loc, triton::ReduceOp like,
                            ValueRange operands, int axis) {
  auto reduce = triton::ReduceOp::create(b, loc, operands, axis);
  IRMapping map;
  like.getCombineOp().cloneInto(&reduce.getCombineOp(), map);
  return reduce;
}

class FixedOrderReduce
    : public impl::HaloFixedOrderReduceBase<FixedOrderReduce> {
public:
  void runOnOperation() override {
    SmallVector<triton::ReduceOp> marked;
    getOperation().walk([&](triton::ReduceOp op) {
      if (op->hasAttr(kFixedOrderAttrName))
        marked.push_back(op);
    });
    for (triton::ReduceOp op : marked)
      rewrite(op);
  }

private:
  void rewrite(triton::ReduceOp op) {
    op->removeAttr(kFixedOrderAttrName);
    int axis = op.getAxis();
    auto srcTy = cast<RankedTensorType>(op.getOperands()[0].getType());
    int64_t n = srcTy.getShape()[axis];
    if (n <= 2)
      return; // A single combine, or none, has only one order.

    OpBuilder b(op);
    Location loc = op.getLoc();
    SmallVector<Value> cur(op.getOperands());
    while (n > 2) {
      SmallVector<Value> split;
      for (Value v : cur) {
        auto ty = cast<RankedTensorType>(v.getType());
        SmallVector<int64_t> shape(ty.getShape());
        shape[axis] = n / 2;
        shape.insert(shape.begin() + axis + 1, 2);
        // The plain builder keeps element order (allow_reorder = false).
        split.push_back(triton::ReshapeOp::create(b, loc, shape, v));
      }
      cur = SmallVector<Value>(
          reduceLike(b, loc, op, split, axis + 1).getResult());
      n /= 2;
    }
    auto last = reduceLike(b, loc, op, cur, axis);
    op.replaceAllUsesWith(last.getResult());
    op.erase();
  }
};

} // namespace

} // namespace mlir::triton::halo
