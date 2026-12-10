#include "triton/Dialect/Halo/IR/Dialect.h"
#include "triton/Dialect/Halo/Transforms/Passes.h"

#include "mlir/IR/PatternMatch.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

namespace ttg = mlir::triton::gpu;

namespace mlir::triton::halo {

#define GEN_PASS_DEF_HALOFOLDWINDOWLAYOUTS
#include "triton/Dialect/Halo/Transforms/Passes.h.inc"

namespace {

// convert_layout(window) -> window producing the converted layout.
struct FoldConvertIntoWindow : public OpRewritePattern<ttg::ConvertLayoutOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(ttg::ConvertLayoutOp cvt,
                                PatternRewriter &rewriter) const override {
    auto window = cvt.getSrc().getDefiningOp<WindowOp>();
    if (!window)
      return failure();
    rewriter.setInsertionPoint(window);
    auto folded = WindowOp::create(
        rewriter, window.getLoc(), cvt.getType(), window.getSrc(),
        window.getOffsets(), window.getSrcOffset(), window.getShapeAttr(),
        window.getPitchesAttr(), window.getWindowAttr(),
        window.getStridesAttr(), window.getOtherAttr());
    rewriter.replaceOp(cvt, folded.getResult());
    if (window->use_empty())
      rewriter.eraseOp(window);
    return success();
  }
};

class FoldWindowLayouts
    : public impl::HaloFoldWindowLayoutsBase<FoldWindowLayouts> {
public:
  void runOnOperation() override {
    RewritePatternSet patterns(&getContext());
    patterns.add<FoldConvertIntoWindow>(&getContext());
    if (failed(applyPatternsGreedily(getOperation(), std::move(patterns))))
      signalPassFailure();
  }
};

} // namespace

} // namespace mlir::triton::halo
