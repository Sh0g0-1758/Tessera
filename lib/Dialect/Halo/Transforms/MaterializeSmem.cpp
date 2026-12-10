// Lowers the shared-memory hints of Goel et al., "Accelerating Triton
// convolutions by exposing Shared Memory to the Programmer" (HiPCW 2025) the
// way the paper describes, onto stock TritonGPU operations:
//
//  * A tensor loaded between tl.use_smem() and tl.default_smem() is (i) given a
//    shared-memory layout, (ii) written to shared memory with ttg.local_alloc,
//    producing a memory descriptor, (iii) read back with ttg.local_load in
//    front of every later use, and (iv) replaced at that use by the load.
//
//  * tl.load_smem(tensor, offsets, shape) becomes ttg.memdesc_subslice, the
//    sub-region at `offsets` with `shape`, followed by ttg.local_load.
//
// The paper's prototype could split a subview along one dimension only. Here a
// subview splits any number of dimensions, so the same hints express 2-D and
// 3-D stencils. Its offsets need not be aligned to the subview's shape either:
// the shared layout is unswizzled, which makes addresses affine in the
// coordinates (see ttg::isAffineSharedLayout), so a read may start anywhere.
//
// Reads a subview cannot express, with offsets that are not compile-time
// constants or that run past the tensor (those elements read as zero), fall
// back to a halo tile.

#include "triton/Dialect/Halo/IR/Dialect.h"
#include "triton/Dialect/Halo/Transforms/Passes.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/Matchers.h"
#include "llvm/ADT/DenseMap.h"

#include <string>

namespace ttg = mlir::triton::gpu;

namespace mlir::triton::halo {

#define GEN_PASS_DEF_HALOMATERIALIZESMEM
#include "triton/Dialect/Halo/Transforms/Passes.h.inc"

namespace {

SmallVector<int64_t> rowMajorPitches(ArrayRef<int64_t> shape) {
  SmallVector<int64_t> pitches(shape.size(), 1);
  for (int d = static_cast<int>(shape.size()) - 2; d >= 0; --d)
    pitches[d] = pitches[d + 1] * shape[d + 1];
  return pitches;
}

// The offsets of `read` if they are all compile-time constants that keep the
// read inside its source tensor; otherwise sets `why`.
std::optional<SmallVector<int32_t>> subviewOffsets(LoadSmemOp read,
                                                   std::string &why) {
  auto srcShape = cast<RankedTensorType>(read.getSrc().getType()).getShape();
  auto resShape = cast<RankedTensorType>(read.getType()).getShape();
  SmallVector<int32_t> offsets;
  for (auto [i, off] : llvm::enumerate(read.getOffsets())) {
    APInt value;
    if (!matchPattern(off, m_ConstantInt(&value))) {
      why = "offset " + std::to_string(i) + " is not a compile-time constant";
      return std::nullopt;
    }
    int64_t c = value.getSExtValue();
    if (c < 0 || c + resShape[i] > srcShape[i]) {
      why = "offset " + std::to_string(i) + " = " + std::to_string(c) +
            " reads [" + std::to_string(c) + ", " +
            std::to_string(c + resShape[i]) + ") of a dimension of size " +
            std::to_string(srcShape[i]);
      return std::nullopt;
    }
    offsets.push_back(static_cast<int32_t>(c));
  }
  return offsets;
}

std::string formatOffsets(ArrayRef<int32_t> offsets) {
  std::string s = "[";
  for (auto [i, o] : llvm::enumerate(offsets))
    s += (i ? ", " : "") + std::to_string(o);
  return s + "]";
}

// A tensor copied to a halo tile, for reads that a subview cannot express.
struct Tile {
  Value buffer;
  SmallVector<int64_t> shape;
  SmallVector<int64_t> pitches;
};

class MaterializeSmem : public impl::HaloMaterializeSmemBase<MaterializeSmem> {
public:
  void runOnOperation() override {
    ModuleOp mod = getOperation();

    SmallVector<triton::LoadOp> hinted;
    SmallVector<LoadSmemOp> reads;
    mod.walk([&](Operation *op) {
      if (auto load = dyn_cast<triton::LoadOp>(op)) {
        if (load->hasAttr(kSmemAttrName) &&
            isa<RankedTensorType>(load.getType()))
          hinted.push_back(load);
      } else if (auto read = dyn_cast<LoadSmemOp>(op)) {
        reads.push_back(read);
      }
    });

    for (triton::LoadOp load : hinted) {
      redirectUses(load.getResult(), getOrCreateAlloc(load.getResult()));
      load->removeAttr(kSmemAttrName);
    }
    for (LoadSmemOp read : reads) {
      std::string why;
      if (auto offsets = subviewOffsets(read, why)) {
        read.emitRemark() << "load_smem: subview of the shared tile at "
                          << formatOffsets(*offsets);
        lowerToSubview(read, *offsets);
      } else if (read.getStrict()) {
        read.emitError() << "load_smem(strict=True) cannot be a subview: "
                         << why;
        signalPassFailure();
        return;
      } else {
        read.emitRemark() << "load_smem: falls back to a bounds-checked copy "
                             "of the tensor, because "
                          << why;
        lowerToTileWindow(read);
      }
    }
  }

private:
  llvm::DenseMap<Value, ttg::LocalAllocOp> allocs;
  llvm::DenseMap<Value, Tile> tiles;

  // Steps (i) and (ii): a shared layout and a local_alloc right after the
  // tensor is produced.
  ttg::LocalAllocOp getOrCreateAlloc(Value value) {
    if (auto it = allocs.find(value); it != allocs.end())
      return it->second;
    auto tensorTy = cast<RankedTensorType>(value.getType());
    MLIRContext *ctx = value.getContext();
    unsigned rank = tensorTy.getRank();
    SmallVector<unsigned> order;
    for (unsigned d = 0; d < rank; ++d)
      order.push_back(rank - 1 - d);
    // Unswizzled, so subviews may start at any offset (see
    // ttg::isAffineSharedLayout). A 2-D or larger tensor is padded by 16 bytes
    // after each row, so that reading a column of rows, as a tl.dot operand
    // does, spreads over the banks instead of hitting one.
    auto cga = ttg::getCGALayout(tensorTy.getEncoding());
    Attribute enc;
    unsigned elemBytes =
        std::max<unsigned>(1, tensorTy.getElementTypeBitWidth() / 8);
    if (rank >= 2 && tensorTy.getShape().back() * elemBytes >= 64)
      enc = ttg::PaddedSharedEncodingAttr::get(
          ctx,
          {{static_cast<unsigned>(tensorTy.getShape().back()),
            std::max(1u, 16 / elemBytes)}},
          order, tensorTy.getShape(), cga);
    else
      enc = ttg::SwizzledSharedEncodingAttr::get(ctx, /*vec=*/1, /*perPhase=*/1,
                                                 /*maxPhase=*/1, order, cga);
    auto memTy = ttg::MemDescType::get(
        tensorTy.getShape(), tensorTy.getElementType(), enc,
        ttg::SharedMemorySpaceAttr::get(ctx), /*mutableMemory=*/false);

    OpBuilder b(ctx);
    if (Operation *def = value.getDefiningOp())
      b.setInsertionPointAfter(def);
    else
      b.setInsertionPointToStart(cast<BlockArgument>(value).getOwner());
    auto alloc = ttg::LocalAllocOp::create(b, value.getLoc(), memTy, value);
    allocs[value] = alloc;
    return alloc;
  }

  // Steps (iii) and (iv): every other use reads the tensor back from shared
  // memory just before it needs it.
  void redirectUses(Value value, ttg::LocalAllocOp alloc) {
    SmallVector<OpOperand *> uses;
    for (OpOperand &use : value.getUses())
      if (use.getOwner() != alloc.getOperation() &&
          !isa<LoadSmemOp>(use.getOwner()))
        uses.push_back(&use);
    if (Operation *def = value.getDefiningOp(); def && !uses.empty())
      def->emitRemark() << "use_smem: kept in shared memory, read back by "
                        << uses.size() << " use(s)";
    for (OpOperand *use : uses) {
      OpBuilder b(use->getOwner());
      auto load = ttg::LocalLoadOp::create(b, use->getOwner()->getLoc(),
                                           value.getType(), alloc.getResult(),
                                           /*token=*/Value());
      use->set(load.getResult());
    }
  }

  // load_smem: memdesc_subslice, then local_load.
  void lowerToSubview(LoadSmemOp read, ArrayRef<int32_t> offsets) {
    ttg::LocalAllocOp alloc = getOrCreateAlloc(read.getSrc());
    auto srcTy = alloc.getType();
    auto resTy = cast<RankedTensorType>(read.getType());
    OpBuilder b(read);
    Location loc = read.getLoc();
    auto viewTy =
        ttg::MemDescType::get(resTy.getShape(), srcTy.getElementType(),
                              srcTy.getEncoding(), srcTy.getMemorySpace(),
                              srcTy.getMutableMemory(), srcTy.getAllocShape());
    auto view = ttg::MemDescSubsliceOp::create(
        b, loc, viewTy, alloc.getResult(), b.getDenseI32ArrayAttr(offsets));
    auto load = ttg::LocalLoadOp::create(b, loc, resTy, view.getResult(),
                                         /*token=*/Value());
    read.replaceAllUsesWith(load.getResult());
    read.erase();
  }

  Tile &getOrCreateTile(Value value) {
    if (auto it = tiles.find(value); it != tiles.end())
      return it->second;
    auto tensorTy = cast<RankedTensorType>(value.getType());
    OpBuilder b(value.getContext());
    if (Operation *def = value.getDefiningOp())
      b.setInsertionPointAfter(def);
    else
      b.setInsertionPointToStart(cast<BlockArgument>(value).getOwner());
    Location loc = value.getLoc();

    Tile tile;
    tile.shape = SmallVector<int64_t>(tensorTy.getShape());
    tile.pitches = rowMajorPitches(tile.shape);
    int64_t elemBytes =
        std::max<int64_t>(1, tensorTy.getElementTypeBitWidth() / 8);
    int64_t footprint = getTileFootprint(tile.shape, tile.pitches) +
                        kTileSlackBytes / elemBytes;
    auto memTy = getTileMemDescType(b.getContext(), tensorTy.getElementType(),
                                    footprint, ttg::lookupNumCTAs(b));
    tile.buffer = ttg::LocalAllocOp::create(b, loc, memTy).getResult();
    SmallVector<Value> zeros(tile.shape.size(),
                             arith::ConstantIntOp::create(b, loc, 0, 32));
    StoreOp::create(b, loc, value, tile.buffer, zeros, /*dstOffset=*/Value(),
                    b.getDenseI64ArrayAttr(tile.shape),
                    b.getDenseI64ArrayAttr(tile.pitches),
                    /*masked=*/UnitAttr());
    return tiles.try_emplace(value, std::move(tile)).first->second;
  }

  // Dynamic or out-of-range offsets: a bounds-checked window of a halo tile.
  void lowerToTileWindow(LoadSmemOp read) {
    Tile &tile = getOrCreateTile(read.getSrc());
    auto resTy = cast<RankedTensorType>(read.getType());
    OpBuilder b(read);
    SmallVector<int64_t> unitStrides(tile.shape.size(), 1);
    Type elemTy = resTy.getElementType();
    TypedAttr zero = isa<FloatType>(elemTy)
                         ? TypedAttr(b.getFloatAttr(elemTy, 0.0))
                         : TypedAttr(b.getIntegerAttr(elemTy, 0));
    auto window = WindowOp::create(
        b, read.getLoc(), resTy, tile.buffer, read.getOffsets(),
        /*srcOffset=*/Value(), b.getDenseI64ArrayAttr(tile.shape),
        b.getDenseI64ArrayAttr(tile.pitches),
        b.getDenseI64ArrayAttr(resTy.getShape()),
        b.getDenseI64ArrayAttr(unitStrides), zero);
    read.replaceAllUsesWith(window.getResult());
    read.erase();
  }
};

} // namespace

} // namespace mlir::triton::halo
