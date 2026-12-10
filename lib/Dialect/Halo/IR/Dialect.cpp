#include "triton/Dialect/Halo/IR/Dialect.h"

#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/DialectImplementation.h"
#include "mlir/Support/LLVM.h"
#include "llvm/ADT/STLExtras.h"

using namespace mlir;
using namespace mlir::triton;
namespace halo = mlir::triton::halo;
namespace ttg = mlir::triton::gpu;

#include "triton/Dialect/Halo/IR/Dialect.cpp.inc"
#include "triton/Dialect/Halo/IR/OpsEnums.cpp.inc"

#define GET_OP_CLASSES
#include "triton/Dialect/Halo/IR/Ops.cpp.inc"

namespace mlir::triton::halo {

void HaloDialect::initialize() {
  addOperations<
#define GET_OP_LIST
#include "triton/Dialect/Halo/IR/Ops.cpp.inc"
      >();
}

int64_t getTileFootprint(ArrayRef<int64_t> shape, ArrayRef<int64_t> pitches) {
  int64_t last = 0;
  for (auto [size, pitch] : llvm::zip_equal(shape, pitches))
    last += (size - 1) * pitch;
  return last + 1;
}

ttg::MemDescType getTileMemDescType(MLIRContext *ctx, Type elementType,
                                    int64_t numElements, unsigned numCTAs) {
  // A rank-1 layout over the trailing unit dimension leaves the leading
  // dimension free to take any size, so the tile needs no power-of-two
  // rounding. The halo ops do their own addressing on top of it.
  auto cga = ttg::CGAEncodingAttr::get1DLayout(ctx, numCTAs);
  auto enc = ttg::SwizzledSharedEncodingAttr::get(ctx, /*vec=*/1,
                                                  /*perPhase=*/1,
                                                  /*maxPhase=*/1, {0}, cga);
  return ttg::MemDescType::get({numElements, 1}, elementType, enc,
                               ttg::SharedMemorySpaceAttr::get(ctx),
                               /*mutableMemory=*/true);
}

} // namespace mlir::triton::halo

namespace {

// Checks that the flat descriptor behind a tile is large enough for it.
LogicalResult verifyTile(Operation *op, ttg::MemDescType memTy,
                         ArrayRef<int64_t> shape, ArrayRef<int64_t> pitches,
                         size_t numCoords, StringRef coordName) {
  if (shape.empty())
    return op->emitOpError("tile must have at least one dimension");
  if (shape.size() != pitches.size())
    return op->emitOpError("tile shape and pitches must have the same rank");
  if (numCoords != shape.size())
    return op->emitOpError() << "expected " << shape.size() << " " << coordName
                             << ", got " << numCoords;
  if (llvm::any_of(shape, [](int64_t s) { return s <= 0; }))
    return op->emitOpError("tile dimensions must be positive");
  if (llvm::any_of(pitches, [](int64_t p) { return p <= 0; }))
    return op->emitOpError("tile pitches must be positive");
  if (pitches.back() != 1)
    return op->emitOpError("the innermost tile dimension must be contiguous");
  for (size_t d = 0; d + 1 < shape.size(); ++d) {
    if (pitches[d] < pitches[d + 1] * shape[d + 1])
      return op->emitOpError()
             << "pitch of dimension " << d << " overlaps dimension " << d + 1;
  }
  if (memTy.getShape().size() != 2 || memTy.getShape()[1] != 1)
    return op->emitOpError("a tile must be backed by a Nx1 memdesc");
  int64_t footprint = halo::getTileFootprint(shape, pitches);
  if (memTy.getShape()[0] < footprint)
    return op->emitOpError()
           << "tile needs " << footprint << " elements but its buffer has "
           << memTy.getShape()[0];
  return success();
}

} // namespace

int64_t halo::LoadOp::getTileFootprint() {
  return halo::getTileFootprint(getShape(), getPitches());
}
int64_t halo::TMALoadOp::getTileFootprint() {
  return halo::getTileFootprint(getShape(), getPitches());
}
int64_t halo::WindowOp::getTileFootprint() {
  return halo::getTileFootprint(getShape(), getPitches());
}
int64_t halo::StoreOp::getTileFootprint() {
  return halo::getTileFootprint(getShape(), getPitches());
}

LogicalResult halo::LoadOp::verify() {
  if (failed(verifyTile(*this, getDst().getType(), getShape(), getPitches(),
                        getOrigin().size(), "origin coordinates")))
    return failure();
  if (getBounds().size() != getTileRank() ||
      getStrides().size() != getTileRank())
    return emitOpError("bounds and strides must match the tile rank");
  auto ptrTy = cast<PointerType>(getBase().getType());
  if (ptrTy.getPointeeType() != getDst().getType().getElementType())
    return emitOpError("source and tile element types differ");
  int64_t vec = getVec();
  if (vec <= 0 || !llvm::isPowerOf2_64(vec))
    return emitOpError("vec must be a positive power of two");
  if (getShape().back() % vec != 0)
    return emitOpError("vec must divide the innermost tile extent");
  for (int64_t pitch : getPitches().drop_back())
    if (pitch % vec != 0)
      return emitOpError("vec must divide every outer pitch");
  return success();
}

LogicalResult halo::TMALoadOp::verify() {
  if (failed(verifyTile(*this, getDst().getType(), getShape(), getPitches(),
                        getCoords().size(), "coordinates")))
    return failure();
  if (getTileRank() > 5)
    return emitOpError("TMA supports at most 5 dimensions");
  // TMA writes the box densely.
  int64_t pitch = 1;
  for (int d = getTileRank() - 1; d >= 0; --d) {
    if (getPitches()[d] != pitch)
      return emitOpError("a TMA tile must be densely packed");
    pitch *= getShape()[d];
  }
  if (llvm::any_of(getShape(), [](int64_t s) { return s > 256; }))
    return emitOpError("TMA box dimensions are limited to 256");
  auto barTy = getBarrier().getType();
  if (!barTy.getElementType().isInteger(64) || barTy.getNumElements() != 1)
    return emitOpError("barrier must be a single i64");
  return success();
}

LogicalResult halo::WindowOp::verify() {
  if (failed(verifyTile(*this, getSrc().getType(), getShape(), getPitches(),
                        getOffsets().size(), "offsets")))
    return failure();
  auto window = getWindow();
  if (window.size() != getTileRank() || getStrides().size() != getTileRank())
    return emitOpError("window and strides must match the tile rank");
  if (llvm::any_of(window, [](int64_t s) { return !llvm::isPowerOf2_64(s); }))
    return emitOpError("window dimensions must be powers of two");
  if (llvm::any_of(getStrides(), [](int64_t s) { return s <= 0; }))
    return emitOpError("window strides must be positive");
  auto resTy = cast<RankedTensorType>(getType());
  if (resTy.getElementType() != getSrc().getType().getElementType())
    return emitOpError("result and tile element types differ");
  int64_t numel = 1;
  for (int64_t s : window)
    numel *= s;
  if (resTy.getNumElements() != numel)
    return emitOpError("result must have as many elements as the window");
  if (auto other = getOtherAttr()) {
    if (other.getType() != resTy.getElementType())
      return emitOpError("padding value must have the element type");
  }
  return success();
}

LogicalResult halo::StoreOp::verify() {
  auto valTy = cast<RankedTensorType>(getValue().getType());
  if (failed(verifyTile(*this, getDst().getType(), getShape(), getPitches(),
                        getOffsets().size(), "offsets")))
    return failure();
  if (valTy.getRank() != getTileRank())
    return emitOpError("stored value must have the tile rank");
  if (valTy.getElementType() != getDst().getType().getElementType())
    return emitOpError("value and tile element types differ");
  return success();
}

LogicalResult halo::LoadSmemOp::verify() {
  auto srcTy = cast<RankedTensorType>(getSrc().getType());
  auto resTy = cast<RankedTensorType>(getType());
  if (srcTy.getRank() != resTy.getRank())
    return emitOpError("result must have the rank of the source");
  if (getOffsets().size() != static_cast<size_t>(srcTy.getRank()))
    return emitOpError("expected one offset per dimension");
  if (srcTy.getElementType() != resTy.getElementType())
    return emitOpError("result and source element types differ");
  return success();
}
