// Lowering of the halo dialect (programmer-visible shared-memory tiles) to
// NVVM/PTX.
//
// A tile is a flat shared-memory buffer with an arbitrary logical shape and
// row pitches. Every op computes element addresses itself from that geometry,
// which is what allows non-power-of-two tiles, unaligned and dynamic window
// offsets, and windows that produce any register layout.

#include "PatternTritonGPUOpToLLVM.h"
#include "TargetInfo.h"
#include "TritonNVIDIAGPUToLLVM/PTXAsmFormat.h"
#include "Utility.h"

#include "mlir/Conversion/LLVMCommon/Pattern.h"
#include "mlir/Dialect/LLVMIR/NVVMDialect.h"
#include "mlir/IR/Matchers.h"
#include "triton/Conversion/TritonGPUToLLVM/Utility.h"
#include "triton/Dialect/Halo/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/LinearLayoutConversions.h"

using namespace mlir;
using namespace mlir::triton;
using namespace mlir::triton::gpu;
namespace halo = mlir::triton::halo;

namespace {

// Address of element `elemOffset` of the tile behind `memDesc`.
Value tileBase(Location loc, ConversionPatternRewriter &rewriter,
               Value llMemDesc, Type llvmElemTy, Value elemOffset) {
  auto b = TritonLLVMOpBuilder(loc, rewriter);
  auto smemObj = LLVM::getSharedMemoryObjectFromStruct(loc, llMemDesc,
                                                       llvmElemTy, rewriter);
  Value base = smemObj.getBase();
  if (elemOffset)
    base = b.gep(base.getType(), llvmElemTy, base, elemOffset);
  return base;
}

std::optional<int64_t> getConstantI32(Value v) {
  APInt value;
  if (matchPattern(v, m_ConstantInt(&value)))
    return value.getSExtValue();
  return std::nullopt;
}

int64_t lowestSetBit(int64_t v) {
  return v == 0 ? (int64_t(1) << 30) : (v & -v);
}

// Number of consecutive registers of `ll` that hold consecutive elements of
// the innermost dimension.
int64_t registerRunAlongInnermost(const LinearLayout &ll, unsigned rank) {
  MLIRContext *ctx = ll.getInDimNames().begin()->getContext();
  StringAttr kReg = StringAttr::get(ctx, "register");
  int64_t run = 1;
  for (int i = 0; i < ll.getInDimSizeLog2(kReg); ++i) {
    auto basis = ll.getBasis(kReg, i);
    bool isNext = true;
    for (unsigned d = 0; d < rank; ++d)
      isNext &= basis[d] == (d == rank - 1 ? run : 0);
    if (!isNext)
      break;
    run *= 2;
  }
  return run;
}

// Geometry shared by the register<->tile ops.
struct WindowAddressing {
  SmallVector<int64_t> shape, pitches, window, strides;
  SmallVector<Value> offsets;
  // Row-major strides of the register tensor (all powers of two).
  SmallVector<int64_t> resultShape;

  // Tile coordinates of the element at register-tensor index `idx`.
  SmallVector<Value> tileCoords(TritonLLVMOpBuilder &b,
                                ArrayRef<Value> idx) const {
    // Linear position in the (row-major) window.
    Value lin = b.i32_val(0);
    int64_t scale = 1;
    for (int d = resultShape.size() - 1; d >= 0; --d) {
      lin = b.add(lin, b.mul(idx[d], b.i32_val(scale)));
      scale *= resultShape[d];
    }
    // Back to window coordinates, then to tile coordinates.
    SmallVector<Value> coords(window.size());
    int64_t suffix = 1;
    for (int k = window.size() - 1; k >= 0; --k) {
      Value w =
          b.and_(b.udiv(lin, b.i32_val(suffix)), b.i32_val(window[k] - 1));
      if (window[k] == 1)
        w = b.i32_val(0);
      coords[k] = b.add(offsets[k], b.mul(w, b.i32_val(strides[k])));
      suffix *= window[k];
    }
    return coords;
  }

  Value linearOffset(TritonLLVMOpBuilder &b, ArrayRef<Value> coords) const {
    Value off = b.i32_val(0);
    for (auto [c, p] : llvm::zip_equal(coords, pitches))
      off = b.add(off, b.mul(c, b.i32_val(p)));
    return off;
  }

  Value inBounds(TritonLLVMOpBuilder &b, ArrayRef<Value> coords) const {
    Value ok = b.true_val();
    for (auto [c, s] : llvm::zip_equal(coords, shape))
      ok = b.and_(ok, b.icmp_ult(c, b.i32_val(s)));
    return ok;
  }

  // Widest vector, in elements, such that `vec` consecutive registers map to
  // consecutive, aligned shared-memory addresses (and are all in or all out
  // of bounds when `checked`).
  int64_t vectorWidth(const LinearLayout &ll, unsigned elemBytes,
                      Value tileOffset, bool checked) const {
    unsigned rank = resultShape.size();
    int64_t vec = registerRunAlongInnermost(ll, rank);
    vec = std::min<int64_t>(vec, 16 / elemBytes);
    // Consecutive window elements along the innermost dimension stay in one
    // row of the window and of the tile.
    vec = std::min<int64_t>(vec, window.back());
    if (strides.back() != 1)
      return 1;
    for (int64_t p : ArrayRef<int64_t>(pitches).drop_back())
      vec = std::min(vec, lowestSetBit(p));
    auto innerOffset = getConstantI32(offsets.back());
    if (!innerOffset)
      return 1;
    vec = std::min(vec, lowestSetBit(*innerOffset));
    if (tileOffset) {
      auto cst = getConstantI32(tileOffset);
      if (!cst)
        return 1;
      vec = std::min(vec, lowestSetBit(*cst));
    }
    if (checked)
      vec = std::min(vec, lowestSetBit(shape.back()));
    return std::max<int64_t>(vec, 1);
  }
};

template <typename OpT>
WindowAddressing
makeAddressing(OpT op, ValueRange offsets, ArrayRef<int64_t> resultShape,
               ArrayRef<int64_t> window, ArrayRef<int64_t> strides) {
  WindowAddressing a;
  a.shape.assign(op.getShape().begin(), op.getShape().end());
  a.pitches.assign(op.getPitches().begin(), op.getPitches().end());
  a.window.assign(window.begin(), window.end());
  a.strides.assign(strides.begin(), strides.end());
  a.offsets.assign(offsets.begin(), offsets.end());
  a.resultShape.assign(resultShape.begin(), resultShape.end());
  return a;
}

//===----------------------------------------------------------------------===//
// halo.window
//===----------------------------------------------------------------------===//

struct WindowOpConversion : public ConvertOpToLLVMPattern<halo::WindowOp> {
  WindowOpConversion(LLVMTypeConverter &converter,
                     const NVIDIA::TargetInfo &targetInfo,
                     PatternBenefit benefit)
      : ConvertOpToLLVMPattern(converter, benefit), targetInfo(targetInfo) {}

  LogicalResult
  matchAndRewrite(halo::WindowOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    auto resTy = cast<RankedTensorType>(op.getType());
    Type elemTy = getTypeConverter()->convertType(resTy.getElementType());
    unsigned elemBytes = std::max(1u, elemTy.getIntOrFloatBitWidth() / 8);

    Value base = tileBase(loc, rewriter, adaptor.getSrc(), elemTy,
                          adaptor.getSrcOffset());
    auto addressing = makeAddressing(op, adaptor.getOffsets(), resTy.getShape(),
                                     op.getWindow(), op.getStrides());
    bool checked = op.getOtherAttr() && !provablyInBounds(op);

    LinearLayout ll = toLinearLayout(resTy);
    auto indices = emitIndices(loc, rewriter, targetInfo, resTy.getEncoding(),
                               resTy, /*withCTAOffset=*/false);
    SmallVector<Value> results(indices.size());

    if (!checked && ldMatrixApplies(op, adaptor, ll, elemBytes)) {
      emitLdMatrix(loc, rewriter, base, elemTy, addressing, indices, results);
      rewriter.replaceOp(op, packLLElements(loc, getTypeConverter(), results,
                                            rewriter, resTy));
      return success();
    }

    // Fast path: whole aligned vectors read with plain loads. A window that
    // starts `shift` elements past an aligned address reads the two aligned
    // vectors around each run and picks the elements in registers. Plain
    // loads let LLVM share vectors between the taps of a stencil, which read
    // overlapping windows of the same tile.
    int64_t vec = checked ? 1 : alignedVector(op, ll, elemBytes);
    if (vec > 1) {
      int64_t shift = *getConstantI32(op.getOffsets().back()) % vec;
      Type vecTy = VectorType::get(vec, elemTy);
      unsigned align = vec * elemBytes;
      for (size_t r = 0; r < indices.size(); r += vec) {
        auto coords = addressing.tileCoords(b, indices[r]);
        Value off = b.sub(addressing.linearOffset(b, coords), b.i32_val(shift));
        Value lo =
            b.load(vecTy, b.gep(base.getType(), elemTy, base, off), align);
        Value hi;
        if (shift)
          hi = b.load(vecTy,
                      b.gep(base.getType(), elemTy, base,
                            Value(b.add(off, b.i32_val(vec)))),
                      align);
        for (int64_t i = 0; i < vec; ++i) {
          int64_t k = i + shift;
          results[r + i] =
              k < vec ? b.extract_element(elemTy, lo, b.i32_val(k))
                      : b.extract_element(elemTy, hi, b.i32_val(k - vec));
        }
      }
    } else {
      Value other;
      if (checked)
        other =
            LLVM::ConstantOp::create(rewriter, loc, elemTy, op.getOtherAttr());
      for (size_t r = 0; r < indices.size(); ++r) {
        auto coords = addressing.tileCoords(b, indices[r]);
        Value ptr = b.gep(base.getType(), elemTy, base,
                          addressing.linearOffset(b, coords));
        if (!checked) {
          results[r] = b.load(elemTy, ptr, elemBytes);
          continue;
        }
        Value pred = addressing.inBounds(b, coords);
        Value v = targetInfo.loadShared(rewriter, loc, ptr, elemTy, pred);
        results[r] = b.select(pred, v, other);
      }
    }

    rewriter.replaceOp(
        op, packLLElements(loc, getTypeConverter(), results, rewriter, resTy));
    return success();
  }

private:
  // Whether the window is the A operand of an mma.sync that ldmatrix.x4 can
  // load one 16x16 block at a time. ldmatrix takes one row address per lane,
  // so rows may sit anywhere in the tile (strided and dilated windows are
  // fine); each row must be 8 contiguous, 16-byte aligned elements.
  static bool ldMatrixApplies(halo::WindowOp op, OpAdaptor adaptor,
                              const LinearLayout &ll, unsigned elemBytes) {
    auto resTy = cast<RankedTensorType>(op.getType());
    auto dot = dyn_cast<DotOperandEncodingAttr>(resTy.getEncoding());
    if (!dot || dot.getOpIdx() != 0 || elemBytes != 2 || resTy.getRank() != 2)
      return false;
    auto mma = dyn_cast<NvidiaMmaEncodingAttr>(dot.getParent());
    if (!mma || !mma.isAmpere())
      return false;
    // K must run along the window's innermost dimension, contiguously.
    ArrayRef<int64_t> shape = resTy.getShape();
    if (shape[0] % 16 || shape[1] % 16 || op.getWindow().back() != shape[1] ||
        op.getStrides().back() != 1)
      return false;
    auto inner = getConstantI32(op.getOffsets().back());
    if (!inner || *inner < 0 || *inner % 8)
      return false;
    for (int64_t p : op.getPitches().drop_back())
      if (p % 8)
        return false;
    if (Value off = adaptor.getSrcOffset()) {
      auto c = getConstantI32(op.getSrcOffset());
      if (!c || *c % 8)
        return false;
    }
    // The register and lane bits must be those of the mma.sync A fragment,
    // which is also the order ldmatrix.x4 returns: per 16x16 block, registers
    // (m, k) = (0,0) (0,1) (8,0) (8,1) (0,8) (0,9) (8,8) (8,9) and lanes
    // spreading over m = lane / 4, k = 2 * (lane % 4). Everything else (more
    // registers, warps) must move whole blocks.
    MLIRContext *ctx = op.getContext();
    StringAttr kReg = StringAttr::get(ctx, "register");
    StringAttr kLane = StringAttr::get(ctx, "lane");
    using Basis = std::vector<int32_t>;
    const Basis regs[] = {{0, 1}, {8, 0}, {0, 8}};
    const Basis lanes[] = {{0, 2}, {0, 4}, {1, 0}, {2, 0}, {4, 0}};
    if (ll.getInDimSizeLog2(kReg) < 3 || ll.getInDimSizeLog2(kLane) != 5)
      return false;
    for (StringAttr inDim : ll.getInDimNames()) {
      for (int i = 0; i < ll.getInDimSizeLog2(inDim); ++i) {
        const std::vector<int32_t> &basis = ll.getBasis(inDim, i);
        if (inDim == kReg && i < 3) {
          if (basis != regs[i])
            return false;
        } else if (inDim == kLane) {
          if (basis != lanes[i])
            return false;
        } else if (basis[0] % 16 || basis[1] % 16) {
          return false;
        }
      }
    }
    return true;
  }

  static void emitLdMatrix(Location loc, ConversionPatternRewriter &rewriter,
                           Value base, Type elemTy,
                           const WindowAddressing &addressing,
                           ArrayRef<SmallVector<Value>> indices,
                           SmallVector<Value> &results) {
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    MLIRContext *ctx = rewriter.getContext();
    Value lane = getLaneId(rewriter, loc);
    // Lane l gives row l % 8 of matrix l / 8; matrices 1 and 3 are 8 rows
    // down, matrices 2 and 3 are 8 columns right.
    Value laneRow =
        b.add(b.and_(lane, b.i32_val(7)), b.and_(lane, b.i32_val(8)));
    Value laneCol = b.mul(b.lshr(lane, b.i32_val(4)), b.i32_val(8));
    Type resultTy =
        LLVM::LLVMStructType::getLiteral(ctx, SmallVector<Type>(4, i32_ty));
    Type pairTy = vec_ty(elemTy, 2);
    for (size_t r = 0; r < indices.size(); r += 8) {
      // This thread's register r is at (block + lane / 4, block + 2 *
      // (lane % 4)); the block origin is a multiple of 16 in both dims.
      Value mBlock = b.and_(indices[r][0], b.i32_val(~15));
      Value kBlock = b.and_(indices[r][1], b.i32_val(~15));
      auto coords = addressing.tileCoords(
          b, {b.add(mBlock, laneRow), b.add(kBlock, laneCol)});
      Value ptr = b.gep(base.getType(), elemTy, base,
                        addressing.linearOffset(b, coords));
      Value res =
          NVVM::LdMatrixOp::create(rewriter, loc, resultTy, ptr, /*num=*/4,
                                   NVVM::MMALayout::row,
                                   NVVM::LdStMatrixShapeAttr::get(ctx, 8, 8),
                                   NVVM::LdStMatrixEltType::B16)
              .getResult();
      for (int j = 0; j < 4; ++j) {
        Value pair = b.bitcast(b.extract_val(i32_ty, res, j), pairTy);
        results[r + 2 * j] = b.extract_element(pair, b.i32_val(0));
        results[r + 2 * j + 1] = b.extract_element(pair, b.i32_val(1));
      }
    }
  }

  // Constant offsets that keep the whole window inside the tile need no
  // per-element bounds checks.
  static bool provablyInBounds(halo::WindowOp op) {
    for (auto [i, off] : llvm::enumerate(op.getOffsets())) {
      auto c = getConstantI32(off);
      if (!c || *c < 0 ||
          *c + (op.getWindow()[i] - 1) * op.getStrides()[i] >= op.getShape()[i])
        return false;
    }
    return true;
  }

  // Number of elements per aligned vector load, or 1 if the window cannot be
  // read with aligned vectors.
  static int64_t alignedVector(halo::WindowOp op, const LinearLayout &ll,
                               unsigned elemBytes) {
    auto resTy = cast<RankedTensorType>(op.getType());
    unsigned resRank = resTy.getRank();
    if (op.getStrides().back() != 1)
      return 1;
    // The result's innermost dimension must be the window's innermost one.
    if (resTy.getShape().back() > op.getWindow().back())
      return 1;
    if (!getConstantI32(op.getOffsets().back()) ||
        *getConstantI32(op.getOffsets().back()) < 0)
      return 1;
    int64_t vec = std::min<int64_t>(registerRunAlongInnermost(ll, resRank),
                                    16 / elemBytes);
    vec = std::min<int64_t>(vec, resTy.getShape().back());
    // Every run must start at a multiple of `vec` along the innermost dim.
    MLIRContext *ctx = op.getContext();
    StringAttr kReg = StringAttr::get(ctx, "register");
    for (StringAttr inDim : ll.getInDimNames()) {
      for (int i = 0; i < ll.getInDimSizeLog2(inDim); ++i) {
        if (inDim == kReg && (int64_t(1) << i) < vec)
          continue;
        int64_t inner = ll.getBasis(inDim, i)[resRank - 1];
        vec = std::min(vec, lowestSetBit(inner));
      }
    }
    for (int64_t p : op.getPitches().drop_back())
      vec = std::min(vec, lowestSetBit(p));
    if (Value off = op.getSrcOffset()) {
      auto c = getConstantI32(off);
      if (!c)
        return 1;
      vec = std::min(vec, lowestSetBit(*c));
    }
    // A shifted run also reads up to `vec - 1` elements past the end of its
    // row; tiles reserve kTileSlackBytes after their footprint for that.
    return vec < 2 ? 1 : vec;
  }

  const NVIDIA::TargetInfo &targetInfo;
};

//===----------------------------------------------------------------------===//
// halo.store
//===----------------------------------------------------------------------===//

struct StoreOpConversion : public ConvertOpToLLVMPattern<halo::StoreOp> {
  StoreOpConversion(LLVMTypeConverter &converter,
                    const NVIDIA::TargetInfo &targetInfo,
                    PatternBenefit benefit)
      : ConvertOpToLLVMPattern(converter, benefit), targetInfo(targetInfo) {}

  LogicalResult
  matchAndRewrite(halo::StoreOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    auto valTy = cast<RankedTensorType>(op.getValue().getType());
    Type elemTy = getTypeConverter()->convertType(valTy.getElementType());
    unsigned elemBytes = std::max(1u, elemTy.getIntOrFloatBitWidth() / 8);

    Value base = tileBase(loc, rewriter, adaptor.getDst(), elemTy,
                          adaptor.getDstOffset());
    SmallVector<int64_t> unit(valTy.getRank(), 1);
    auto addressing = makeAddressing(op, adaptor.getOffsets(), valTy.getShape(),
                                     valTy.getShape(), unit);
    bool checked = op.getMasked();

    LinearLayout ll = toLinearLayout(valTy);
    int64_t vec =
        addressing.vectorWidth(ll, elemBytes, op.getDstOffset(), checked);
    auto indices = emitIndices(loc, rewriter, targetInfo, valTy.getEncoding(),
                               valTy, /*withCTAOffset=*/false);
    auto values = unpackLLElements(loc, adaptor.getValue(), rewriter);

    // Registers that replicate another thread's element would only write the
    // same value again; keep a single writer for each element.
    Value notReplica = emitRedundantThreadPredicate(getFreeVariableMasks(valTy),
                                                    rewriter, loc, targetInfo);

    Type vecTy = vec == 1 ? elemTy : VectorType::get(vec, elemTy);
    for (size_t r = 0; r < indices.size(); r += vec) {
      auto coords = addressing.tileCoords(b, indices[r]);
      Value ptr = b.gep(base.getType(), elemTy, base,
                        addressing.linearOffset(b, coords));
      Value pred = checked ? addressing.inBounds(b, coords) : b.true_val();
      if (notReplica)
        pred = b.and_(pred, notReplica);
      Value packed;
      if (vec == 1) {
        packed = values[r];
      } else {
        packed = b.undef(vecTy);
        for (int64_t i = 0; i < vec; ++i)
          packed = b.insert_element(vecTy, packed, values[r + i], b.i32_val(i));
      }
      targetInfo.storeShared(rewriter, loc, ptr, packed, pred);
    }
    rewriter.eraseOp(op);
    return success();
  }

private:
  const NVIDIA::TargetInfo &targetInfo;
};

//===----------------------------------------------------------------------===//
// halo.load
//===----------------------------------------------------------------------===//

// Maps a coordinate that may lie outside [0, bound) back inside it.
Value remapCoord(TritonLLVMOpBuilder &b, Value g, Value bound,
                 halo::Padding padding) {
  Value zero = b.i32_val(0);
  Value last = b.sub(bound, b.i32_val(1));
  switch (padding) {
  case halo::Padding::ZERO:
  case halo::Padding::REPLICATE:
    // Zero padding only needs a safe address; the value is replaced later.
    return b.smin(b.smax(g, zero), last);
  case halo::Padding::REFLECT: {
    // reflect101: -1 -> 1, B -> B - 2. Assumes the halo is smaller than the
    // tensor; the final clamp keeps the address valid regardless.
    Value lo = b.select(b.icmp_slt(g, zero), b.sub(zero, g), g);
    Value hi =
        b.select(b.icmp_sge(lo, bound),
                 b.sub(b.sub(b.add(bound, bound), b.i32_val(2)), lo), lo);
    return b.smin(b.smax(hi, zero), last);
  }
  }
  llvm_unreachable("unknown padding");
}

struct LoadOpConversion : public ConvertOpToLLVMPattern<halo::LoadOp> {
  LoadOpConversion(LLVMTypeConverter &converter,
                   const NVIDIA::TargetInfo &targetInfo, int computeCapability,
                   PatternBenefit benefit)
      : ConvertOpToLLVMPattern(converter, benefit), targetInfo(targetInfo),
        computeCapability(computeCapability) {}

  LogicalResult
  matchAndRewrite(halo::LoadOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    MLIRContext *ctx = rewriter.getContext();
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    Type elemTy =
        getTypeConverter()->convertType(op.getDst().getType().getElementType());
    unsigned elemBytes = std::max(1u, elemTy.getIntOrFloatBitWidth() / 8);

    ArrayRef<int64_t> shape = op.getShape();
    ArrayRef<int64_t> pitches = op.getPitches();
    unsigned rank = shape.size();
    int64_t vec = op.getVec();
    int64_t vecBytes = vec * elemBytes;
    bool useCpAsync = computeCapability >= 80 &&
                      (vecBytes == 4 || vecBytes == 8 || vecBytes == 16);
    halo::Padding padding = op.getPadding();
    bool zeroFill = padding == halo::Padding::ZERO;
    // Every vector is either fully in or fully out of bounds.
    bool wholeVectors = vec == 1 || op.getBoundsAligned();

    Value smemBase = tileBase(loc, rewriter, adaptor.getDst(), elemTy,
                              adaptor.getDstOffset());
    Value gmemBase = adaptor.getBase();
    auto origin = adaptor.getOrigin();
    auto bounds = adaptor.getBounds();
    SmallVector<Value> strides;
    for (Value s : adaptor.getStrides())
      strides.push_back(b.sext(i64_ty, s));

    int numThreads = lookupNumWarps(op) * lookupThreadsPerWarp(rewriter);
    Value tid = getThreadId(rewriter, loc);

    int64_t vecsPerRow = shape.back() / vec;
    int64_t numVecs = vecsPerRow;
    for (unsigned d = 0; d + 1 < rank; ++d)
      numVecs *= shape[d];
    int64_t numIters = llvm::divideCeil(numVecs, numThreads);

    Type vecTy = vec == 1 ? elemTy : VectorType::get(vec, elemTy);
    Value zeroVec = LLVM::ZeroOp::create(rewriter, loc, vecTy);

    for (int64_t it = 0; it < numIters; ++it) {
      Value v = b.add(tid, b.i32_val(it * numThreads));
      Value active = (it + 1) * numThreads > numVecs
                         ? b.icmp_slt(v, b.i32_val(numVecs))
                         : b.true_val();

      // Tile coordinates of the first element of vector `v`.
      SmallVector<Value> t(rank);
      t[rank - 1] = b.mul(b.urem(v, b.i32_val(vecsPerRow)), b.i32_val(vec));
      Value rest = b.udiv(v, b.i32_val(vecsPerRow));
      for (int d = rank - 2; d >= 0; --d) {
        t[d] = d == 0 ? rest : b.urem(rest, b.i32_val(shape[d]));
        if (d > 0)
          rest = b.udiv(rest, b.i32_val(shape[d]));
      }

      // Global coordinates, their in-range versions, and bounds checks.
      SmallVector<Value> g(rank), safe(rank);
      Value outerIn = b.true_val();
      for (unsigned d = 0; d < rank; ++d) {
        g[d] = b.add(origin[d], t[d]);
        safe[d] = remapCoord(b, g[d], bounds[d], padding);
        if (d + 1 < rank)
          outerIn = b.and_(outerIn, b.icmp_ult(g[d], bounds[d]));
      }
      Value innerLast = b.add(g[rank - 1], b.i32_val(vec - 1));
      Value innerIn = b.and_(b.icmp_sge(g[rank - 1], b.i32_val(0)),
                             b.icmp_slt(innerLast, bounds[rank - 1]));

      Value smemOff = b.i32_val(0);
      for (unsigned d = 0; d < rank; ++d)
        smemOff = b.add(smemOff, b.mul(t[d], b.i32_val(pitches[d])));
      Value smemPtr = b.gep(smemBase.getType(), elemTy, smemBase, smemOff);

      // Rows are remapped as a whole; only the innermost dimension needs
      // per-element care at the borders.
      auto globalPtr = [&](ArrayRef<Value> coords) {
        Value off = b.i64_val(0);
        for (unsigned d = 0; d < rank; ++d)
          off = b.add(off, b.mul(b.sext(i64_ty, coords[d]), strides[d]));
        return b.gep(gmemBase.getType(), elemTy, gmemBase, off);
      };

      SmallVector<Value> rowCoords(safe);
      rowCoords[rank - 1] = g[rank - 1];
      // Vectors that lie inside the row take the fast path. For zero padding
      // a vector in an out-of-bounds row is still written (with zeros).
      Value vectorPath = zeroFill
                             ? (wholeVectors ? active : b.and_(active, innerIn))
                             : b.and_(active, innerIn);
      Value vectorFill = zeroFill ? b.and_(outerIn, innerIn) : b.true_val();
      // With single elements, or whole vectors under zero padding, one path
      // covers everything: remap the address and decide the fill.
      bool singlePath = vec == 1 || (zeroFill && wholeVectors);
      if (singlePath) {
        vectorPath = active;
        // Keep the whole vector inside the row so its address is valid even
        // when the copy only writes zeros.
        rowCoords[rank - 1] =
            vec == 1 ? safe[rank - 1]
                     : b.smin(b.smax(g[rank - 1], b.i32_val(0)),
                              b.sub(bounds[rank - 1], b.i32_val(vec)));
        // A whole vector is in bounds iff its first element is.
        vectorFill =
            zeroFill
                ? b.and_(outerIn, b.icmp_ult(g[rank - 1], bounds[rank - 1]))
                : b.true_val();
      }

      auto emitVector = [&]() {
        Value src = globalPtr(rowCoords);
        if (useCpAsync) {
          PTXBuilder ptx;
          auto &cp = *ptx.create<PTXCpAsyncLoadInstr>(
              vecBytes == 16 ? CacheModifier::CG : CacheModifier::CA);
          auto *dst = ptx.newAddrOperand(smemPtr, "r");
          auto *srcOp = ptx.newAddrOperand(src, "l");
          auto *size = ptx.newConstantOperand(vecBytes);
          auto *ignore = ptx.newOperand(b.xor_(vectorFill, b.true_val()), "b");
          cp(dst, srcOp, size, ignore);
          ptx.launch(rewriter, loc, void_ty(ctx));
        } else {
          Value val = b.load(vecTy, src, vecBytes);
          val = b.select(vectorFill, val, zeroVec);
          targetInfo.storeShared(rewriter, loc, smemPtr, val, b.true_val());
        }
      };

      auto emitScalars = [&]() {
        for (int64_t i = 0; i < vec; ++i) {
          Value gi = b.add(g[rank - 1], b.i32_val(i));
          SmallVector<Value> coords(safe);
          coords[rank - 1] = remapCoord(b, gi, bounds[rank - 1], padding);
          Value val = b.load(elemTy, globalPtr(coords), elemBytes);
          if (zeroFill) {
            Value in = b.and_(outerIn, b.icmp_ult(gi, bounds[rank - 1]));
            val = b.select(in, val, b.null(elemTy));
          }
          Value dst = b.gep(smemBase.getType(), elemTy, smemPtr, b.i32_val(i));
          targetInfo.storeShared(rewriter, loc, dst, val, b.true_val());
        }
      };

      if (singlePath) {
        auto [prev, body, next] = createIfBlock(rewriter, loc, vectorPath);
        rewriter.setInsertionPointToStart(body);
        emitVector();
        rewriter.setInsertionPointToStart(next);
      } else {
        {
          auto [prev, body, next] = createIfBlock(rewriter, loc, vectorPath);
          rewriter.setInsertionPointToStart(body);
          emitVector();
          rewriter.setInsertionPointToStart(next);
        }
        {
          Value scalarPath = b.and_(active, b.xor_(innerIn, b.true_val()));
          auto [prev, body, next] = createIfBlock(rewriter, loc, scalarPath);
          rewriter.setInsertionPointToStart(body);
          emitScalars();
          rewriter.setInsertionPointToStart(next);
        }
      }
    }

    if (useCpAsync) {
      NVVM::CpAsyncCommitGroupOp::create(rewriter, loc);
      // An async load leaves the wait to a later ttg.async_wait.
      if (!op.getAsync())
        NVVM::CpAsyncWaitGroupOp::create(rewriter, loc, 0);
    }
    rewriter.eraseOp(op);
    return success();
  }

private:
  const NVIDIA::TargetInfo &targetInfo;
  int computeCapability;
};

//===----------------------------------------------------------------------===//
// halo.tma_load
//===----------------------------------------------------------------------===//

void emitPtx(ConversionPatternRewriter &rewriter, Location loc,
             const std::string &ptx,
             ArrayRef<std::pair<Value, StringRef>> args) {
  PTXBuilder builder;
  auto &inst = *builder.create(ptx);
  SmallVector<PTXBuilder::Operand *> operands;
  for (auto [value, constraint] : args)
    operands.push_back(builder.newOperand(value, constraint.str()));
  inst(operands, /*onlyAttachMLIRArgs=*/true);
  builder.launch(rewriter, loc, void_ty(rewriter.getContext()));
}

struct TMALoadOpConversion : public ConvertOpToLLVMPattern<halo::TMALoadOp> {
  TMALoadOpConversion(LLVMTypeConverter &converter,
                      const NVIDIA::TargetInfo &targetInfo,
                      PatternBenefit benefit)
      : ConvertOpToLLVMPattern(converter, benefit), targetInfo(targetInfo) {}

  LogicalResult
  matchAndRewrite(halo::TMALoadOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    Type elemTy =
        getTypeConverter()->convertType(op.getDst().getType().getElementType());
    unsigned elemBytes = std::max(1u, elemTy.getIntOrFloatBitWidth() / 8);
    int64_t bytes = elemBytes;
    for (int64_t s : op.getShape())
      bytes *= s;
    unsigned rank = op.getTileRank();

    Value dst = tileBase(loc, rewriter, adaptor.getDst(), elemTy,
                         adaptor.getDstOffset());
    Value bar = LLVM::getSharedMemoryObjectFromStruct(loc, adaptor.getBarrier(),
                                                      i64_ty, rewriter)
                    .getBase();
    Value leader = b.icmp_eq(getThreadId(rewriter, loc), b.i32_val(0));
    bool privateBarrier = !op.getPhase();

    if (privateBarrier) {
      // Other threads may still be polling an earlier use of this barrier.
      targetInfo.barrier(loc, rewriter, triton::gpu::AddrSpace::Local);
      emitPtx(rewriter, loc, "@$0 mbarrier.init.shared::cta.b64 [$1], 1;",
              {{leader, "b"}, {bar, "r"}});
      targetInfo.barrier(loc, rewriter, triton::gpu::AddrSpace::Local);
    }

    // The descriptor lives in global memory, written through the generic proxy
    // (a host copy before launch). The TMA unit reads it through the tensormap
    // proxy, which must acquire it first.
    emitPtx(rewriter, loc,
            "@$0 fence.proxy.tensormap::generic.acquire.gpu [$1], 128;",
            {{leader, "b"}, {adaptor.getDesc(), "l"}});
    // Order earlier generic-proxy accesses of the tile before the bulk copy.
    emitPtx(rewriter, loc, "@$0 fence.proxy.async.shared::cta;",
            {{leader, "b"}});
    emitPtx(rewriter, loc,
            "@$0 mbarrier.arrive.expect_tx.shared::cta.b64 _, [$1], " +
                std::to_string(bytes) + ";",
            {{leader, "b"}, {bar, "r"}});

    // TMA coordinates run from the innermost dimension outwards.
    std::string copy = "@$0 cp.async.bulk.tensor." + std::to_string(rank) +
                       "d.shared::cta.global.mbarrier::complete_tx::bytes "
                       "[$1], [$2, {";
    SmallVector<std::pair<Value, StringRef>> args = {
        {leader, "b"}, {dst, "r"}, {adaptor.getDesc(), "l"}};
    for (unsigned i = 0; i < rank; ++i) {
      copy += (i ? ", $" : "$") + std::to_string(4 + i);
    }
    copy += "}], [$3];";
    args.push_back({bar, "r"});
    for (int d = rank - 1; d >= 0; --d)
      args.push_back({adaptor.getCoords()[d], "r"});
    emitPtx(rewriter, loc, copy, args);

    Value phase = privateBarrier ? b.i32_val(0) : adaptor.getPhase();
    emitPtx(rewriter, loc, R"({
	.reg .pred complete;
	waitLoop:
	mbarrier.try_wait.parity.shared::cta.b64 complete, [$0], $1;
	@!complete bra.uni waitLoop;
})",
            {{bar, "r"}, {phase, "r"}});

    if (privateBarrier) {
      targetInfo.barrier(loc, rewriter, triton::gpu::AddrSpace::Local);
      emitPtx(rewriter, loc, "@$0 mbarrier.inval.shared::cta.b64 [$1];",
              {{leader, "b"}, {bar, "r"}});
    }
    rewriter.eraseOp(op);
    return success();
  }

private:
  const NVIDIA::TargetInfo &targetInfo;
};

} // namespace

void mlir::triton::NVIDIA::populateHaloOpToLLVMPatterns(
    LLVMTypeConverter &typeConverter, const TargetInfo &targetInfo,
    int computeCapability, RewritePatternSet &patterns,
    PatternBenefit benefit) {
  patterns.add<WindowOpConversion, StoreOpConversion, TMALoadOpConversion>(
      typeConverter, targetInfo, benefit);
  patterns.add<LoadOpConversion>(typeConverter, targetInfo, computeCapability,
                                 benefit);
}
