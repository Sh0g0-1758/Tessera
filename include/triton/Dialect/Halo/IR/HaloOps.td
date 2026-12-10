#ifndef HALO_OPS
#define HALO_OPS

include "triton/Dialect/Halo/IR/HaloDialect.td"
include "triton/Dialect/Triton/IR/TritonInterfaces.td"
include "triton/Dialect/Triton/IR/TritonTypes.td"
include "triton/Dialect/TritonGPU/IR/TritonGPUTypes.td"
include "triton/Dialect/TritonGPU/IR/TritonGPUMemoryEffects.td"
include "mlir/IR/EnumAttr.td"
include "mlir/IR/BuiltinAttributeInterfaces.td"
include "mlir/Interfaces/SideEffectInterfaces.td"

def GlobalMemory : Resource<"::mlir::triton::GlobalMemory">;

class Halo_Op<string mnemonic, list<Trait> traits = []> :
    Op<Halo_Dialect, mnemonic, !listconcat(traits, [VerifyTensorLayoutsTrait])>;

def Halo_PaddingZero : I32EnumAttrCase<"ZERO", 0, "zero">;
def Halo_PaddingReplicate : I32EnumAttrCase<"REPLICATE", 1, "replicate">;
def Halo_PaddingReflect : I32EnumAttrCase<"REFLECT", 2, "reflect">;

def Halo_PaddingAttr : I32EnumAttr<"Padding",
    "how a tile load fills elements that fall outside the source bounds",
    [Halo_PaddingZero, Halo_PaddingReplicate, Halo_PaddingReflect]> {
  let cppNamespace = "::mlir::triton::halo";
}

// Every op that touches a tile carries its logical geometry.
class Halo_TileOp<string mnemonic, list<Trait> traits = []> :
    Halo_Op<mnemonic, traits> {
  code tileClassDecl = [{
    /// Number of logical dimensions of the tile.
    unsigned getTileRank() { return getShape().size(); }
    /// Number of elements the tile occupies, including row padding.
    int64_t getTileFootprint();
  }];
}

def Halo_LoadOp : Halo_TileOp<"load", [AttrSizedOperandSegments]> {
  let summary = "copy a region of a global tensor, with its halo, into a tile";

  let description = [{
    Copies the box `[origin, origin + shape)` of a strided global tensor into
    the tile `dst`. Coordinates may be negative or run past `bounds`; those
    elements are filled according to `padding`:

      * `zero`      - 0
      * `replicate` - the nearest in-bounds element (clamp to edge)
      * `reflect`   - mirror without repeating the edge (`reflect101`)

    The tile is complete for every thread of the program when the op returns.
    `vec` is the number of contiguous elements moved per copy instruction; it
    is chosen by `halo-assign-vector-width` and must divide the innermost tile
    extent and all outer pitches. `boundsAligned` records that the innermost
    bound and origin are multiples of `vec`, so every vector is either fully
    in bounds or fully out of bounds.

    `dst_offset` (in elements) selects a sub-buffer inside a multi-buffered
    allocation.

    With `async`, the op only issues the copy and commits it as a `cp.async`
    group: the tile must not be read until a `ttg.async_wait` followed by a
    CTA barrier. That lets a loop fill the next tile while it computes on
    the current one. Without `async` the op waits for its own copy.
  }];

  let arguments = (ins
    Arg<TT_Ptr, "", [MemRead<GlobalMemory>]>:$base,
    Arg<TTG_MemDescType, "", GenericSharedWrite>:$dst,
    Variadic<I32>:$origin,
    Variadic<I32>:$bounds,
    Variadic<I32>:$strides,
    Optional<I32>:$dstOffset,
    DenseI64ArrayAttr:$shape,
    DenseI64ArrayAttr:$pitches,
    DefaultValuedAttr<Halo_PaddingAttr, "::mlir::triton::halo::Padding::ZERO">:$padding,
    DefaultValuedAttr<I32Attr, "1">:$vec,
    UnitAttr:$boundsAligned,
    UnitAttr:$async
  );

  let assemblyFormat = [{
    $base `,` $dst (`+` $dstOffset^)? `[` $origin `]`
    `bounds` `[` $bounds `]` `strides` `[` $strides `]`
    attr-dict `:` qualified(type($base)) `->` qualified(type($dst))
  }];

  let extraClassDeclaration = tileClassDecl;
  let hasVerifier = 1;
}

def Halo_TMALoadOp : Halo_TileOp<"tma_load", [AttrSizedOperandSegments]> {
  let summary = "copy a box of a global tensor into a tile with the TMA engine";

  let description = [{
    Issues one bulk tensor copy that moves the box described by `desc` (whose
    box dimensions must equal the tile shape) starting at `coords` into the
    tile `dst`. Coordinates may be negative or run past the tensor bounds; the
    hardware fills those elements with zeros. The op waits for completion, so
    the tile is ready for every thread of the program when it returns.

    `desc` points to a `CUtensorMap` in global memory.

    Without `phase`, `barrier` is private to this op: it is initialized,
    used once and invalidated. With `phase`, `barrier` must already be
    initialized with an arrival count of one, and the op waits for that
    phase parity, so a loop can reuse one barrier by alternating phases.
  }];

  let arguments = (ins
    Arg<TT_Ptr, "", [MemRead<GlobalMemory>]>:$desc,
    Arg<TTG_MemDescType, "", GenericSharedWrite>:$dst,
    Arg<TTG_MemDescType, "", BarrierSharedReadWrite>:$barrier,
    Variadic<I32>:$coords,
    Optional<I32>:$dstOffset,
    Optional<I32>:$phase,
    DenseI64ArrayAttr:$shape,
    DenseI64ArrayAttr:$pitches
  );

  let assemblyFormat = [{
    $desc `,` $dst (`+` $dstOffset^)? `[` $coords `]` `barrier` $barrier
    (`phase` $phase^)?
    attr-dict `:` qualified(type($desc)) `,` qualified(type($barrier))
    `->` qualified(type($dst))
  }];

  let extraClassDeclaration = tileClassDecl;
  let hasVerifier = 1;
}

def Halo_WindowOp : Halo_TileOp<"window", [AttrSizedOperandSegments]> {
  let summary = "read a strided window of a tile into registers";

  let description = [{
    Reads the window of logical shape `window` whose first element sits at
    `offsets` inside the tile, stepping `strides` elements per window index:

      result[w] = tile[offsets + w * strides]

    Offsets may be dynamic and need not be aligned to anything; this is what
    lets one tile serve every tap of a stencil. When `other` is present,
    window elements that fall outside the tile's logical shape read as
    `other`; otherwise the caller guarantees the window is in bounds.

    The result is the window in row-major order, reshaped to the result type,
    so a `[TH, TW, C]` window can be returned directly as the `[TH*TW, C]`
    im2col operand of a matrix multiply. The result may use any distributed
    layout, including dot-operand layouts.
  }];

  let arguments = (ins
    Arg<TTG_MemDescType, "", GenericSharedRead>:$src,
    Variadic<I32>:$offsets,
    Optional<I32>:$srcOffset,
    DenseI64ArrayAttr:$shape,
    DenseI64ArrayAttr:$pitches,
    DenseI64ArrayAttr:$window,
    DenseI64ArrayAttr:$strides,
    OptionalAttr<TypedAttrInterface>:$other
  );

  let results = (outs TT_Tensor:$result);

  let assemblyFormat = [{
    $src (`+` $srcOffset^)? `[` $offsets `]` attr-dict
    `:` qualified(type($src)) `->` type($result)
  }];

  let extraClassDeclaration = tileClassDecl;
  let hasVerifier = 1;
}

def Halo_StoreOp : Halo_TileOp<"store", [AttrSizedOperandSegments]> {
  let summary = "write a register tensor into a tile";

  let description = [{
    Writes `value` into the tile so that `tile[offsets + i] = value[i]`.
    With `masked`, elements that fall outside the tile's logical shape are
    dropped; otherwise the caller guarantees the store is in bounds.
  }];

  let arguments = (ins
    TT_Tensor:$value,
    Arg<TTG_MemDescType, "", GenericSharedWrite>:$dst,
    Variadic<I32>:$offsets,
    Optional<I32>:$dstOffset,
    DenseI64ArrayAttr:$shape,
    DenseI64ArrayAttr:$pitches,
    UnitAttr:$masked
  );

  let assemblyFormat = [{
    $value `,` $dst (`+` $dstOffset^)? `[` $offsets `]` attr-dict
    `:` type($value) `->` qualified(type($dst))
  }];

  let extraClassDeclaration = tileClassDecl;
  let hasVerifier = 1;
}

def Halo_LoadSmemOp : Halo_Op<"load_smem", [Pure]> {
  let summary = "read a sub-tile of a tensor through shared memory";

  let description = [{
    Source-level form of `tl.load_smem(src, offsets, shape)`:

      result[i] = src[offsets + i]    (0 where offsets + i is out of bounds)

    `halo-materialize-smem` writes `src` to shared memory once with
    `ttg.local_alloc` (however many `load_smem` ops read it) and, as in Goel
    et al. (HiPCW 2025), rewrites this op into `ttg.memdesc_subslice` +
    `ttg.local_load`. Offsets may split any number of dimensions and need not
    be aligned. Offsets that are not constants, or that run past `src`, cannot
    be a subview; those reads become a bounds-checked `halo.window` instead,
    unless `strict` is set, which makes that a compile error. Either way the
    pass emits a remark saying how the read was lowered and why.
  }];

  let arguments = (ins TT_Tensor:$src, Variadic<I32>:$offsets, UnitAttr:$strict);
  let results = (outs TT_Tensor:$result);

  let assemblyFormat = [{
    $src `[` $offsets `]` attr-dict `:` type($src) `->` type($result)
  }];

  let hasVerifier = 1;
}

#endif // HALO_OPS
