#ifndef HALO_DIALECT
#define HALO_DIALECT

include "mlir/IR/OpBase.td"

def Halo_Dialect : Dialect {
  let name = "halo";
  let cppNamespace = "::mlir::triton::halo";
  let description = [{
    Programmer-visible shared-memory tiles for stencil, convolution and
    image-processing kernels.

    A halo tile is a shared-memory buffer with an arbitrary (not necessarily
    power-of-two) logical shape and row pitches. It is filled from global
    memory together with its halo, with hardware-assisted boundary handling,
    and is then read back as many overlapping register windows at arbitrary,
    possibly dynamic, offsets.

    The buffer itself is an ordinary `ttg.local_alloc` of a flat
    `!ttg.memdesc<N x 1 x T>`, so allocation, liveness and barrier insertion
    are handled by the existing TritonGPU infrastructure. The logical shape
    and pitches of the tile travel on every op as attributes.
  }];

  let useStrictPropertiesInAssemblyFormat = 0;

  let dependentDialects = [
    "triton::TritonDialect",
    "triton::gpu::TritonGPUDialect",
  ];
}

#endif // HALO_DIALECT
