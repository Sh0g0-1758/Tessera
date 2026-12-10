#ifndef TRITON_DIALECT_HALO_TRANSFORMS_PASSES_H_
#define TRITON_DIALECT_HALO_TRANSFORMS_PASSES_H_

#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"
#include "triton/Dialect/Halo/IR/Dialect.h"

namespace mlir::triton::halo {

#define GEN_PASS_DECL
#define GEN_PASS_REGISTRATION
#include "triton/Dialect/Halo/Transforms/Passes.h.inc"

} // namespace mlir::triton::halo

#endif // TRITON_DIALECT_HALO_TRANSFORMS_PASSES_H_
