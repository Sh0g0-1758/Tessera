set(MLIR_BINARY_DIR ${CMAKE_BINARY_DIR})

set(LLVM_TARGET_DEFINITIONS HaloOps.td)
mlir_tablegen(Ops.h.inc -gen-op-decls)
mlir_tablegen(Ops.cpp.inc -gen-op-defs)
mlir_tablegen(OpsEnums.h.inc -gen-enum-decls)
mlir_tablegen(OpsEnums.cpp.inc -gen-enum-defs)
add_mlir_doc(HaloOps HaloOps dialects/ -gen-op-doc -dialect=halo)

set(LLVM_TARGET_DEFINITIONS HaloDialect.td)
mlir_tablegen(Dialect.h.inc -gen-dialect-decls -dialect=halo)
mlir_tablegen(Dialect.cpp.inc -gen-dialect-defs -dialect=halo)
add_mlir_doc(HaloDialect HaloDialect dialects/ -gen-dialect-doc -dialect=halo)

add_public_tablegen_target(HaloTableGen)
