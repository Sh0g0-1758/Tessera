add_triton_library(HaloIR
  Dialect.cpp

  DEPENDS
  HaloTableGen

  LINK_LIBS PUBLIC
  TritonIR
  TritonGPUIR
)
