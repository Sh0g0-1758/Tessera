add_triton_library(HaloTransforms
  AssignVectorWidth.cpp
  FoldWindowLayouts.cpp

  DEPENDS
  HaloTransformsIncGen

  LINK_LIBS PUBLIC
  HaloIR
  TritonIR
  TritonGPUIR
  TritonAnalysis
  MLIRTransformUtils
)
