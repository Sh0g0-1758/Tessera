add_triton_library(HaloTransforms
  AssignVectorWidth.cpp
  FixedOrderReduce.cpp
  FoldWindowLayouts.cpp
  MaterializeSmem.cpp

  DEPENDS
  HaloTransformsIncGen

  LINK_LIBS PUBLIC
  HaloIR
  TritonIR
  TritonGPUIR
  TritonAnalysis
  MLIRTransformUtils
)
