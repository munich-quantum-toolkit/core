# Copyright (c) 2023 - 2027 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2027 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

file(GLOB CONVERSION_SOURCES *.cpp)

add_mlir_conversion_library(
  MLIRJeffToQCO
  EXCLUDE_FROM_LIBMLIR
  ${CONVERSION_SOURCES}
  DEPENDS
  JeffToQCOIncGen
  LINK_LIBS
  MLIRJeff
  MLIRJeffTranslation
  MLIRJeffToNative
  MLIRControlFlowInterfaces
  MLIRFuncTransforms
  MLIRMemRefDialect
  MLIRBufferizationDialect
  MLIRCBitDialect
  MLIRMQTDialect
  MLIRQCODialect
  MLIRQCOTransforms
  MLIRTransforms)

mqt_mlir_target_use_project_options(MLIRJeffToQCO)
