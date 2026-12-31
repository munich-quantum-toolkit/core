# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

add_mlir_conversion_library(
  MLIRQCOToZX
  EXCLUDE_FROM_LIBMLIR
  QCOToZX.cpp
  LINK_LIBS
  PUBLIC
  MLIRFuncDialect
  MLIRZXDialect
  PRIVATE
  MLIRArithDialect
  MLIRCallInterfaces
  MLIRCBitDialect
  MLIRDialectUtils
  MLIRMathDialect
  MLIRSCFDialect
  MLIRTensorDialect
  MLIRMQTDialect
  MLIRMQTUtils
  MLIRQCODialect
  MLIRQCOUtils
  MLIRQTensorDialect
  MLIRIR)

mqt_mlir_target_use_project_options(MLIRQCOToZX)

target_sources(
  MLIRQCOToZX
  PUBLIC
  FILE_SET HEADERS
    BASE_DIRS ${MQT_MLIR_SOURCE_INCLUDE_DIR}
    FILES ${MQT_MLIR_SOURCE_INCLUDE_DIR}/mqt/Conversion/QCOToZX/QCOToZX.h)
