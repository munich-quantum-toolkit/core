# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

add_mlir_library(
  MLIRQCQIRTranslation
  EXCLUDE_FROM_LIBMLIR
  TranslateQIRToQC.cpp
  LINK_COMPONENTS
  Analysis
  Core
  IRReader
  LINK_LIBS
  PUBLIC
  MLIRIR
  PRIVATE
  LLVMSupport
  MLIRArithDialect
  MLIRControlFlowDialect
  MLIRMathDialect
  MLIRSCFDialect
  MLIRQCProgramBuilder
  MLIRQCTranslationSupport)

mqt_mlir_target_use_project_options(MLIRQCQIRTranslation)

target_sources(
  MLIRQCQIRTranslation
  PUBLIC
  FILE_SET HEADERS
    BASE_DIRS ${MQT_MLIR_SOURCE_INCLUDE_DIR}
    FILES ${MQT_MLIR_SOURCE_INCLUDE_DIR}/mqt/Target/QIR/TranslateQIRToQC.h)
