# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

add_mlir_library(
  MLIRZXVerification
  EXCLUDE_FROM_LIBMLIR
  Verification.cpp
  LINK_LIBS
  PUBLIC
  MLIRFuncDialect
  MLIRZXDialect
  PRIVATE
  MLIRIR
  MLIRQCOToZX
  MLIRZXTransforms)

mqt_mlir_target_use_project_options(MLIRZXVerification)

target_sources(
  MLIRZXVerification
  PUBLIC
  FILE_SET HEADERS
    BASE_DIRS ${MQT_MLIR_SOURCE_INCLUDE_DIR}
    FILES ${MQT_MLIR_SOURCE_INCLUDE_DIR}/mqt/Dialect/ZX/Verification/Verification.h)
