# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

add_mlir_dialect_library(
  MLIRZXDialect
  EXCLUDE_FROM_LIBMLIR
  Phase.cpp
  ZXOps.cpp
  ADDITIONAL_HEADER_DIRS
  ${MQT_MLIR_SOURCE_INCLUDE_DIR}/mqt/Dialect/ZX
  DEPENDS
  MLIRZXOpsIncGen
  LINK_LIBS
  PRIVATE
  MLIRDialectUtils
  MLIRIR)

mqt_mlir_target_use_project_options(MLIRZXDialect)

file(GLOB_RECURSE IR_HEADERS_SOURCE "${MQT_MLIR_SOURCE_INCLUDE_DIR}/mqt/Dialect/ZX/IR/*.h")

target_sources(
  MLIRZXDialect
  PUBLIC
  FILE_SET HEADERS
    BASE_DIRS ${MQT_MLIR_SOURCE_INCLUDE_DIR} ${MQT_MLIR_BUILD_INCLUDE_DIR}
    FILES ${IR_HEADERS_SOURCE})
