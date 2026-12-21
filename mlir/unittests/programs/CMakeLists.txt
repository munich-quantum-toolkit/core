# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

add_library(MLIRQASMPrograms qasm_programs.cpp)
target_sources(
  MLIRQASMPrograms
  PUBLIC
  FILE_SET HEADERS
    BASE_DIRS ${CMAKE_CURRENT_SOURCE_DIR}
    FILES qasm_programs.h)
mqt_mlir_target_use_project_options(MLIRQASMPrograms)

add_library(MLIRQCPrograms qc_programs.cpp)
target_link_libraries(MLIRQCPrograms PUBLIC MLIRQCProgramBuilder)
target_sources(
  MLIRQCPrograms
  PUBLIC
  FILE_SET HEADERS
    BASE_DIRS ${CMAKE_CURRENT_SOURCE_DIR}
    FILES qc_programs.h)
mqt_mlir_target_use_project_options(MLIRQCPrograms)

# Builds QCO test programs directly in value semantics.
add_library(MLIRQCOProgramBuilder QCOProgramBuilder.cpp)
target_link_libraries(
  MLIRQCOProgramBuilder
  PUBLIC MLIRArithDialect
         MLIRCBitDialect
         MLIRFuncDialect
         MLIRMQTDialect
         MLIRSCFDialect
         MLIRQCODialect
         MLIRQTensorDialect
  PRIVATE MLIRMQTUtils MLIRQCOUtils)
target_sources(
  MLIRQCOProgramBuilder
  PUBLIC
  FILE_SET HEADERS
    BASE_DIRS ${CMAKE_CURRENT_SOURCE_DIR}
    FILES QCOProgramBuilder.h)
mqt_mlir_target_use_project_options(MLIRQCOProgramBuilder)

add_library(MLIRQCOPrograms qco_programs.cpp)
target_link_libraries(MLIRQCOPrograms PUBLIC MLIRQCOProgramBuilder)
target_sources(
  MLIRQCOPrograms
  PUBLIC
  FILE_SET HEADERS
    BASE_DIRS ${CMAKE_CURRENT_SOURCE_DIR}
    FILES qco_programs.h)
mqt_mlir_target_use_project_options(MLIRQCOPrograms)
