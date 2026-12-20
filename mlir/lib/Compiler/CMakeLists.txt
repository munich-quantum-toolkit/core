# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

# Build the immutable compiler target model
add_mlir_library(
  MQTCompilerTarget
  EXCLUDE_FROM_LIBMLIR
  PARTIAL_SOURCES_INTENDED
  Target.cpp
  TargetEnvironment.cpp
  ADDITIONAL_HEADER_DIRS
  ${MQT_MLIR_SOURCE_INCLUDE_DIR}/mqt/Compiler
  LINK_LIBS
  PRIVATE
  MLIRQCTranslationSupport
  MLIRJeffTranslation
  PUBLIC
  MLIRIR
  MLIRMQTDialect
  MLIRPass
  MLIRQCODialect)

mqt_mlir_target_use_project_options(MQTCompilerTarget)

target_sources(
  MQTCompilerTarget
  PUBLIC
  FILE_SET HEADERS
    BASE_DIRS ${MQT_MLIR_SOURCE_INCLUDE_DIR}
    FILES ${MQT_MLIR_SOURCE_INCLUDE_DIR}/mqt/Compiler/NativeGates.h
          ${MQT_MLIR_SOURCE_INCLUDE_DIR}/mqt/Compiler/Target.h
          ${MQT_MLIR_SOURCE_INCLUDE_DIR}/mqt/Compiler/TargetEnvironment.h)

# Build the optional QDMI-to-compiler-target adapter
add_mlir_library(
  MQTCompilerQDMIAdapter
  EXCLUDE_FROM_LIBMLIR
  PARTIAL_SOURCES_INTENDED
  QDMIAdapter.cpp
  ADDITIONAL_HEADER_DIRS
  ${MQT_MLIR_SOURCE_INCLUDE_DIR}/mqt/Compiler
  LINK_COMPONENTS
  BinaryFormat
  IRReader
  LINK_LIBS
  PUBLIC
  MQTCompilerTarget
  MQTCompilerPipeline
  MQT::CoreQDMI)

mqt_mlir_target_use_project_options(MQTCompilerQDMIAdapter)

target_sources(
  MQTCompilerQDMIAdapter
  PUBLIC
  FILE_SET HEADERS
    BASE_DIRS ${MQT_MLIR_SOURCE_INCLUDE_DIR}
    FILES ${MQT_MLIR_SOURCE_INCLUDE_DIR}/mqt/Compiler/QDMIAdapter.h)

# Read Cap'n Proto with ordinary C++ exception handling, outside LLVM's build flags.
add_library(MQTCompilerInput OBJECT Programs.cpp)
set_target_properties(MQTCompilerInput PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_link_libraries(
  MQTCompilerInput
  PRIVATE MQT::ProjectOptions MQT::MLIRSupport MLIRJeff MLIRJeffTranslation MLIRQCToQCO)

# Build the compiler program model and OpenQASM-to-QCO path
add_mlir_library(
  MQTCompilerPrograms
  EXCLUDE_FROM_LIBMLIR
  PARTIAL_SOURCES_INTENDED
  $<TARGET_OBJECTS:MQTCompilerInput>
  ProgramInspection.cpp
  ParameterBinding.cpp
  ADDITIONAL_HEADER_DIRS
  ${MQT_MLIR_SOURCE_INCLUDE_DIR}/mqt/Compiler
  LINK_LIBS
  PRIVATE
  MQTCompilerTarget
  PUBLIC
  LLVMSupport
  MLIRArithDialect
  MLIRBuiltinToLLVMIRTranslation
  MLIRCBitDialect
  MLIRControlFlowDialect
  MLIRFuncDialect
  MLIRFuncInlinerExtension
  MLIRIR
  MLIRJeff
  MLIRJeffTranslation
  MLIRLLVMDialect
  MLIRLLVMIRTransforms
  MLIRLLVMToLLVMIRTranslation
  MLIRMathDialect
  MLIRBufferizationDialect
  MLIRMemRefDialect
  MLIRMQTDialect
  MLIRParser
  MLIRPass
  MLIRQCDialect
  MLIRQCProgramBuilder
  MLIRQCTranslationSupport
  MLIRQCOpenQASMTranslation
  MLIRQCQIRTranslation
  MLIRQCQuakeTranslation
  MLIRQCToQCO
  MQT::MLIRSupport
  MLIRQCODialect
  MLIRQCOUtils
  MLIRQTensorDialect
  MLIRZXDialect
  MLIRSCFDialect
  MLIRSupport
  MLIRTensorDialect
  MLIRTransforms)

mqt_mlir_target_use_project_options(MQTCompilerPrograms)

target_sources(
  MQTCompilerPrograms
  PUBLIC
  FILE_SET HEADERS
    BASE_DIRS ${MQT_MLIR_SOURCE_INCLUDE_DIR}
    FILES ${MQT_MLIR_SOURCE_INCLUDE_DIR}/mqt/Compiler/Programs.h)

# Build the compiler pipeline library
add_mlir_library(
  MQTCompilerPipeline
  EXCLUDE_FROM_LIBMLIR
  PARTIAL_SOURCES_INTENDED
  Pipeline.cpp
  QIRExport.cpp
  ResonatorRouting.cpp
  ResonatorScheduler.cpp
  TerminalReadout.cpp
  TargetCompilation.cpp
  ADDITIONAL_HEADER_DIRS
  ${MQT_MLIR_SOURCE_INCLUDE_DIR}/mqt/Compiler
  LINK_LIBS
  PUBLIC
  MLIRPass
  MQTResultReadout
  MLIRTransforms
  MLIRIQMTarget
  MLIRTransformUtils
  MLIRMQTTransforms
  MLIRQCOToQC
  MLIRQCOToJeff
  MLIRQCToQIR
  LLVMBitWriter
  MLIRTargetLLVMIRExport
  MLIRQCOTransforms
  MLIRQCOpenQASMTranslation
  MLIRJeffTranslation
  MLIRJeffToQCO
  MQTCompilerPrograms
  MQTCompilerTarget
  MQTCompilerVerification
  MQT::MLIRSupport)

mqt_mlir_target_use_project_options(MQTCompilerPipeline)

target_sources(
  MQTCompilerPipeline
  PUBLIC
  FILE_SET HEADERS
    BASE_DIRS ${MQT_MLIR_SOURCE_INCLUDE_DIR}
    FILES ${MQT_MLIR_SOURCE_INCLUDE_DIR}/mqt/Compiler/TargetCompilation.h)

# Keep verification's DD linkage separate from the general program model.
add_mlir_library(
  MQTCompilerVerification
  EXCLUDE_FROM_LIBMLIR
  PARTIAL_SOURCES_INTENDED
  Verification.cpp
  LINK_LIBS
  PUBLIC
  MQTCompilerPrograms
  MLIRQCOVerification)
mqt_mlir_target_use_project_options(MQTCompilerVerification)
target_sources(
  MQTCompilerVerification
  PUBLIC
  FILE_SET HEADERS
    BASE_DIRS ${MQT_MLIR_SOURCE_INCLUDE_DIR}
    FILES ${MQT_MLIR_SOURCE_INCLUDE_DIR}/mqt/Compiler/Verification.h)
