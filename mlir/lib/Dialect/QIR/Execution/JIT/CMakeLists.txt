# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

set(TARGET_NAME ${MQT_CORE_TARGET_NAME}-qir-jit)

if(NOT TARGET ${TARGET_NAME})
  # Add internal QIR JIT library
  add_library(${TARGET_NAME} STATIC IRRewriter.cpp Session.cpp)
  add_library(MQT::CoreQIRJIT ALIAS ${TARGET_NAME})

  target_include_directories(
    ${TARGET_NAME}
    PUBLIC $<BUILD_INTERFACE:${MQT_MLIR_SOURCE_INCLUDE_DIR}>)
  set_target_properties(${TARGET_NAME} PROPERTIES POSITION_INDEPENDENT_CODE ON)
  llvm_update_compile_flags(${TARGET_NAME})

  # Build the pass builder with its only caller so LLVM can discard unused pipelines.
  if(MQT_CORE_BUILD_LLVM_PASS_BUILDER AND CMAKE_UNITY_BUILD)
    set(passes_dir "${CMAKE_CURRENT_BINARY_DIR}/Passes")
    function(fetch_pass_source name hash)
      file(
        DOWNLOAD
        "https://raw.githubusercontent.com/llvm/llvm-project/llvmorg-${LLVM_PACKAGE_VERSION}/llvm/lib/Passes/${name}"
        "${passes_dir}/${name}" EXPECTED_HASH "SHA256=${hash}")
    endfunction()
    fetch_pass_source(PassBuilder.cpp
                      927139574b7c7a67fe4de9f2dc66786be9d279acbb65685be0c49b9f01474dcb)
    fetch_pass_source(PassBuilderPipelines.cpp
                      b9c1d966a530d87054513e6dddda3b78115d6e92dec421753df4a07f0c713fa0)
    fetch_pass_source(PassRegistry.def
                      83b622836685b3d6031cb16ed2b0029aa4df145df6f97616ba1d4ae5a591c63d)

    # Treat LLVM sources as system includes, just like the SDK headers.
    target_include_directories(${TARGET_NAME} SYSTEM PRIVATE "${passes_dir}")
    set(passes "${CMAKE_CURRENT_BINARY_DIR}/LLVMPasses.cpp")
    file(
      GENERATE
      OUTPUT "${passes}"
      CONTENT "#include <PassBuilder.cpp>\n#include <PassBuilderPipelines.cpp>\n"
    )
    target_sources(${TARGET_NAME} PRIVATE "${passes}")
  endif()

  # Get the LLVM native target libraries
  llvm_map_components_to_libnames(
    llvm_native_libs
    codegen
    core
    executionengine
    irreader
    native
    orcjit
    passes
    support
    targetparser
    transformutils)

  target_link_libraries(
    ${TARGET_NAME}
    PRIVATE MQT::CoreQIRRuntime MQT::ProjectWarnings MQT::ProjectOptions ${llvm_native_libs})
endif()
