# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

# The bridge exists only on platforms with CUDA-Q. On Linux, Clang cannot link
# it with a sanitizer because the bridge rejects undefined symbols.
get_target_property(link_options MQT::ProjectOptions INTERFACE_LINK_OPTIONS)
if(
  NOT TARGET cudaq-mqt-qdmi-private OR
  (CMAKE_CXX_COMPILER_ID MATCHES "Clang"
       AND NOT APPLE
       AND "${link_options} ${CMAKE_CXX_FLAGS}" MATCHES "-fsanitize"))
  return()
endif()

# Call the shared library through its C interface, like the CUDA-Q target that
# loads it. The bridge finds the QDMI driver, the DDSIM device and its worker
# next to itself in the MQT Core binary directory.
target_sources(mqt-core-mlir-unittests-compiler PRIVATE test_core_bridge.cpp)
target_include_directories(
  mqt-core-mlir-unittests-compiler
  PRIVATE ${PROJECT_SOURCE_DIR}/mlir/lib/Runtime/CUDAQ)
target_link_libraries(mqt-core-mlir-unittests-compiler PRIVATE cudaq-mqt-qdmi-private)
