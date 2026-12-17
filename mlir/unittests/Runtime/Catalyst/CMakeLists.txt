# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

# The compiler tests already link the pipeline and the QDMI adapter and stage
# the DDSIM device, so these tests need no executable of their own.
target_sources(
  mqt-core-mlir-unittests-compiler
  PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/test_qdmi_device.cpp)
target_link_libraries(mqt-core-mlir-unittests-compiler PRIVATE MQTCompilerCatalystAdapter)
# Catalyst's device headers declare global names such as `Result` and
# `Identity`; keep them out of the compiler tests' unity batches.
set_source_files_properties(
  ${CMAKE_CURRENT_SOURCE_DIR}/test_qdmi_device.cpp
  TARGET_DIRECTORY mqt-core-mlir-unittests-compiler
  PROPERTIES SKIP_UNITY_BUILD_INCLUSION ON)
