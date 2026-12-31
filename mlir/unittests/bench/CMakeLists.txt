# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

add_executable(
  mqt-core-mlir-unittests-benchmark
  test_benchmark_generate.cpp
  test_benchmark_generate_block_encoding.cpp
  test_benchmark_generate_bv.cpp
  test_benchmark_generate_dj.cpp
  test_benchmark_generate_fan_out.cpp
  test_benchmark_generate_ghz.cpp
  test_benchmark_generate_grover.cpp
  test_benchmark_generate_grover_weak_measurement.cpp
  test_benchmark_generate_hopping.cpp
  test_benchmark_generate_logical_state_preparation.cpp
  test_benchmark_generate_magic_state_distillation.cpp
  test_benchmark_generate_max_cut.cpp
  test_benchmark_generate_mbqc.cpp
  test_benchmark_generate_modular_multiplier.cpp
  test_benchmark_generate_multiplexer.cpp
  test_benchmark_generate_qae.cpp
  test_benchmark_generate_qaoa.cpp
  test_benchmark_generate_qft.cpp
  test_benchmark_generate_qft_adder.cpp
  test_benchmark_generate_qpe.cpp
  test_benchmark_generate_repeat_until_success.cpp
  test_benchmark_generate_ripple_carry_adder.cpp
  test_benchmark_generate_routing.cpp
  test_benchmark_generate_shor.cpp
  test_benchmark_generate_simon.cpp
  test_benchmark_generate_syndrome_measurement_and_correction.cpp
  test_benchmark_generate_teleportation.cpp
  test_benchmark_generate_toffoli_heavy.cpp
  test_benchmark_generate_vqe.cpp
  test_benchmark_generate_vqe_ansatz.cpp
  test_benchmark_generate_w_state.cpp
  test_benchmark_generate_xas.cpp)

target_link_libraries(
  mqt-core-mlir-unittests-benchmark
  PRIVATE
    MQTCoreTestSupport GTest::gtest_main MQT::CoreBenchGenerate MLIRQCODDFunctionality
    MQT::CoreQIRJIT MQT::CoreQIRRuntime)

target_include_directories(
  mqt-core-mlir-unittests-benchmark
  PRIVATE ${PROJECT_SOURCE_DIR}/mlir/bench/programs ${PROJECT_SOURCE_DIR}/mlir/lib/Dialect/QCO/Utils
)

mqt_mlir_configure_unittest_target(mqt-core-mlir-unittests-benchmark REQUIRES_EH SHARDS 4)

add_test(
  NAME mqt-core-mlir-benchmark-cli
  COMMAND
    ${CMAKE_COMMAND} "-DCLI=$<TARGET_FILE:mqt-core>"
    "-DOUTPUT_DIR=${CMAKE_CURRENT_BINARY_DIR}/cli-output-$<CONFIG>" -P
    "${CMAKE_CURRENT_SOURCE_DIR}/test_benchmark_cli.cmake")
set_tests_properties(mqt-core-mlir-benchmark-cli PROPERTIES LABELS mqt-mlir-unittests)
