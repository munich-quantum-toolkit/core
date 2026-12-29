# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

add_library(
  MQTBenchmarkPrograms
  STATIC
    BV.cpp
    Bitstring.cpp
    BlockEncoding.cpp
    CXBenchmarkData.cpp
    CircuitUtils.cpp
    DJ.cpp
    FanOut.cpp
    GHZ.cpp
    Grover.cpp
    GroverUtils.cpp
    GroverWeakMeasurement.cpp
    Hopping.cpp
    LogicalStatePreparation.cpp
    MBQC.cpp
    MagicStateDistillation.cpp
    MaxCut.cpp
    ModularArithmetic.cpp
    ModularMultiplier.cpp
    Multiplexer.cpp
    QAE.cpp
    QAOA.cpp
    QFT.cpp
    QFTAdder.cpp
    QFTUtils.cpp
    QPE.cpp
    QPEUtils.cpp
    RepeatUntilSuccess.cpp
    RippleCarryAdder.cpp
    Routing.cpp
    Shor.cpp
    Simon.cpp
    SyndromeMeasurementAndCorrection.cpp
    Teleportation.cpp
    ToffoliHeavy.cpp
    VQE.cpp
    VQEAnsatz.cpp
    VQEUtils.cpp
    WState.cpp
    XAS.cpp)
target_link_libraries(
  MQTBenchmarkPrograms
  PUBLIC MQT::CoreBench MLIRQCProgramBuilder
  PRIVATE
    MQTCompilerTarget MLIRArithDialect MLIRBufferizationDialect MLIRMathDialect MLIRMemRefDialect
    MLIRTensorDialect)
mqt_mlir_target_use_project_options(MQTBenchmarkPrograms)
