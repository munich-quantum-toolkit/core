/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "CoreBridge.h"

#include "gtest/gtest.h"

#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <string_view>
#include <vector>

namespace mqt::test::cudaq {

constexpr size_t SHOTS = 4;

namespace {

/// Results copied from the borrowed readout of each program.
struct Received {
  std::vector<std::map<std::string, size_t>> counts;
  std::vector<std::vector<std::string>> sequences;
  std::string error;
  /// Stop collection after this many programs.
  size_t limit = SIZE_MAX;
};

} // namespace

static int receive(void* context, size_t program,
                   const MQT_CUDAQ_Readout* readout, const char* error) {
  auto& received = *static_cast<Received*>(context);
  if (readout == nullptr) {
    received.error = error;
    return 0;
  }
  EXPECT_EQ(program, received.counts.size());
  auto& counts = received.counts.emplace_back();
  std::vector<std::string> outcomes;
  for (size_t i = 0; i < readout->outcomeCount; ++i) {
    const auto [bits, count] = readout->getOutcome(readout->outcomes, i);
    counts[bits] += count;
    outcomes.emplace_back(bits);
  }
  auto& sequence = received.sequences.emplace_back();
  for (size_t i = 0; i < readout->orderSize; ++i) {
    sequence.push_back(outcomes.at(readout->order[i]));
  }
  return received.counts.size() < received.limit ? 1 : 0;
}

/// Excite one of two qubits and measure both.
static std::string kernel(size_t excited) {
  return R"mlir(
func.func @kernel() attributes {"cudaq-entrypoint"} {
  %q = "quake.alloca"() : () -> !quake.veq<2>
  %target = "quake.extract_ref"(%q) <{rawIndex = )mlir" +
         std::to_string(excited) +
         R"mlir( : i64}> : (!quake.veq<2>) -> !quake.ref
  "quake.x"(%target) <{operandSegmentSizes = array<i32: 0, 0, 1>}> : (!quake.ref) -> ()
  %m = "quake.mz"(%q) : (!quake.veq<2>) -> !cc.sequence<!cc.measure_handle>
  return
}
)mlir";
}

static Received execute(const std::vector<std::string>& sources,
                        const char* format = "auto", size_t limit = SIZE_MAX) {
  std::vector<MQT_CUDAQ_Buffer> programs;
  programs.reserve(sources.size());
  for (const auto& source : sources) {
    programs.push_back({.data = source.data(), .size = source.size()});
  }
  const MQT_CUDAQ_Request request{
      .manifests = {},
      .device = "mqt.ddsim.default",
      .format = format,
      .custom = {},
      .programs = programs.data(),
      .programCount = programs.size(),
      .shots = SHOTS,
  };
  Received received{.limit = limit};
  executeMQTCUDAQRequestV1(&request, &received, receive);
  return received;
}

TEST(CUDAQBridge, ReturnsEachProgramInRequestOrder) {
  const std::vector sources{kernel(0), kernel(1)};
  const auto received = execute(sources);
  EXPECT_EQ(received.error, "");
  // CUDA-Q places the first allocated qubit on the left.
  const std::vector<std::map<std::string, size_t>> counts{
      {{"10", SHOTS}},
      {{"01", SHOTS}},
  };
  EXPECT_EQ(received.counts, counts);
  const std::vector<std::vector<std::string>> sequences{
      std::vector<std::string>(SHOTS, "10"),
      std::vector<std::string>(SHOTS, "01"),
  };
  EXPECT_EQ(received.sequences, sequences);

  // A receiver that returns zero gets no further results.
  const auto first = execute(sources, "qir-base-string", 1);
  EXPECT_EQ(first.error, "");
  EXPECT_EQ(first.counts, std::vector{counts.front()});
}

TEST(CUDAQBridge, ReportsFailuresThroughTheReceiver) {
  const auto unknown = execute({kernel(0)}, "qasm");
  EXPECT_TRUE(unknown.counts.empty());
  EXPECT_NE(unknown.error.find("Unsupported QDMI program format"),
            std::string::npos);

  // DDSIM does not execute IQM JSON.
  const auto unsupported = execute({kernel(0)}, "iqm-json");
  EXPECT_TRUE(unsupported.counts.empty());
  EXPECT_NE(unsupported.error.find("does not support the requested"),
            std::string::npos);

  auto source = kernel(0);
  constexpr std::string_view gate = "quake.x";
  source.replace(source.find(gate), gate.size(), "quake.sx");
  const auto import = execute({kernel(1), source});
  EXPECT_TRUE(import.counts.empty());
  EXPECT_NE(import.error.find("unsupported Quake gate"), std::string::npos);
}

} // namespace mqt::test::cudaq
