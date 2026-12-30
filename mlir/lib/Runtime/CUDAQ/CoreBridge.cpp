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

#include "mqt/Compiler/Programs.h"
#include "mqt/Compiler/QDMIAdapter.h"
#include "qdmi/QDMI.hpp"
#include "qdmi/common/Common.hpp"

#include "Checks.h"
#include "QDMIReadout.h"

#include "qdmi/constants.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/ScopeExit.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/ADT/StringSwitch.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/raw_ostream.h"

#include <exception>
#include <mutex>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>

using mqt::runtime::unwrap;

static std::optional<QDMI_Program_Format> selectFormat(llvm::StringRef format) {
  if (format.empty() || format == "auto") {
    return std::nullopt;
  }
  auto selected =
      llvm::StringSwitch<std::optional<QDMI_Program_Format>>(format)
          .Case("qasm2", QDMI_PROGRAM_FORMAT_QASM2)
          .Case("qasm3", QDMI_PROGRAM_FORMAT_QASM3)
          .Case("iqm-json", QDMI_PROGRAM_FORMAT_IQMJSON)
          .Case("qir-base-string", QDMI_PROGRAM_FORMAT_QIRBASESTRING)
          .Case("qir-base-module", QDMI_PROGRAM_FORMAT_QIRBASEMODULE)
          .Case("qir-adaptive-string", QDMI_PROGRAM_FORMAT_QIRADAPTIVESTRING)
          .Case("qir-adaptive-module", QDMI_PROGRAM_FORMAT_QIRADAPTIVEMODULE)
          .Default(std::nullopt);
  if (!selected) {
    throw std::runtime_error("Unsupported QDMI program format: " +
                             format.str());
  }
  return selected;
}

void executeMQTCUDAQRequestV1(const MQT_CUDAQ_Request* input, void* context,
                              MQT_CUDAQ_Receiver receive) try {
  const auto& request = *input;
  const auto selected = selectFormat(request.format);
  // The driver freezes its catalogue on the first lookup.
  static std::once_flag discover;
  std::call_once(discover, [&] {
    llvm::StringRef files(request.manifests.data, request.manifests.size);
    while (!files.empty()) {
      const auto [file, rest] = files.split('\0');
      if (auto error = qdmi::builtin_driver::addManifest(file.str())) {
        llvm::logAllUnhandledErrors(std::move(error), llvm::errs(),
                                    "Skipping QDMI manifest: ");
      }
      files = rest;
    }
  });
  const auto device = unwrap(qdmi::builtin_driver::openDevice(request.device));
  const auto target =
      unwrap(mlir::targetEnvironmentFromDevice(device, selected));
  llvm::SmallVector<mlir::CompiledProgram, 1> compiled;
  llvm::SmallVector<const mlir::CompiledProgram*, 1> programs;
  const auto count = request.programCount;
  compiled.reserve(count);
  programs.reserve(count);
  auto inputs = llvm::ArrayRef(request.programs, count);
  const auto load =
      [&]() -> llvm::Expected<std::optional<mlir::CompilerInput>> {
    if (inputs.empty()) {
      return std::nullopt;
    }
    const auto source = inputs.consume_front();
    auto program = mlir::QCProgram::fromQuakeString({source.data, source.size});
    if (!program) {
      return program.takeError();
    }
    return std::move(*program);
  };
  const auto collect = [&](mlir::CompiledProgram program) -> llvm::Error {
    if (!program.resultWidth()) {
      return llvm::createStringError(
          "CUDA-Q kernels require binary QDMI results.");
    }
    programs.push_back(&compiled.emplace_back(std::move(program)));
    return llvm::Error::success();
  };
  if (auto error = mlir::CompiledProgram::compileEach(load, target, collect)) {
    throw std::runtime_error(llvm::toString(std::move(error)));
  }

  qdmi::JobParameters parameters{.shots = request.shots};
  const std::span settings(request.custom);
  for (size_t i = 0; i < settings.size(); ++i) {
    const auto [data, size] = settings[i];
    if (data != nullptr) {
      parameters.custom[i] = std::string(data, size);
    }
  }

  llvm::SmallVector<qdmi::Job, 1> jobs;
  size_t finishedJobs = 0;
  llvm::scope_exit cancelUnfinished([&] {
    for (const auto& job : llvm::ArrayRef(jobs).drop_front(finishedJobs)) {
      try {
        llvm::consumeError(job.cancel());
      } catch (...) { // NOLINT(bugprone-empty-catch)
        // Keep the original execution failure during best-effort rollback.
      }
    }
  });
  // A provider can decline a batch and still accept its programs one by one.
  if (auto batch = unwrap(
          mlir::trySubmitPrograms(device, programs, parameters, &target))) {
    jobs.push_back(std::move(*batch));
  } else {
    jobs.reserve(count);
    for (const auto* program : programs) {
      jobs.push_back(
          unwrap(mlir::submitProgram(device, *program, parameters, &target)));
    }
  }

  const auto programsPerJob = jobs.size() == 1 ? count : 1;
  size_t output = 0;
  for (const auto& job : jobs) {
    if (!unwrap(job.wait())) {
      throw std::runtime_error("QDMI job did not finish.");
    }
    ++finishedJobs;
    if (unwrap(job.check()) != QDMI_JOB_STATUS_DONE) {
      throw std::runtime_error("QDMI job did not complete successfully.");
    }
    for (size_t j = 0; j < programsPerJob; ++j, ++output) {
      const auto& program = compiled[output];
      const auto result =
          mqt::runtime::readout(job, *program.resultWidth(), request.shots, j,
                                program.resultLayout(), true);
      const MQT_CUDAQ_Readout readout{
          .outcomes = &result,
          .outcomeCount = result.outcomes.size(),
          .getOutcome =
              [](const void* outcomes, size_t index) {
                const auto& [bits, count] =
                    static_cast<const mqt::runtime::Readout*>(outcomes)
                        ->outcomes[index];
                return MQT_CUDAQ_Outcome{
                    .bits = bits.c_str(),
                    .count = count,
                };
              },
          .order = result.order.data(),
          .orderSize = result.order.size(),
      };
      if (receive(context, output, &readout, nullptr) == 0) {
        return;
      }
    }
  }
} catch (const std::exception& error) {
  receive(context, 0, nullptr, error.what());
} catch (...) {
  receive(context, 0, nullptr, "Unknown MQT Core execution error.");
}
