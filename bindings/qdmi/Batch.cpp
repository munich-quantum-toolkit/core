/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "qdmi/QDMI.hpp"

#include "Result.hpp"

#include "nanobind/nanobind.h"
#include "nanobind/stl/optional.h"    // NOLINT(misc-include-cleaner)
#include "nanobind/stl/string.h"      // NOLINT(misc-include-cleaner)
#include "nanobind/stl/string_view.h" // NOLINT(misc-include-cleaner)
#include "nanobind/stl/vector.h"      // NOLINT(misc-include-cleaner)

#include "llvm/Support/Error.h"

#include <atomic>
#include <cstddef>
#include <exception>
#include <optional>
#include <stdexcept>
#include <system_error>
#include <utility>
#include <vector>

namespace mqt::bindings {
namespace nb = nanobind;
namespace {
using qdmi::Batch;

// A provider can report INVALIDARGUMENT after accepting a program list.
// Only local validation errors indicate an invalid selection by the caller.
void checkBatch(llvm::Error error) {
  if (!error) {
    return;
  }
  std::error_code code;
  llvm::visitErrors(error, [&](const llvm::ErrorInfoBase& info) {
    code = info.convertToErrorCode();
  });
  if (code == std::make_error_code(std::errc::invalid_argument)) {
    raiseError(std::move(error));
  }
  throw std::runtime_error(llvm::toString(std::move(error)));
}

// The device calls run without the GIL. Only SDK result conversion needs
// Python. Never unwind a Python exception through the native job workers.
void collect(Batch& batch, nb::callable read, size_t workers, bool complete) {
  const auto parent = nb::find(&batch);
  std::exception_ptr exception;
  std::atomic_flag interrupted;
  const auto decode = [&](size_t index, const qdmi::Job& job,
                          size_t program) -> llvm::Error {
    const nb::gil_scoped_acquire acquire;
    if (interrupted.test()) {
      return llvm::createStringError("Collection interrupted");
    }
    try {
      if (nb::cast<bool>(read(
              index, nb::cast(&job, nb::rv_policy::reference_internal, parent),
              program))) {
        return llvm::Error::success();
      }
    } catch (...) {
      if (!interrupted.test_and_set()) {
        exception = std::current_exception();
      }
      return llvm::createStringError(std::errc::operation_canceled,
                                     "Collection interrupted");
    }
    return llvm::createStringError("Failed to decode a QDMI result");
  };
  auto error = [&] {
    const nb::gil_scoped_release release;
    return complete ? batch.collect(decode, workers)
                    : batch.collectAvailable(decode, workers);
  }();
  if (exception) {
    consumeFailure(std::move(error));
    std::rethrow_exception(exception);
  }
  checkBatch(std::move(error));
}
} // namespace

// NOLINTNEXTLINE(misc-use-internal-linkage): module entry point.
void registerQDMIBatch(const nb::module_& module) {
  using namespace nb::literals;
  nb::class_<Batch::Failure>(module, "JobFailure",
                             "A provider error for one attempt.")
      .def_ro("stage", &Batch::Failure::stage, "Operation that failed.")
      .def_ro("message", &Batch::Failure::message, "Native error description.");
  nb::class_<Batch::Attempt>(module, "JobAttempt",
                             "One attempt to execute a batch input.")
      .def_ro("job_index", &Batch::Attempt::jobIndex,
              "Accepted job index, or None for a local result or uncertain "
              "admission.")
      .def_ro("program_index", &Batch::Attempt::program,
              "Position within the job.")
      .def_ro("program_count", &Batch::Attempt::programCount,
              "Number of programs in the submission.")
      .def_ro("status", &Batch::Attempt::status,
              "Individual program status, if known.")
      .def_ro("job_status", &Batch::Attempt::jobStatus,
              "Aggregate job status, if known.")
      .def_ro("failures", &Batch::Attempt::failures,
              "Provider errors in order.");
  nb::class_<Batch>(module, "Batch",
                    "Native QDMI jobs prepared by an execution context.")
      .def(
          "submit",
          [](Batch& batch, const std::optional<std::vector<size_t>>& indices) {
            checkBatch(indices ? batch.submit(*indices) : batch.submit());
          },
          "indices"_a = nb::none(), nb::call_guard<nb::gil_scoped_release>(),
          "Submit selected inputs or all untouched inputs.")
      .def(
          "resubmit",
          [](Batch& batch, const std::vector<size_t>& indices, bool unknown) {
            checkBatch(batch.resubmit(indices, unknown));
          },
          "indices"_a, nb::kw_only(), "allow_unknown"_a = false,
          nb::call_guard<nb::gil_scoped_release>(),
          "Replace failed or cancelled inputs. Replacing unknown outcomes may "
          "duplicate work.")
      .def("check", bindResult(&Batch::check),
           nb::call_guard<nb::gil_scoped_release>(),
           "Return the aggregate job status or None for an uncertain "
           "submission. "
           "Inspect attempts(index) for individual program statuses.")
      .def("wait", bindResult(&Batch::wait), "max_workers"_a = 1,
           nb::call_guard<nb::gil_scoped_release>(),
           "Wait for successful execution, retrying confirmed failures.")
      .def("collect", &collect, "read"_a, "max_workers"_a = 1, nb::kw_only(),
           "complete"_a = true,
           nb::sig("def collect(self, read: collections.abc.Callable[[int, "
                   "mqt.core.qdmi.Job, int], bool], max_workers: int = 1, *, "
                   "complete: bool = True) -> None"),
           R"doc(Wait and decode each successful program once.

Args:
    read: Receives the input index, job and program index. Return True on success.
    max_workers: Maximum number of jobs collected concurrently.
    complete: Retry confirmed failures and report missing results.
)doc")
      .def(
          "cancel",
          [](Batch& batch) { return !consumeFailure(batch.cancel()); },
          nb::call_guard<nb::gil_scoped_release>(),
          "Disable retries and request cancellation of all unfinished jobs.")
      .def("__len__", &Batch::size)
      .def_prop_ro("num_jobs", &Batch::numJobs,
                   "Number of accepted jobs including retries.")
      .def("job", &Batch::job, "job_index"_a, nb::rv_policy::reference_internal,
           "Return an accepted job in submission order.")
      .def(
          "inputs",
          [](const Batch& batch, size_t index) {
            const auto inputs = batch.inputs(index);
            return std::vector<size_t>(inputs.begin(), inputs.end());
          },
          "job_index"_a, "Input indices of one accepted job in program order.")
      .def("retries", &Batch::retries, "index"_a,
           "Automatic replacements of this input.")
      .def(
          "attempts",
          [](const Batch& batch, size_t index) {
            nb::typed<nb::list, Batch::Attempt> snapshots;
            for (auto& attempt : batch.attempts(index)) {
              snapshots.append(std::move(attempt));
            }
            return snapshots;
          },
          "index"_a,
          "Return the input's attempt history without contacting the device.");
}
} // namespace mqt::bindings
