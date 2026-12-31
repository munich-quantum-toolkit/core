/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#pragma once

#include "mqt/Compiler/CompilationOptions.h"
#include "mqt/Compiler/Programs.h"

#include "ProgramAccess.h"

#include "mlir/IR/MLIRContext.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/ThreadPool.h"

#include <chrono>
#include <cstddef>
#include <deque>
#include <functional>
#include <future>
#include <memory>
#include <optional>
#include <system_error>
#include <utility>
#include <variant>

namespace mlir::detail {

/// Compile independent jobs on the context's own pool. Only the caller
/// produces jobs and consumes their results, both in input order.
template <class Input, class Output, auto Consume = llvm::consumeError,
          class Project = std::identity>
llvm::Error
compileBatch(const CompilationOptions& options,
             llvm::function_ref<llvm::Expected<std::optional<Input>>()> next,
             llvm::function_ref<llvm::Expected<Output>(Input&)> compile,
             llvm::function_ref<llvm::Error(Input&, Output)> emit,
             Project project = {}) {
  if (options.traceFile) {
    return llvm::createStringError(
        std::errc::invalid_argument,
        "trace_file requires a scalar program input; compile each program "
        "separately with its own trace file");
  }
  struct Pending {
    Input input;
    std::shared_ptr<MLIRContext> context;
    std::optional<llvm::Expected<Output>> result;
    std::optional<llvm::ThreadPoolTaskGroup> group;
    std::shared_future<void> done;

    Pending(Input job, std::shared_ptr<MLIRContext> owner)
        : input(std::move(job)), context(std::move(owner)) {}
    ~Pending() {
      // On early exit, join workers before discarding any later errors.
      group.reset();
      if (result && !*result) {
        Consume(result->takeError());
      }
    }
  };

  const auto imports = ImportCache::current.enterBatch();
  const bool serial = options.enableTiming || options.enableStatistics;
  llvm::ThreadPoolInterface* pool = nullptr;
  // Workers borrow individual entries. Appending must preserve their addresses.
  std::deque<Pending> pending;
  const auto retire = [&]() -> llvm::Error {
    auto& first = pending.front();
    first.group.reset();
    if (!first.result) {
      return llvm::createStringError("Compiler task failed without a result");
    }
    if (!*first.result) {
      auto error = first.result->takeError();
      first.result.reset();
      return error;
    }
    auto error = emit(first.input, std::move(**first.result));
    pending.pop_front();
    return error;
  };

  for (;;) {
    auto input = next();
    auto context = input && *input ? std::visit(&Program::context,
                                                std::invoke(project, **input))
                                   : nullptr;
    const auto workers = !context || serial ? 1U : context->getNumThreads();
    auto* nextPool = workers > 1 ? &context->getThreadPool() : nullptr;
    // Copies share diagnostics. Drain the queue when switching pools or
    // reaching the end of the source, including a failed import.
    const auto sharesContext = [&](const Pending& job) {
      return job.context == context;
    };
    while (!pending.empty() &&
           (pool != nextPool || llvm::any_of(pending, sharesContext))) {
      if (auto error = retire()) {
        if (!input) {
          Consume(input.takeError());
        }
        return error;
      }
    }
    if (!context) {
      if (!input || !*input) {
        return input.takeError();
      }
      return llvm::createStringError(
          "Compiler input has already been consumed");
    }
    pool = nextPool;
    auto& item = pending.emplace_back(std::move(**input), std::move(context));
    const auto run = [&compile, &item] {
      item.result.emplace(compile(item.input));
    };
    if (pool) {
      item.group.emplace(*pool);
      item.done = item.group->async(run);
    } else {
      run();
    }
    // Return idle contexts to the importer promptly. Keep the newest job
    // running while the caller loads its successor.
    while (!pending.empty() &&
           (!pool || pending.size() >= ImportCache::batchCapacity(workers) ||
            (pending.size() > 1 &&
             pending.front().done.wait_for(std::chrono::seconds::zero()) ==
                 std::future_status::ready))) {
      if (auto error = retire()) {
        return error;
      }
    }
  }
}

template <class Output>
llvm::Expected<llvm::SmallVector<Output, 0>> collectBatch(
    llvm::MutableArrayRef<CompilerInput> programs,
    const CompilationOptions& options,
    llvm::function_ref<llvm::Expected<Output>(CompilerInput&)> compile) {
  llvm::SmallVector<Output, 0> results;
  results.reserve(programs.size());
  const auto next = [&]() -> std::optional<CompilerInput> {
    if (programs.empty()) {
      return std::nullopt;
    }
    return std::move(programs.consume_front());
  };
  if (auto error = compileBatch<CompilerInput, Output>(
          options, next, compile, [&](CompilerInput&, Output result) {
            results.push_back(std::move(result));
            return llvm::Error::success();
          })) {
    return std::move(error);
  }
  return results;
}
} // namespace mlir::detail
