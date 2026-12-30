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
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/SaveAndRestore.h"
#include "llvm/Support/ThreadPool.h"

#include <deque>
#include <functional>
#include <memory>
#include <optional>
#include <system_error>
#include <type_traits>
#include <utility>
#include <variant>

namespace mlir::detail {

inline llvm::Error checkBatchOptions(const CompilationOptions& options) {
  if (options.traceFile) {
    return llvm::createStringError(
        std::errc::invalid_argument,
        "trace_file requires a scalar program input; compile each program "
        "separately with its own trace file");
  }
  return llvm::Error::success();
}

/// Pull and emit on the caller. Only independent compiler jobs run on workers.
template <class Job, auto Project = std::identity{}, class Next, class Compile,
          class Emit>
llvm::Error compileBatch(const CompilationOptions& options, Next next,
                         Compile compile, Emit emit, bool callerOnly = false) {
  using Result = std::invoke_result_t<Compile, Job&>;
  struct Pending {
    Job job;
    std::shared_ptr<MLIRContext> context;
    std::optional<Result> result;
    std::optional<llvm::ThreadPoolTaskGroup> group;

    Pending(Job input, std::shared_ptr<MLIRContext> owner)
        : job(std::move(input)), context(std::move(owner)) {}
    ~Pending() {
      // On early exit, join workers before discarding any later errors.
      group.reset();
      if (result) {
        llvm::consumeError(result->takeError());
      }
    }
  };

  std::deque<Pending> pending;
  llvm::SmallPtrSet<MLIRContext*, 16> active;
  llvm::ThreadPoolInterface* pool = nullptr;
  auto retire = [&]() -> llvm::Error {
    auto& first = pending.front();
    first.group.reset();
    if (!first.result) {
      return llvm::createStringError("Compiler task failed without a result");
    }
    if (!*first.result) {
      return first.result->takeError();
    }
    auto error = emit(first.job, std::move(**first.result));
    active.erase(first.context.get());
    pending.pop_front();
    return error;
  };

  const llvm::SaveAndRestore cache(ImportCache::current(),
                                   ImportCache{.batch = true});
  for (;;) {
    llvm::Expected<std::optional<Job>> input = next();
    auto context = input && *input ? std::visit(&Program::context,
                                                std::invoke(Project, **input))
                                   : nullptr;
    if (!context) {
      // An earlier compilation error takes precedence over a producer error.
      while (!pending.empty()) {
        if (auto error = retire()) {
          llvm::consumeError(input.takeError());
          return error;
        }
      }
      if (!input || !*input) {
        return input.takeError();
      }
      return llvm::createStringError(
          "Compiler input has already been consumed");
    }
    const auto workers =
        callerOnly || options.enableTiming || options.enableStatistics
            ? 1U
            : context->getNumThreads();
    auto* nextPool = workers > 1 ? &context->getThreadPool() : nullptr;
    // Copies share diagnostics. Switching pools would multiply the worker
    // budget.
    while (active.contains(context.get()) ||
           (!active.empty() && pool != nextPool)) {
      if (auto error = retire()) {
        return error;
      }
    }
    auto& item = pending.emplace_back(std::move(**input), std::move(context));
    pool = nextPool;
    const auto run = [&item, &compile] {
      item.result.emplace(compile(item.job));
    };
    if (!pool) {
      run();
    } else {
      item.group.emplace(*pool);
      active.insert(item.context.get());
      item.group->async(run);
    }
    // Keep one input ready per worker while earlier results retire in order.
    if (!item.group || pending.size() >= 2 * workers) {
      if (auto error = retire()) {
        return error;
      }
    }
  }
}

/// Compile an array and collect results in input order.
template <class Output, class Compile>
llvm::Expected<llvm::SmallVector<Output, 0>>
collectBatch(llvm::MutableArrayRef<CompilerInput> programs,
             const CompilationOptions& options, Compile compile,
             bool callerOnly = false) {
  if (auto error = checkBatchOptions(options)) {
    return std::move(error);
  }
  llvm::SmallVector<Output, 0> results;
  results.reserve(programs.size());
  const auto next = [&]() -> std::optional<CompilerInput> {
    if (programs.empty()) {
      return std::nullopt;
    }
    return std::move(programs.consume_front());
  };
  const auto emit = [&](CompilerInput&, Output result) {
    results.push_back(std::move(result));
    return llvm::Error::success();
  };
  if (auto error = compileBatch<CompilerInput>(options, next, compile, emit,
                                               callerOnly)) {
    return std::move(error);
  }
  return results;
}
} // namespace mlir::detail
