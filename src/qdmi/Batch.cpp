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
#include "qdmi/common/Common.hpp"

#include "qdmi/client.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/Sequence.h"
#include "llvm/ADT/SmallBitVector.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/MathExtras.h"
#include "llvm/Support/ThreadPool.h"
#include "llvm/Support/Threading.h"
#include "llvm/Support/raw_ostream.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <numeric>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

namespace qdmi {
using llvm::Error;
using llvm::Expected;
namespace {
using Indices = llvm::ArrayRef<size_t>;

// A minimum shot count can make support nonmonotone. The result is a
// hint. The device may still refuse a proposed group.
llvm::Expected<size_t> probeLimit(size_t count, auto supports) {
  size_t low = 0;
  size_t high = count;
  while (low < high) {
    const auto middle = std::midpoint(high, low);
    llvm::Expected<bool> supported = supports(middle);
    if (!supported) {
      return supported.takeError();
    }
    if (*supported) {
      low = middle;
    } else {
      high = middle - 1;
    }
  }
  return low;
}

// Balance consecutive parts. Only a definite refusal allows a split.
llvm::Error splitBatch(Indices group, size_t& limit, auto submit,
                       auto supports) {
  const auto admit = [&](auto& self, Indices remaining,
                         size_t parts) -> llvm::Error {
    for (; parts; --parts) {
      const auto count = llvm::divideCeil(remaining.size(), parts);
      const auto part = remaining.take_front(count);
      remaining = remaining.drop_front(count);
      llvm::Expected<bool> accepted = submit(part);
      if (!accepted) {
        return accepted.takeError();
      }
      if (*accepted) {
        continue;
      }
      if (count == 1) {
        return makeError(QDMI_ERROR_NOTSUPPORTED,
                         "The device declined a single program");
      }
      // Probe on the initial refusal. Halve any part still declined.
      size_t split = 2;
      if (count == group.size()) {
        auto hint = probeLimit(count, supports);
        if (!hint) {
          return hint.takeError();
        }
        if (*hint && *hint < count) {
          limit = *hint;
          split = llvm::divideCeil(count, limit);
        }
      }
      if (auto error = self(self, part, split)) {
        return error;
      }
    }
    return llvm::Error::success();
  };
  return admit(admit, group, limit ? llvm::divideCeil(group.size(), limit) : 1);
}

} // namespace

struct Batch::Impl {
  using Selection = llvm::SmallVector<size_t>;
  using Status = QDMI_Job_Status;
  struct Entry {
    llvm::SmallVector<Attempt, 1> attempts;
    size_t retries = 0;
    size_t group = 0;
    bool pending = false;
    bool complete = false;
  };
  struct Submission {
    Job handle;
    llvm::SmallVector<size_t, 1> indices;
    std::optional<Status> terminal;
  };

  std::vector<Entry> entries;
  // References to accepted jobs must survive later submissions.
  std::deque<Submission> jobs;
  bool uncertainAdmission = false;
  struct Group {
    QDMI_Program_Format format;
    std::optional<size_t> shots;
    size_t limit = 0;
  };
  llvm::SmallVector<Group, 1> groups;
  size_t retryLimit;
  Device device;
  std::vector<std::span<const std::byte>> programs;
  JobParameters parameters;

  Impl(Device target, size_t count, JobParameters options, size_t retries)
      : entries(count), retryLimit(retries), device(std::move(target)),
        parameters(std::move(options)) {
    programs.reserve(count);
  }

  void localResult(size_t i) {
    entries[i].attempts.push_back(
        {0, QDMI_JOB_STATUS_DONE, std::nullopt, 1, std::nullopt, {}});
    entries[i].complete = true;
  }

  [[nodiscard]] Selection untouched() const {
    Selection selected;
    for (const auto& [i, entry] : llvm::enumerate(entries)) {
      if (entry.attempts.empty()) {
        selected.push_back(i);
      }
    }
    return selected;
  }

  // Check all indices before any provider call. Only affected jobs need a
  // status refresh and only their selected programs need a status lookup.
  llvm::Error prepare(Indices selected, bool replace, bool allowUnknown) {
    llvm::SmallBitVector seen(entries.size());
    for (const auto i : selected) {
      if (i >= entries.size() || seen.test(i)) {
        return llvm::createStringError(
            std::errc::invalid_argument,
            "Indices must be distinct valid batch entry indices.");
      }
      seen.set(i);
    }
    if (llvm::any_of(selected, [&](size_t i) {
          return entries[i].attempts.empty() == replace;
        })) {
      return llvm::createStringError(
          std::errc::invalid_argument,
          replace ? "Unattempted entry, use submit()."
                  : "Already attempted, use resubmit().");
    }
    if (!replace) {
      return llvm::Error::success();
    }
    llvm::SmallMapVector<size_t, Selection, 4> pending;
    for (const auto i : selected) {
      if (entries[i].pending) {
        pending[*latest(i).jobIndex].push_back(i);
      }
    }
    for (auto& [id, group] : pending) {
      if (auto error = refresh(id, group, false)) {
        if (!allowUnknown) {
          return error;
        }
        llvm::consumeError(std::move(error));
      }
    }
    for (const auto i : selected) {
      const auto status = latest(i).status;
      if (status && !unsuccessful(status)) {
        return llvm::createStringError(
            std::errc::invalid_argument,
            "Cannot replace entry %zu: it has not failed or been canceled.", i);
      }
      if (!status && !allowUnknown) {
        return llvm::createStringError(std::errc::invalid_argument,
                                       "Cannot replace entry %zu: unknown "
                                       "outcomes require allow_unknown=True.",
                                       i);
      }
    }
    return llvm::Error::success();
  }

  void retain(Indices indices, std::optional<size_t> id, bool automatic) {
    for (const auto [program, i] : llvm::enumerate(indices)) {
      auto& entry = entries[i];
      entry.attempts.push_back({
          program,
          std::nullopt,
          std::nullopt,
          indices.size(),
          id,
          {},
      });
      entry.pending = id.has_value();
      entry.retries += static_cast<size_t>(automatic);
    }
  }

  // A seeded job must be a consecutive run of original indices.
  Error submitGroup(Group& group, Indices remaining, bool automatic) {
    auto settings = parameters;
    settings.shots = group.shots;
    const auto submit = [&](Indices part) -> Expected<bool> {
      if (parameters.seed) {
        settings.seed = *parameters.seed + static_cast<uint32_t>(part.front());
      }
      std::span<const std::span<const std::byte>> payloads = programs;
      llvm::SmallVector<std::span<const std::byte>> gathered;
      if (parameters.seed ||
          llvm::equal(part,
                      llvm::seq(part.front(), part.front() + part.size()))) {
        payloads = payloads.subspan(part.front(), part.size());
      } else {
        gathered = llvm::to_vector(
            llvm::map_range(part, [&](size_t i) { return programs[i]; }));
        payloads = gathered;
      }
      auto job = device.tryPrepareJob(payloads, group.format, settings);
      if (!job) {
        return job.takeError();
      }
      if (!*job) {
        return false;
      }
      // Only a failed submit can leave the remote outcome unknown.
      if (auto error = (*job)->submit()) {
        uncertainAdmission = true;
        retain(part, std::nullopt, automatic);
        for (const auto i : part) {
          record(latest(i), "submission", error);
        }
        return error;
      }
      jobs.push_back(
          {std::move(**job), {part.begin(), part.end()}, std::nullopt});
      retain(part, jobs.size() - 1, automatic);
      return true;
    };
    const auto supports = [&](size_t count) {
      return device.supportsJob(group.format, count, settings);
    };
    while (!remaining.empty()) {
      size_t count = remaining.size();
      if (parameters.seed) {
        count = 1;
        while (count < remaining.size() &&
               remaining[count] == remaining[count - 1] + 1) {
          ++count;
        }
      }
      const auto part = remaining.take_front(count);
      remaining = remaining.drop_front(count);
      if (auto error = splitBatch(part, group.limit, submit, supports)) {
        return error;
      }
    }
    return llvm::Error::success();
  }

  Error admit(Indices indices, bool automatic) {
    if (indices.empty()) {
      return Error::success();
    }
    if (groups.size() == 1) {
      return submitGroup(groups.front(), indices, automatic);
    }
    llvm::SmallMapVector<size_t, Selection, 4> selected;
    for (const auto i : indices) {
      selected[entries[i].group].push_back(i);
    }
    for (const auto& [key, group] : selected) {
      if (auto error = submitGroup(groups[key], group, automatic)) {
        return error;
      }
    }
    return llvm::Error::success();
  }

  static void record(Attempt& attempt, std::string_view stage,
                     const Error& error) {
    llvm::visitErrors(error, [&](const llvm::ErrorInfoBase& info) {
      attempt.failures.push_back({stage, info.message()});
    });
  }

  static Expected<Status> query(const Job& handle, bool wait,
                                std::string_view& stage) {
    if (wait) {
      stage = "wait";
      auto done = handle.wait();
      if (!done) {
        return done.takeError();
      }
      if (!*done) {
        return llvm::createStringError(std::errc::timed_out,
                                       "Timed out waiting for the QDMI job");
      }
    }
    stage = "status";
    return handle.check();
  }

  Error refresh(size_t id, Indices group, bool wait) {
    auto& job = jobs[id];
    const auto pending = [&](size_t i) {
      // A replacement may be updating this entry on another worker.
      return latest(i).jobIndex == id && entries[i].pending;
    };
    if (!llvm::any_of(group, pending)) {
      return Error::success();
    }
    Error errors = Error::success();
    auto aggregate = job.terminal;
    if (!aggregate) {
      std::string_view stage;
      auto result = query(job.handle, wait, stage);
      if (result) {
        aggregate = *result;
      } else {
        errors = result.takeError();
        for (const auto i : llvm::make_filter_range(group, pending)) {
          record(latest(i), stage, errors);
        }
      }
      if (aggregate == QDMI_JOB_STATUS_DONE || unsuccessful(aggregate)) {
        job.terminal = aggregate;
      }
    }
    for (const auto i : llvm::make_filter_range(group, pending)) {
      auto& attempt = latest(i);
      attempt.jobStatus = aggregate;
      entries[i].pending = !job.terminal;
      if (job.indices.size() > 1 && unsuccessful(aggregate)) {
        attempt.status.reset();
        auto status = job.handle.getProgramStatus(attempt.program);
        if (status) {
          attempt.status = *status;
        } else {
          entries[i].pending = true;
          auto error = status.takeError();
          record(attempt, "status", error);
          errors = llvm::joinErrors(std::move(errors), std::move(error));
        }
      } else {
        attempt.status = aggregate;
      }
      if (unsuccessful(attempt.status)) {
        attempt.failures.push_back({"execution", statusName(*attempt.status)});
      }
    }
    return errors;
  }

  using Reader = llvm::function_ref<Error(size_t, const Job&, size_t)>;
  // Only a failed execution may trigger a new job. Failed reads leave the
  // same attempt eligible for collection again.
  Error process(size_t id, Reader read) {
    const auto& job = jobs[id];
    auto error = refresh(id, job.indices, true);
    if (!read) {
      return error;
    }
    for (const auto i : job.indices) {
      const auto& a = latest(i);
      if (a.jobIndex != id || entries[i].complete ||
          a.status != QDMI_JOB_STATUS_DONE) {
        continue;
      }
      if (auto failure = read(i, job.handle, a.program)) {
        error = llvm::joinErrors(std::move(error), std::move(failure));
      } else {
        entries[i].complete = true;
      }
    }
    return error;
  }

  static const char* statusName(Status status) {
    return status == QDMI_JOB_STATUS_FAILED ? "FAILED" : "CANCELED";
  }

  // Group unknown program outcomes by job. Only query IDs on the error path.
  using Unknown = llvm::SmallMapVector<size_t, Selection, 2>;
  [[nodiscard]] Error unfinished(size_t count, const Unknown& unknown) const {
    std::string message;
    llvm::raw_string_ostream os(message);
    os << "QDMI batch has " << count << " unfinished program"
       << (count == 1 ? "." : "s.");
    for (const auto& [id, offsets] : unknown) {
      const auto& job = jobs[id];
      os << " QDMI job";
      if (auto name = job.handle.getId()) {
        os << " '" << *name << "'";
      } else {
        llvm::consumeError(name.takeError());
      }
      os << ' ' << statusName(*job.terminal)
         << " with unknown outcomes for programs [";
      llvm::interleaveComma(offsets, os);
      os << "].";
    }
    return llvm::createStringError(std::move(message),
                                   std::make_error_code(std::errc::io_error));
  }

  Error run(Reader read, size_t workers, bool complete = true) {
    if (workers == 0) {
      return llvm::createStringError(std::errc::invalid_argument,
                                     "Expected at least one worker");
    }
    size_t start = 0;
    Error errors = Error::success();
    for (;;) {
      Selection active;
      for (size_t id = start; id < jobs.size(); ++id) {
        if (llvm::any_of(jobs[id].indices, [&](size_t i) {
              return latest(i).jobIndex == id && !entries[i].complete;
            })) {
          active.push_back(id);
        }
      }

      bool interrupted = false;
      std::mutex mutex;
      const auto visit = [&](size_t id) {
        if (auto error = process(id, read)) {
          const std::scoped_lock lock(mutex);
          llvm::visitErrors(error, [&](const llvm::ErrorInfoBase& info) {
            interrupted |=
                info.convertToErrorCode() == std::errc::operation_canceled;
          });
          errors = llvm::joinErrors(std::move(errors), std::move(error));
        }
      };
      if (workers <= 1 || active.size() <= 1) {
        for (const auto id : active) {
          visit(id);
        }
      } else {
        llvm::StdThreadPool pool(llvm::hardware_concurrency(
            static_cast<unsigned>(std::min(workers, active.size()))));
        for (const auto id : active) {
          pool.async(visit, id);
        }
      }
      if (!complete || interrupted) {
        return errors;
      }
      size_t missing = 0;
      Selection retry;
      Unknown unknown;
      for (const auto& [i, entry] : llvm::enumerate(entries)) {
        if (entry.complete) {
          continue;
        }
        if (entry.attempts.empty()) {
          ++missing;
          continue;
        }
        const auto& attempt = entry.attempts.back();
        if (!read && attempt.status == QDMI_JOB_STATUS_DONE) {
          continue;
        }
        ++missing;
        if (entry.retries < retryLimit &&
            attempt.status == QDMI_JOB_STATUS_FAILED) {
          retry.push_back(i);
        } else if (!attempt.status && unsuccessful(attempt.jobStatus)) {
          unknown[*attempt.jobIndex].push_back(attempt.program);
        }
      }
      if (retry.empty()) {
        if (missing != 0) {
          return llvm::joinErrors(std::move(errors),
                                  unfinished(missing, unknown));
        }
        return errors;
      }
      start = jobs.size();
      if (auto error = admit(retry, true)) {
        return llvm::joinErrors(std::move(errors), std::move(error));
      }
    }
  }

  static bool unsuccessful(std::optional<Status> status) {
    return status == QDMI_JOB_STATUS_CANCELED ||
           status == QDMI_JOB_STATUS_FAILED;
  }
  Attempt& latest(size_t i) { return entries[i].attempts.back(); }
};

Batch::Batch(const Device& device,
             std::span<const std::span<const std::byte>> programs,
             QDMI_Program_Format format, const JobParameters& parameters,
             size_t maxRetries)
    : impl_(std::make_unique<Impl>(device, programs.size(), parameters,
                                   maxRetries)) {
  impl_->programs.assign(programs.begin(), programs.end());
  impl_->groups.push_back({format, parameters.shots});
}

Batch::Batch(const Device& device,
             std::span<const std::optional<Program>> programs,
             const JobParameters& parameters, size_t maxRetries)
    : impl_(std::make_unique<Impl>(device, programs.size(), parameters,
                                   maxRetries)) {
  llvm::SmallDenseMap<std::pair<QDMI_Program_Format, std::optional<size_t>>,
                      size_t, 4>
      keys;
  for (const auto [i, program] : llvm::enumerate(programs)) {
    if (!program) {
      impl_->localResult(i);
      impl_->programs.emplace_back();
      continue;
    }
    const auto shots = program->shots ? program->shots : parameters.shots;
    const auto [it, inserted] =
        keys.try_emplace(std::pair{program->format, shots}, keys.size());
    if (inserted) {
      impl_->groups.push_back({program->format, shots});
    }
    impl_->entries[i].group = it->second;
    impl_->programs.push_back(program->payload);
  }
}

Batch::~Batch() = default;
Batch::Batch(Batch&&) noexcept = default;
Batch& Batch::operator=(Batch&&) noexcept = default;

Error Batch::submit() { return impl_->admit(impl_->untouched(), false); }

Error Batch::submit(std::span<const size_t> indices) {
  const Indices selected(indices.data(), indices.size());
  if (auto error = impl_->prepare(selected, false, false)) {
    return error;
  }
  return impl_->admit(selected, false);
}

Error Batch::resubmit(std::span<const size_t> indices, bool allowUnknown) {
  const Indices selected(indices.data(), indices.size());
  if (auto error = impl_->prepare(selected, true, allowUnknown)) {
    return error;
  }
  return impl_->admit(selected, false);
}

Expected<std::optional<QDMI_Job_Status>> Batch::check() {
  Error errors = Error::success();
  for (const auto& [id, job] : llvm::enumerate(impl_->jobs)) {
    errors = llvm::joinErrors(std::move(errors),
                              impl_->refresh(id, job.indices, false));
  }
  if (errors) {
    return errors;
  }
  // Prefer failures to pending work. A partially submitted batch cannot
  // report completion while an input is still waiting for submission.
  constexpr std::array priority{
      QDMI_JOB_STATUS_FAILED,    QDMI_JOB_STATUS_CANCELED,
      QDMI_JOB_STATUS_RUNNING,   QDMI_JOB_STATUS_QUEUED,
      QDMI_JOB_STATUS_SUBMITTED, QDMI_JOB_STATUS_CREATED,
      QDMI_JOB_STATUS_DONE,
  };
  const auto* best = &priority.back();
  for (const auto& entry : impl_->entries) {
    auto status = QDMI_JOB_STATUS_CREATED;
    if (!entry.attempts.empty()) {
      const auto& last = entry.attempts.back();
      if (!last.status && !last.jobStatus) {
        return std::nullopt;
      }
      status = last.status ? *last.status : *last.jobStatus;
    }
    best = std::min(best, llvm::find(priority, status));
  }
  return *best;
}

Error Batch::wait(size_t maxWorkers) { return impl_->run(nullptr, maxWorkers); }

Error Batch::collect(Impl::Reader read, size_t maxWorkers) {
  return impl_->run(read, maxWorkers);
}

Error Batch::collectAvailable(Impl::Reader read, size_t maxWorkers) {
  return impl_->run(read, maxWorkers, false);
}

size_t Batch::size() const { return impl_->entries.size(); }

size_t Batch::numJobs() const { return impl_->jobs.size(); }

const Job& Batch::job(size_t jobIndex) const {
  return impl_->jobs.at(jobIndex).handle;
}

std::span<const size_t> Batch::inputs(size_t jobIndex) const {
  return impl_->jobs.at(jobIndex).indices;
}

Error Batch::cancel() {
  impl_->retryLimit = 0;
  Error errors = Error::success();
  for (const auto& [id, job] : llvm::enumerate(impl_->jobs)) {
    if (job.terminal) {
      continue;
    }
    if (auto error = job.handle.cancel()) {
      for (const auto i : job.indices) {
        for (auto& attempt : impl_->entries[i].attempts) {
          if (attempt.jobIndex == id) {
            Impl::record(attempt, "cancellation", error);
          }
        }
      }
      errors = llvm::joinErrors(std::move(errors), std::move(error));
    }
  }
  if (impl_->uncertainAdmission) {
    return llvm::joinErrors(
        std::move(errors),
        llvm::createStringError(std::errc::io_error,
                                "Cannot cancel an unknown admission"));
  }
  return errors;
}

llvm::SmallVector<Batch::Attempt, 1> Batch::attempts(size_t index) const {
  return impl_->entries.at(index).attempts;
}

size_t Batch::retries(size_t index) const {
  return impl_->entries.at(index).retries;
}

} // namespace qdmi
