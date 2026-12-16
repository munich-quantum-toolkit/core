/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

// Death tests and crashing worker processes abort on purpose. When the kernel
// pipes core dumps to a crash handler, as Ubuntu does with apport, every abort
// starts that handler and takes about a second, even with a core limit of
// zero. The kernel skips a piped handler only for a limit of exactly one byte.
// Child processes inherit the limit. A nonzero limit is a deliberate request
// for core dumps and stays unchanged.

#ifdef __linux__
#include <sys/resource.h>

namespace {
[[maybe_unused]] const int SKIP_CRASH_HANDLER = []() noexcept {
  rlimit limit{};
  if (getrlimit(RLIMIT_CORE, &limit) != 0 || limit.rlim_cur != 0 ||
      limit.rlim_max == 0) {
    return 0;
  }
  limit.rlim_cur = 1;
  return setrlimit(RLIMIT_CORE, &limit);
}();
} // namespace
#endif
