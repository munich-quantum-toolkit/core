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

#include "Driver.hpp"

#include "llvm/Support/Error.h"

#include <cstddef>
#include <filesystem>
#include <map>
#include <optional>
#include <string>
#include <vector>

namespace qdmi::detail {

struct DefinitionPatch {
  std::string id;
  std::optional<std::filesystem::path> library;
  std::optional<std::string> prefix;
  std::optional<bool> enabled;
  DeviceSessionConfig session;
  std::string source;
};

/// Stages one low-precedence device manifest before the driver is frozen.
int stageDeviceManifest(const std::filesystem::path& path);

/// Parses one strict JSON object with the manifest session grammar.
int parseDeviceSessionJson(const char* data, size_t size,
                           DeviceSessionConfig& config);

/// Discovers configured QDMI devices without loading their libraries.
class DeviceRegistry {
public:
  /// Freeze the configured devices on first successful discovery.
  [[nodiscard]] static llvm::Expected<const DeviceRegistry&> get();

  [[nodiscard]] static llvm::Expected<DeviceRegistry>
  discover(std::map<std::string, DefinitionPatch> merged = {});

  /// Return enabled devices sorted by ID.
  [[nodiscard]] const std::vector<qdmi::DeviceDefinition>& definitions() const {
    return definitions_;
  }

  /// Return disabled IDs in sorted order.
  [[nodiscard]] const std::vector<std::string>& disabledIds() const {
    return disabledIds_;
  }

private:
  DeviceRegistry() = default;
  std::vector<qdmi::DeviceDefinition> definitions_;
  std::vector<std::string> disabledIds_;
};

} // namespace qdmi::detail
