/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

/// @file Device.hpp
/// The MQT QDMI device implementation for superconducting devices.

#pragma once

#include "mqt_sc_qdmi/device.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

struct MQT_SC_QDMI_Device_Session_impl_d;

struct MQT_SC_QDMI_Site_impl_d {
  MQT_SC_QDMI_Device_Session_impl_d* owner = nullptr;
  uint64_t id = 0;
  std::optional<std::string> name;
  std::optional<uint64_t> t1;
  std::optional<uint64_t> t2;

  int queryProperty(QDMI_Site_Property property, size_t size, void* value,
                    size_t* sizeRet) const;
};

struct MQT_SC_QDMI_Operation_impl_d {
  struct Calibration {
    std::optional<uint64_t> duration;
    std::optional<double> fidelity;
  };

  struct Placements {
    /// QDMI order. Both lookup tables borrow slices of these immutable handles.
    std::vector<MQT_SC_QDMI_Site> handles;
    llvm::DenseSet<llvm::ArrayRef<MQT_SC_QDMI_Site>> tuples;

    void index(size_t arity);
  };

  MQT_SC_QDMI_Device_Session_impl_d* owner = nullptr;
  std::string name;
  size_t numParameters = 0;
  size_t numQubits = 0;
  std::optional<Placements> explicitSites;
  Calibration defaults;
  llvm::DenseMap<llvm::ArrayRef<MQT_SC_QDMI_Site>, Calibration> overrides;

  [[nodiscard]] const Placements& placements() const;
  int queryProperty(size_t numSites, const MQT_SC_QDMI_Site* sites,
                    size_t numParams, const double* params,
                    QDMI_Operation_Property property, size_t size, void* value,
                    size_t* sizeRet) const;
};

struct MQT_SC_QDMI_Device_Session_impl_d {
  enum class Status : uint8_t { ALLOCATED, INITIALIZED };

  Status status = Status::ALLOCATED;
  std::optional<std::string> inlineConfiguration;
  std::optional<std::filesystem::path> fileConfiguration;
  std::string name;
  std::string durationUnit;
  double durationScaleFactor = 1.;
  std::vector<MQT_SC_QDMI_Site_impl_d> siteStorage;
  MQT_SC_QDMI_Operation_impl_d::Placements sites;
  MQT_SC_QDMI_Operation_impl_d::Placements couplingMap;
  std::vector<MQT_SC_QDMI_Operation_impl_d> operationStorage;
  std::vector<MQT_SC_QDMI_Operation> operations;

  int init();
  int setParameter(QDMI_Device_Session_Parameter parameter, size_t size,
                   const void* value) noexcept;
  int queryDeviceProperty(QDMI_Device_Property property, size_t size,
                          void* value, size_t* sizeRet) const;
  int querySiteProperty(MQT_SC_QDMI_Site site, QDMI_Site_Property property,
                        size_t size, void* value, size_t* sizeRet) const;
  int queryOperationProperty(MQT_SC_QDMI_Operation operation, size_t numSites,
                             const MQT_SC_QDMI_Site* sites, size_t numParams,
                             const double* params,
                             QDMI_Operation_Property property, size_t size,
                             void* value, size_t* sizeRet) const;
};
