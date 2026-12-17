/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "mqt/Compiler/QDMIAdapter.h"

#include "mqt/Compiler/Target.h"
#include "mqt/Dialect/CBit/IR/CBitOps.h"
#include "mqt/Dialect/MQT/IR/MQTDialect.h"
#include "mqt/Dialect/MQT/IR/PayloadVersion.h"
#include "mqt/Dialect/MQT/Transforms/Passes.h"
#include "mqt/Dialect/QC/IR/QCOps.h"
#include "mqt/Dialect/QIR/QIRDefinitions.h"
#include "mqt/Dialect/QIR/Utils/QIRUtils.h"
#include "mqt/Support/Passes.h"
#include "qdmi/QDMI.hpp"
#include "qdmi/common/Common.hpp"

#include "ActionTrace.h"
#include "Diagnostics.h"
#include "Export.h"
#include "TerminalReadout.h"

#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Interfaces/ControlFlowInterfaces.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Support/LLVM.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/ADT/Twine.h"
#include "llvm/BinaryFormat/Magic.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/Module.h"
#include "llvm/IRReader/IRReader.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/LogicalResult.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/SourceMgr.h"
#include "llvm/Support/VersionTuple.h"
#include "llvm/Support/raw_ostream.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <mutex>
#include <numeric>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

using llvm::createStringError;
using llvm::Error;
using llvm::Expected;

namespace mlir {

[[nodiscard]] static StringRef metadataText(StringRef text) {
  return text.ends_with('\0') ? text.drop_back() : text;
}

[[nodiscard]] static StringRef
metadataText(const std::optional<std::vector<std::byte>>& metadata) {
  if (!metadata) {
    return {};
  }
  StringRef text(reinterpret_cast<const char*>(metadata->data()),
                 metadata->size());
  return metadataText(text);
}

[[nodiscard]] static Error requireAdapterInput(bool condition,
                                               const llvm::Twine& message) {
  if (!condition) {
    return createStringError(std::make_error_code(std::errc::invalid_argument),
                             message);
  }
  return Error::success();
}

[[nodiscard]] static Error requireCircuitDevice(bool condition,
                                                llvm::StringRef deviceName,
                                                llvm::StringRef detail) {
  return requireAdapterInput(
      condition, llvm::Twine("QDMI device '") + deviceName +
                     "' cannot be used as an MQT compiler target: only "
                     "circuit-model devices with non-zone sites "
                     "are supported (" +
                     detail + ")");
}

[[nodiscard]] static Error
requireRepresentableOperation(bool condition, llvm::StringRef deviceName,
                              llvm::StringRef operationName,
                              llvm::StringRef detail) {
  return requireAdapterInput(
      condition, llvm::Twine("QDMI device '") + deviceName + "' operation '" +
                     operationName +
                     "' cannot be represented by the MQT compiler target (" +
                     detail + ")");
}

[[nodiscard]] static Expected<CompilerTarget::SiteId>
checkedSiteId(size_t index) {
  if (auto error = requireAdapterInput(
          index <= static_cast<uintmax_t>(
                       std::numeric_limits<CompilerTarget::SiteId>::max()),
          "QDMI site index exceeds the nonnegative i64 compiler-target "
          "domain")) {
    return std::move(error);
  }
  return static_cast<CompilerTarget::SiteId>(index);
}

using SiteIndices = DenseMap<QDMI_Site, CompilerTarget::SiteId>;

[[nodiscard]] static Expected<CompilerTarget::SiteId>
snapshotSiteIndex(const qdmi::Site& site, SiteIndices& indices) {
  const auto found = indices.find(site);
  if (found != indices.end()) {
    return found->second;
  }
  auto rawIndex = site.getIndex();
  if (!rawIndex) {
    return rawIndex.takeError();
  }
  auto index = checkedSiteId(*rawIndex);
  if (!index) {
    return index.takeError();
  }
  indices.try_emplace(site, *index);
  return *index;
}

[[nodiscard]] static Expected<std::optional<CompilerTarget::DurationUnit>>
snapshotDurationUnit(const qdmi::Device& device) {
  auto unitResult = device.getDurationUnit();
  if (!unitResult) {
    return unitResult.takeError();
  }
  auto unit = std::move(*unitResult);
  auto scaleFactorResult = device.getDurationScaleFactor();
  if (!scaleFactorResult) {
    return scaleFactorResult.takeError();
  }
  auto scaleFactor = *scaleFactorResult;
  if (auto error = requireAdapterInput(unit || !scaleFactor,
                                       "QDMI device reports a duration scale "
                                       "factor without a duration unit")) {
    return std::move(error);
  }
  if (!unit) {
    return std::nullopt;
  }
  auto durationUnit = CompilerTarget::DurationUnit::create(
      std::move(*unit), scaleFactor.value_or(1.));
  if (!durationUnit) {
    return durationUnit.takeError();
  }
  return std::optional<CompilerTarget::DurationUnit>(std::move(*durationUnit));
}

namespace {
struct OperationCalibration {
  std::optional<uint64_t> duration;
  std::optional<double> fidelity;
};

struct OperationApplicability {
  CompilerTarget::OperationCapability::Arity arity;
  bool everywhere;
  std::vector<qdmi::Site> sites;
};

struct OperationProperties {
  OperationCalibration defaults;
  std::vector<CompilerTarget::SiteTuple> placements;
};
} // namespace

[[nodiscard]] static Expected<OperationCalibration>
snapshotOperationCalibration(const qdmi::Operation& operation,
                             const std::vector<qdmi::Site>& sites,
                             const std::vector<double>& parameters) {
  auto duration = operation.getDuration(sites, parameters);
  if (!duration) {
    return duration.takeError();
  }
  auto fidelity = operation.getFidelity(sites, parameters);
  if (!fidelity) {
    return fidelity.takeError();
  }
  return OperationCalibration{*duration, *fidelity};
}

[[nodiscard]] static Expected<OperationProperties>
snapshotOperationProperties(const qdmi::Operation& operation,
                            const OperationApplicability& applicability,
                            ArrayRef<qdmi::Site> deviceSites,
                            SiteIndices& indices, bool includeCalibration,
                            const std::vector<double>& parameters) {
  OperationProperties result;
  if (includeCalibration) {
    auto defaults = snapshotOperationCalibration(operation, {}, parameters);
    if (!defaults) {
      return defaults.takeError();
    }
    result.defaults = *defaults;
  }
  ArrayRef<qdmi::Site> flattenedSites = applicability.sites;
  // A fixed rotation can have per-site calibration even if the driver
  // omits the redundant list of all sites. Do not enumerate multi-site tuples.
  if (flattenedSites.empty() && !parameters.empty() &&
      applicability.arity ==
          CompilerTarget::OperationCapability::Arity::fixed(1)) {
    flattenedSites = deviceSites;
  }
  if (flattenedSites.empty()) {
    return result;
  }
  const auto arity = applicability.arity.value();
  if (arity == 0 || flattenedSites.size() % arity != 0) {
    return createStringError(
        std::errc::invalid_argument,
        "QDMI operation site list does not match its arity");
  }
  bool retainTuples = !applicability.everywhere;
  result.placements.reserve(flattenedSites.size() / arity);
  std::vector<qdmi::Site> sites;
  SmallVector<CompilerTarget::SiteId, 2> siteIds;
  siteIds.reserve(arity);
  for (size_t offset = 0; offset < flattenedSites.size(); offset += arity) {
    const auto locus = flattenedSites.slice(offset, arity);
    OperationCalibration overrides;
    if (includeCalibration) {
      sites.assign(locus.begin(), locus.end());
      auto calibration =
          snapshotOperationCalibration(operation, sites, parameters);
      if (!calibration) {
        return calibration.takeError();
      }
      if (calibration->duration != result.defaults.duration) {
        overrides.duration = calibration->duration;
      }
      if (calibration->fidelity != result.defaults.fidelity) {
        overrides.fidelity = calibration->fidelity;
      }
      retainTuples |=
          overrides.duration.has_value() || overrides.fidelity.has_value();
    }
    siteIds.clear();
    for (const auto& site : locus) {
      auto siteId = snapshotSiteIndex(site, indices);
      if (!siteId) {
        return siteId.takeError();
      }
      siteIds.emplace_back(*siteId);
    }

    auto siteTuple = CompilerTarget::SiteTuple::create(
        siteIds, overrides.duration, overrides.fidelity);
    if (!siteTuple) {
      return siteTuple.takeError();
    }
    result.placements.emplace_back(std::move(*siteTuple));
  }
  if (!retainTuples) {
    return OperationProperties{result.defaults, {}};
  }
  return result;
}

/// An absent result omits the operation. An empty site list describes a
/// supported operation whose placements the target can derive.
[[nodiscard]] static Expected<std::optional<OperationApplicability>>
snapshotOperationApplicability(const qdmi::Operation& operation,
                               StringRef deviceName, StringRef operationName,
                               bool includeCalibration) {
  auto arityResult = operation.getQubitsNum();
  if (!arityResult) {
    return arityResult.takeError();
  }
  auto arity = *arityResult;
  if (!arity) {
    // Applicability alone cannot describe the arities an operation accepts.
    return std::nullopt;
  }
  auto applicability = operation.isApplicableEverywhere();
  if (!applicability) {
    return applicability.takeError();
  }
  const bool everywhere = applicability->value_or(false);
  auto controls = operation.supportsArbitraryControls();
  if (!controls) {
    return controls.takeError();
  }
  const bool arbitraryControls = controls->value_or(false);
  if (auto error = requireRepresentableOperation(
          !arbitraryControls || everywhere, deviceName, operationName,
          "arbitrary controls require homogeneous operation support")) {
    return error;
  }
  const auto targetArity =
      arbitraryControls
          ? CompilerTarget::OperationCapability::Arity::variadic(*arity)
          : CompilerTarget::OperationCapability::Arity::fixed(*arity);
  OperationApplicability result{targetArity, everywhere, {}};
  if (everywhere && !includeCalibration) {
    return result;
  }
  auto sites = operation.getSites();
  if (!sites) {
    return sites.takeError();
  }
  if (*sites) {
    result.sites = std::move(**sites);
  }
  if (*arity > 0 && !everywhere && result.sites.empty()) {
    return std::nullopt;
  }
  return result;
}

[[nodiscard]] static Expected<CompilerTarget::NativeOperations>
snapshotOperations(const std::vector<qdmi::Operation>& operations,
                   StringRef deviceName, ArrayRef<qdmi::Site> deviceSites,
                   SiteIndices& indices, bool includeCalibration) {
  std::vector<CompilerTarget::OperationCapability> targetOperations;
  targetOperations.reserve(operations.size());
  for (const auto& operation : operations) {
    auto operationNameResult = operation.getName();
    if (!operationNameResult) {
      return operationNameResult.takeError();
    }
    auto operationName = std::move(*operationNameResult);
    if (llvm::is_contained(
            {
                "barrier",
                "cc_prx",
                "measure_ff",
                "if_else",
                "for_loop",
                "while_loop",
                "switch_case",
                "break_loop",
                "continue_loop",
                "store",
            },
            StringRef(operationName))) {
      continue;
    }
    auto zoned = operation.isZoned();
    if (!zoned) {
      return zoned.takeError();
    }
    if (auto error = requireCircuitDevice(
            !*zoned, deviceName, "the device exposes a zoned operation")) {
      return error;
    }
    auto applicability = snapshotOperationApplicability(
        operation, deviceName, operationName, includeCalibration);
    if (!applicability) {
      return applicability.takeError();
    }
    if (!*applicability) {
      continue;
    }
    auto numParameters = operation.getParametersNum();
    if (!numParameters) {
      return numParameters.takeError();
    }
    auto domain = operation.getParameterDomain();
    if (!domain) {
      return domain.takeError();
    }
    const std::array<qdmi::Operation::ParameterDomain::value_type, 1>
        unrestricted{};
    const ArrayRef alternatives =
        domain->empty() ? ArrayRef(unrestricted) : ArrayRef(*domain);
    std::optional<OperationProperties> common;
    for (const auto [index, alternative] : llvm::enumerate(alternatives)) {
      std::vector<double> parameters;
      std::vector<std::optional<double>> fixed(alternative.size());
      std::vector<
          std::optional<CompilerTarget::OperationCapability::ParameterBounds>>
          bounds(alternative.size());
      for (const auto [i, interval] : llvm::enumerate(alternative)) {
        const auto [lo, hi] = interval;
        if (lo == hi) {
          fixed.at(i) = lo;
          if (includeCalibration) {
            parameters.push_back(lo);
          }
        } else if (lo != std::numeric_limits<double>::lowest() ||
                   hi != std::numeric_limits<double>::max()) {
          bounds.at(i) = interval;
        }
      }
      // QDMI accepts either a full parameter tuple or no parameters. All
      // alternatives with a free parameter share the same unbound queries.
      if (parameters.size() != alternative.size()) {
        parameters.clear();
      }
      std::optional<OperationProperties> specific;
      auto& properties = parameters.empty() ? common : specific;
      if (!properties) {
        auto snapshot = snapshotOperationProperties(
            operation, **applicability, deviceSites, indices,
            includeCalibration, parameters);
        if (!snapshot) {
          return snapshot.takeError();
        }
        properties = std::move(*snapshot);
      }
      auto placements = specific || index + 1 == alternatives.size()
                            ? std::move(properties->placements)
                            : properties->placements;
      auto targetOperation = CompilerTarget::OperationCapability::create(
          operationName, (*applicability)->arity, *numParameters,
          std::move(placements), properties->defaults.duration,
          properties->defaults.fidelity, std::move(fixed), std::nullopt,
          std::move(bounds));
      if (!targetOperation) {
        return targetOperation.takeError();
      }
      targetOperations.emplace_back(std::move(*targetOperation));
    }
  }
  return CompilerTarget::NativeOperations::fromOperations(targetOperations);
}

[[nodiscard]] static Expected<CompilerTarget::Connectivity>
snapshotConnectivity(const qdmi::Device& device, SiteIndices& indices,
                     StringRef deviceName) {
  auto fullyConnected = device.isFullyConnected();
  if (!fullyConnected) {
    return fullyConnected.takeError();
  }
  if (fullyConnected->value_or(false)) {
    return CompilerTarget::Connectivity::allToAll();
  }
  auto map = device.getCouplingMap();
  if (!map) {
    return map.takeError();
  }
  if (!*map) {
    if (indices.size() == 1) {
      return CompilerTarget::Connectivity::allToAll();
    }
    return createStringError(std::make_error_code(std::errc::invalid_argument),
                             llvm::Twine("QDMI device '") + deviceName +
                                 "' cannot be used as an MQT compiler target: "
                                 "connectivity is not reported");
  }
  std::vector<CompilerTarget::Coupling> couplings;
  couplings.reserve((*map)->size());
  for (const auto& [source, target] : **map) {
    auto sourceId = snapshotSiteIndex(source, indices);
    if (!sourceId) {
      return sourceId.takeError();
    }
    auto targetId = snapshotSiteIndex(target, indices);
    if (!targetId) {
      return targetId.takeError();
    }
    couplings.emplace_back(*sourceId, *targetId);
  }
  return CompilerTarget::Connectivity::fromCouplings(couplings);
}

[[nodiscard]] static Expected<CompilerTarget>
snapshotCompilerTarget(const qdmi::Device& device,
                       bool includeCalibration = true,
                       bool requireSiteNames = false) {
  auto deviceNameResult = device.getName();
  if (!deviceNameResult) {
    return deviceNameResult.takeError();
  }
  auto deviceName = std::move(*deviceNameResult);
  auto deviceSitesResult = device.getSites();
  if (!deviceSitesResult) {
    return deviceSitesResult.takeError();
  }
  auto deviceSites = std::move(*deviceSitesResult);
  for (const auto& site : deviceSites) {
    auto isZone = site.isZone();
    if (!isZone) {
      return isZone.takeError();
    }
    if (auto error = requireCircuitDevice(!*isZone, deviceName,
                                          "the device exposes zone sites")) {
      return error;
    }
  }
  auto numQubits = device.getQubitsNum();
  if (!numQubits) {
    return numQubits.takeError();
  }
  if (auto error = requireCircuitDevice(
          *numQubits <= deviceSites.size(), deviceName,
          "the qubit count exceeds the regular-site count")) {
    return error;
  }

  SiteIndices indices;
  indices.reserve(deviceSites.size());
  std::vector<CompilerTarget::Site> sites;
  sites.reserve(deviceSites.size());
  for (const auto& site : deviceSites) {
    auto siteId = snapshotSiteIndex(site, indices);
    if (!siteId) {
      return siteId.takeError();
    }
    auto name = includeCalibration || requireSiteNames
                    ? site.getName()
                    : Expected<std::optional<std::string>>(std::nullopt);
    if (!name) {
      return name.takeError();
    }
    auto t1 = includeCalibration
                  ? site.getT1()
                  : Expected<std::optional<uint64_t>>(std::nullopt);
    if (!t1) {
      return t1.takeError();
    }
    auto t2 = includeCalibration
                  ? site.getT2()
                  : Expected<std::optional<uint64_t>>(std::nullopt);
    if (!t2) {
      return t2.takeError();
    }
    auto targetSite =
        CompilerTarget::Site::create(*siteId, std::move(*name), *t1, *t2);
    if (!targetSite) {
      return targetSite.takeError();
    }
    sites.emplace_back(std::move(*targetSite));
  }

  auto connectivity = snapshotConnectivity(device, indices, deviceName);
  if (!connectivity) {
    return connectivity.takeError();
  }
  auto deviceOperations = device.getOperations();
  if (!deviceOperations) {
    return deviceOperations.takeError();
  }
  auto operations = snapshotOperations(
      *deviceOperations, deviceName, deviceSites, indices, includeCalibration);
  if (!operations) {
    return operations.takeError();
  }
  auto durationUnit = snapshotDurationUnit(device);
  if (!durationUnit) {
    return durationUnit.takeError();
  }
  return CompilerTarget::create(
      std::move(deviceName), std::move(sites), std::move(*connectivity),
      std::move(*operations), std::move(*durationUnit));
}

Expected<CompilerTarget> compilerTargetFromDevice(const qdmi::Device& device) {
  return snapshotCompilerTarget(device);
}

Expected<CompilerTarget>
compilerTargetFromDeviceId(const std::string_view deviceId) {
  auto device = qdmi::Session::openDevice(deviceId);
  if (!device) {
    return device.takeError();
  }
  return snapshotCompilerTarget(*device);
}

Expected<std::vector<std::string>> registeredQDMIDeviceIds() {
  auto session = qdmi::Session::create();
  if (!session) {
    return session.takeError();
  }
  return session->getDeviceIds();
}

static std::mutex qpyMutex;
static std::pair<QPYExporter, bool (*)()> qpyExporter;

void setQPYExporter(QPYExporter exporter) {
  setConditionalQPYExporter(exporter, nullptr);
}

void setConditionalQPYExporter(QPYExporter exporter, bool (*available)()) {
  const std::scoped_lock lock(qpyMutex);
  qpyExporter = {exporter, available};
}

QPYExporter getQPYExporter() {
  // A Python callback can acquire the GIL. Release the lock before calling it.
  std::unique_lock lock(qpyMutex);
  const auto [exporter, available] = qpyExporter;
  lock.unlock();
  return exporter != nullptr && (available == nullptr || available()) ? exporter
                                                                      : nullptr;
}

constexpr std::array PROGRAM_FORMAT_PREFERENCE{
    QDMI_PROGRAM_FORMAT_QPY,
    QDMI_PROGRAM_FORMAT_QASM3,
    QDMI_PROGRAM_FORMAT_QIRADAPTIVEMODULE,
    QDMI_PROGRAM_FORMAT_QIRADAPTIVESTRING,
    QDMI_PROGRAM_FORMAT_IQMJSON,
    QDMI_PROGRAM_FORMAT_QIRBASEMODULE,
    QDMI_PROGRAM_FORMAT_QIRBASESTRING,
    QDMI_PROGRAM_FORMAT_QASM2,
};

static Error incompatible(const llvm::Twine& detail) {
  return createStringError(
      std::make_error_code(std::errc::invalid_argument),
      "Compiled program is incompatible with the destination: " + detail +
          "; recompile for this device");
}

static bool sameOperation(const CompilerTarget& target,
                          const CompilerTarget::OperationCapability& lhs,
                          const CompilerTarget::OperationCapability& rhs) {
  if (lhs.name() != rhs.name() || lhs.canonicalName() != rhs.canonicalName() ||
      lhs.arity() != rhs.arity() ||
      lhs.numParameters() != rhs.numParameters() ||
      lhs.fixedParameters() != rhs.fixedParameters() ||
      lhs.parameterBounds() != rhs.parameterBounds()) {
    return false;
  }
  const auto left = lhs.siteTuples().size();
  const auto right = rhs.siteTuples().size();
  if (left != right) {
    if (left != 0 && right != 0) {
      return false;
    }
    // A calibrated snapshot may enumerate every placement to retain overrides.
    const auto listed = std::max(left, right);
    const auto arity = lhs.arity().value();
    if (arity == 2 && target.connectivityKind() ==
                          CompilerTarget::Connectivity::Kind::Explicit) {
      return listed == 2 * target.couplings().size();
    }
    return qdmi::detail::coversAllPlacements(target.numSites(), arity, listed);
  }
  if (std::ranges::equal(lhs.siteTuples(), rhs.siteTuples(),
                         [](const auto& a, const auto& b) {
                           return a.sites() == b.sites();
                         })) {
    return true;
  }
  const auto sortedSites = [](const auto& operation) {
    std::vector<llvm::ArrayRef<CompilerTarget::SiteId>> sites;
    sites.reserve(operation.siteTuples().size());
    for (const auto& tuple : operation.siteTuples()) {
      sites.push_back(tuple.sites());
    }
    std::ranges::sort(sites, [](auto a, auto b) {
      return std::ranges::lexicographical_compare(a, b);
    });
    return sites;
  };
  return sortedSites(lhs) == sortedSites(rhs);
}

static bool supportsCapability(const ProgramCapability& compiled,
                               const ProgramCapability& destination) {
  if (compiled.id != destination.id || compiled.value != destination.value) {
    return false;
  }
  return llvm::all_of(destination.constraints, [&](const auto& limit) {
    const auto required =
        llvm::find_if(compiled.constraints, [&](const auto& constraint) {
          return constraint.id == limit.id;
        });
    if (required == compiled.constraints.end()) {
      return false;
    }
    if (limit.id == ProgramConstraint::MAX_NESTING_DEPTH ||
        limit.id == ProgramConstraint::MAX_ITERATION_COUNT ||
        limit.id == ProgramConstraint::MAX_CASE_COUNT ||
        limit.id == ProgramConstraint::MAX_CONDITION_WIDTH) {
      return required->value <= limit.value;
    }
    return required->value == limit.value;
  });
}

static Expected<QDMI_Program_Format>
qdmiFormatForPayload(const PayloadSpecification& payload) {
  if (payload.format().id == mqt::QPY_FORMAT_ID &&
      payload.format().encoding == PayloadEncoding::Binary &&
      payload.versionRange() &&
      payload.versionRange()->contains(llvm::VersionTuple(mqt::QPY_VERSION))) {
    return QDMI_PROGRAM_FORMAT_QPY;
  }
  const auto output = payload.compilerOutput();
  if (!output) {
    return createStringError(
        std::errc::invalid_argument,
        "MQT Core cannot emit the selected payload format");
  }
  const bool binary = payload.format().encoding == PayloadEncoding::Binary;
  switch (*output) {
  case ProgramFormat::OpenQASM2:
    return QDMI_PROGRAM_FORMAT_QASM2;
  case ProgramFormat::OpenQASM3:
    return QDMI_PROGRAM_FORMAT_QASM3;
  case ProgramFormat::IQMJSON:
    return QDMI_PROGRAM_FORMAT_IQMJSON;
  case ProgramFormat::QIRBase:
    return binary ? QDMI_PROGRAM_FORMAT_QIRBASEMODULE
                  : QDMI_PROGRAM_FORMAT_QIRBASESTRING;
  case ProgramFormat::QIRAdaptive:
    return binary ? QDMI_PROGRAM_FORMAT_QIRADAPTIVEMODULE
                  : QDMI_PROGRAM_FORMAT_QIRADAPTIVESTRING;
  default:
    llvm_unreachable("PayloadSpecification accepted a non-executable format");
  }
}

Expected<PayloadSpecification>
payloadSpecificationForProgramFormat(QDMI_Program_Format format) {
  const auto encoding = qdmi::isBinaryProgramFormat(format)
                            ? PayloadEncoding::Binary
                            : PayloadEncoding::Text;
  switch (format) {
  case QDMI_PROGRAM_FORMAT_QPY:
    return PayloadSpecification::create(
        {
            .id = mqt::QPY_FORMAT_ID.str(),
            .version = std::to_string(mqt::QPY_VERSION),
            .encoding = PayloadEncoding::Binary,
        },
        {
            {.id = ProgramCapability::FORWARD_BRANCHING.str()},
            {.id = ProgramCapability::COUNTED_ITERATION.str()},
            {.id = ProgramCapability::CONDITIONAL_LOOP.str()},
            {.id = ProgramCapability::MULTIWAY_BRANCHING.str()},
            {.id = ProgramCapability::CLASSICAL_ASSIGNMENT.str()},
        });
  case QDMI_PROGRAM_FORMAT_IQMJSON:
    return PayloadSpecification::forProgramFormat(ProgramFormat::IQMJSON,
                                                  encoding);
  case QDMI_PROGRAM_FORMAT_QASM2:
    return PayloadSpecification::forProgramFormat(ProgramFormat::OpenQASM2,
                                                  encoding);
  case QDMI_PROGRAM_FORMAT_QASM3:
    return PayloadSpecification::forProgramFormat(ProgramFormat::OpenQASM3,
                                                  encoding);
  case QDMI_PROGRAM_FORMAT_QIRBASEMODULE:
  case QDMI_PROGRAM_FORMAT_QIRBASESTRING:
    return PayloadSpecification::forProgramFormat(ProgramFormat::QIRBase,
                                                  encoding);
  case QDMI_PROGRAM_FORMAT_QIRADAPTIVEMODULE:
  case QDMI_PROGRAM_FORMAT_QIRADAPTIVESTRING:
    return PayloadSpecification::forProgramFormat(ProgramFormat::QIRAdaptive,
                                                  encoding);
  default:
    return createStringError(
        std::make_error_code(std::errc::invalid_argument),
        "MQT compiler cannot emit the requested QDMI program format");
  }
}

Expected<PayloadSpecification>
parsePayloadCapabilities(StringRef text, const PayloadSpecification& baseline) {
  const auto unreported = [&] {
    std::vector<ProgramCapability> capabilities;
    for (const auto& capability : baseline.capabilities()) {
      if (!isControlFlowCapability(capability.id) &&
          capability.id != "qir.writable-results") {
        capabilities.push_back(capability);
      }
    }
    return PayloadSpecification::create(baseline.format(),
                                        std::move(capabilities));
  };
  text = metadataText(text);
  constexpr StringLiteral schema = "mqt.payload-capabilities.v1";
  if (!text.contains(schema)) {
    return unreported();
  }
  const auto invalid = [] {
    return createStringError("Invalid mqt.payload-capabilities.v1 metadata");
  };
  auto parsed = llvm::json::parse(text);
  if (!parsed) {
    return parsed.takeError();
  }
  const auto* object = parsed->getAsObject();
  if (object == nullptr) {
    return invalid();
  }
  if (object->getString("schema") != schema) {
    return unreported();
  }
  const auto* entries = object->getArray("capabilities");
  if (entries == nullptr) {
    return invalid();
  }
  std::vector<ProgramCapability> capabilities;
  for (const auto& entry : *entries) {
    const auto* fields = entry.getAsObject();
    if (fields == nullptr) {
      return invalid();
    }
    const auto id = fields->getString("id");
    if (!id || id->empty()) {
      return invalid();
    }
    ProgramCapability capability{.id = id->str()};
    if (const auto* value = fields->get("value")) {
      const auto integer = value->getAsUINT64();
      if (!integer) {
        return invalid();
      }
      capability.value = *integer;
    }
    if (const auto* value = fields->get("constraints")) {
      const auto* constraints = value->getAsObject();
      if (constraints == nullptr) {
        return invalid();
      }
      for (const auto& [name, limit] : *constraints) {
        const auto integer = limit.getAsUINT64();
        if (!integer) {
          return invalid();
        }
        if ((name.str() == ProgramConstraint::REQUIRES_REGISTER_EQUALITY ||
             name.str() == ProgramConstraint::UNITARY_ONLY_BRANCHES) &&
            *integer != 1U) {
          return invalid();
        }
        capability.constraints.push_back({.id = name.str(), .value = *integer});
      }
    }
    capabilities.push_back(std::move(capability));
  }
  auto reported = PayloadSpecification::create(baseline.format(),
                                               std::move(capabilities), true);
  if (!reported) {
    return reported.takeError();
  }
  return baseline.restrictCapabilities(*reported);
}

static bool canEmitVersion(QDMI_Program_Format format, uint32_t version) {
  switch (format) {
  case QDMI_PROGRAM_FORMAT_QASM2:
    return version == QDMI_MAKE_VERSION(2, 0, 0);
  case QDMI_PROGRAM_FORMAT_QASM3:
    return version == QDMI_MAKE_VERSION(3, 0, 0) ||
           version == QDMI_MAKE_VERSION(3, 1, 0);
  case QDMI_PROGRAM_FORMAT_QIRBASESTRING:
  case QDMI_PROGRAM_FORMAT_QIRBASEMODULE:
  case QDMI_PROGRAM_FORMAT_QIRADAPTIVESTRING:
  case QDMI_PROGRAM_FORMAT_QIRADAPTIVEMODULE:
    return version == QDMI_MAKE_VERSION(2, 0, 0) ||
           version == QDMI_MAKE_VERSION(2, 1, 0);
  case QDMI_PROGRAM_FORMAT_QPY:
    return version == QDMI_MAKE_VERSION(mqt::QPY_VERSION, 0, 0);
  default:
    return false;
  }
}

// An omitted list leaves the exporter's defaults intact. A list with no
// common member rules out this format.
static bool selectProgramVersion(
    QDMI_Program_Format format, ArrayRef<QDMI_Program_Capability> report,
    std::optional<llvm::VersionTuple>& selected,
    const std::optional<mqt::PayloadVersionRange>& required = std::nullopt) {
  bool listed = false;
  selected.reset();
  for (const auto& entry : report) {
    if (entry.format != format ||
        entry.kind != QDMI_PROGRAM_CAPABILITY_VERSION) {
      continue;
    }
    listed = true;
    if (!canEmitVersion(format, entry.value)) {
      continue;
    }
    const llvm::VersionTuple version(QDMI_VERSION_MAJOR(entry.value),
                                     QDMI_VERSION_MINOR(entry.value),
                                     QDMI_VERSION_PATCH(entry.value));
    if ((!required || required->contains(version)) &&
        (!selected || version > *selected)) {
      selected = version;
    }
  }
  return !listed || selected.has_value();
}

static Expected<PayloadSpecification>
applyProgramCapabilities(QDMI_Program_Format format,
                         const PayloadSpecification& baseline,
                         ArrayRef<QDMI_Program_Capability> report,
                         const std::optional<llvm::VersionTuple>& version) {
  const bool known = llvm::any_of(report, [&](const auto& entry) {
    return entry.format == format &&
           entry.kind != QDMI_PROGRAM_CAPABILITY_VERSION;
  });
  // Only intersect features the exporter can represent. Each kind describes
  // one feature, even when its constraints are interleaved with other records.
  static constexpr std::array FEATURES{
      std::pair{QDMI_PROGRAM_CAPABILITY_FORWARDBRANCHING,
                ProgramCapability::FORWARD_BRANCHING},
      std::pair{QDMI_PROGRAM_CAPABILITY_COUNTEDITERATION,
                ProgramCapability::COUNTED_ITERATION},
      std::pair{QDMI_PROGRAM_CAPABILITY_CONDITIONALLOOP,
                ProgramCapability::CONDITIONAL_LOOP},
      std::pair{QDMI_PROGRAM_CAPABILITY_MULTIWAYBRANCHING,
                ProgramCapability::MULTIWAY_BRANCHING},
      std::pair{QDMI_PROGRAM_CAPABILITY_CLASSICALASSIGNMENT,
                ProgramCapability::CLASSICAL_ASSIGNMENT},
  };
  std::vector<ProgramCapability> capabilities;
  for (const auto& [kind, id] : FEATURES) {
    if (format == QDMI_PROGRAM_FORMAT_QASM3 &&
        version == llvm::VersionTuple(3, 0) &&
        kind == QDMI_PROGRAM_CAPABILITY_MULTIWAYBRANCHING) {
      continue;
    }
    ProgramCapability capability{.id = id.str()};
    bool present = false;
    bool usable = true;
    for (const auto& entry : report) {
      if (entry.format != format || entry.kind != kind) {
        continue;
      }
      present = true;
      StringRef constraint;
      switch (entry.constraint) {
      case QDMI_PROGRAM_CONSTRAINT_NONE:
        continue;
      case QDMI_PROGRAM_CONSTRAINT_MAXNESTINGDEPTH:
        constraint = ProgramConstraint::MAX_NESTING_DEPTH;
        break;
      case QDMI_PROGRAM_CONSTRAINT_MAXITERATIONCOUNT:
        constraint = ProgramConstraint::MAX_ITERATION_COUNT;
        break;
      case QDMI_PROGRAM_CONSTRAINT_MAXCASECOUNT:
        constraint = ProgramConstraint::MAX_CASE_COUNT;
        break;
      default:
        usable = false;
        continue;
      }
      capability.constraints.push_back({
          .id = constraint.str(),
          .value = entry.value,
      });
    }
    if (present && usable) {
      capabilities.push_back(std::move(capability));
    }
  }
  auto reported = PayloadSpecification::create(baseline.format(),
                                               std::move(capabilities), known);
  if (!reported) {
    return reported.takeError();
  }
  auto restricted = baseline.restrictCapabilities(*reported);
  if (!version) {
    return restricted;
  }
  // A bare version denotes a ceiling. Pin both ends to the exact version.
  auto receiver = baseline.format();
  receiver.version =
      mqt::PayloadVersionRange{
          .lower = *version,
          .upper = version,
          .upperInclusive = true,
      }
          .str();
  return PayloadSpecification::create(
      std::move(receiver),
      {restricted.capabilities().begin(), restricted.capabilities().end()},
      known);
}

static Expected<TargetEnvironment> snapshotTargetEnvironment(
    const qdmi::Device& device, std::optional<QDMI_Program_Format> format,
    bool includeCalibration, bool requireSerializer,
    const std::optional<mqt::PayloadVersionRange>& required = std::nullopt) {
  auto supported = device.getSupportedProgramFormats();
  if (!supported) {
    return supported.takeError();
  }
  auto capabilities = device.getProgramCapabilities();
  if (!capabilities) {
    return capabilities.takeError();
  }
  ArrayRef<QDMI_Program_Capability> report =
      *capabilities ? ArrayRef<QDMI_Program_Capability>(**capabilities)
                    : ArrayRef<QDMI_Program_Capability>();
  std::optional<llvm::VersionTuple> version;
  const auto canSerialize = [requireSerializer](QDMI_Program_Format candidate) {
    return candidate != QDMI_PROGRAM_FORMAT_QPY || !requireSerializer ||
           getQPYExporter() != nullptr;
  };
  if (format) {
    if (!llvm::is_contained(*supported, *format)) {
      return createStringError(
          std::errc::invalid_argument,
          "Device does not support the requested program_format");
    }
    if (!canSerialize(*format)) {
      return createStringError(
          std::errc::not_supported,
          "QPY output requires the Python Qiskit bindings");
    }
    if (!selectProgramVersion(*format, report, version, required)) {
      return createStringError(std::errc::not_supported,
                               "Device and exporter have no common version for "
                               "the requested program_format");
    }
  } else {
    for (const auto candidate : PROGRAM_FORMAT_PREFERENCE) {
      if (llvm::is_contained(*supported, candidate) &&
          canSerialize(candidate) &&
          selectProgramVersion(candidate, report, version)) {
        format = candidate;
        break;
      }
    }
    if (!format) {
      return createStringError(
          std::errc::invalid_argument,
          "Device has no supported compiler payload or compatible version; "
          "hardware-only models require an explicit "
          "compiler target and output");
    }
  }
  auto payload = payloadSpecificationForProgramFormat(*format);
  if (!payload) {
    return payload.takeError();
  }
  if (*capabilities) {
    payload = applyProgramCapabilities(*format, *payload, report, version);
  } else {
    auto metadata = device.queryCustomProperty<std::vector<std::byte>>(
        qdmi::CustomProperty::Custom3);
    if (!metadata) {
      return metadata.takeError();
    }
    payload = parsePayloadCapabilities(metadataText(*metadata), *payload);
  }
  if (!payload) {
    return payload.takeError();
  }
  auto target = snapshotCompilerTarget(device, includeCalibration,
                                       *format == QDMI_PROGRAM_FORMAT_IQMJSON);
  if (!target) {
    return target.takeError();
  }
  return TargetEnvironment(*target, std::move(*payload));
}

Expected<TargetEnvironment>
targetEnvironmentFromDevice(const qdmi::Device& device,
                            std::optional<QDMI_Program_Format> format) {
  return snapshotTargetEnvironment(device, format, /*includeCalibration=*/true,
                                   /*requireSerializer=*/true);
}

Expected<TargetEnvironment>
inspectTargetEnvironment(const qdmi::Device& device,
                         std::optional<QDMI_Program_Format> format,
                         bool includeCalibration) {
  return snapshotTargetEnvironment(device, format, includeCalibration,
                                   /*requireSerializer=*/false);
}

static Error
validateHardwareCompatibility(const TargetEnvironment& compiled,
                              const TargetEnvironment& destination) {
  const auto& lhs = compiled.target();
  const auto& rhs = destination.target();
  // Programs compiled from this snapshot or one of its copies match by
  // construction.
  if (lhs.sharesSnapshot(rhs)) {
    return Error::success();
  }
  if (lhs.siteIds() != rhs.siteIds()) {
    return incompatible("ordered site mapping differs");
  }
  if (compiled.payloadSpecification().compilerOutput() ==
          ProgramFormat::IQMJSON &&
      !std::ranges::equal(
          lhs.sites(), rhs.sites(),
          [](const auto& a, const auto& b) { return a.name() == b.name(); })) {
    return incompatible("site name mapping differs");
  }
  // An explicit routing edge represents both directions. An all-to-all
  // snapshot omits the edge list.
  const bool sameConnectivity =
      lhs.connectivityKind() == rhs.connectivityKind()
          ? lhs.couplings() == rhs.couplings()
          : qdmi::detail::coversAllPlacements(
                lhs.numSites(), 2,
                2 * std::max(lhs.couplings().size(), rhs.couplings().size()));
  if (!sameConnectivity) {
    return incompatible("connectivity differs");
  }
  const auto& lhsUnit = lhs.durationUnit();
  const auto& rhsUnit = rhs.durationUnit();
  if (lhsUnit.has_value() != rhsUnit.has_value() ||
      (lhsUnit && (lhsUnit->unit() != rhsUnit->unit() ||
                   lhsUnit->scaleFactor() != rhsUnit->scaleFactor()))) {
    return incompatible("duration units differ");
  }
  if (lhs.nativeOperationsKind() != rhs.nativeOperationsKind() ||
      !std::ranges::is_permutation(lhs.operations(), rhs.operations(),
                                   [&](const auto& a, const auto& b) {
                                     return sameOperation(lhs, a, b);
                                   })) {
    return incompatible("native operations or ordered applicability differ");
  }
  return Error::success();
}

Error validateTargetCompatibility(const TargetEnvironment& compiled,
                                  const TargetEnvironment& destination) {
  if (auto error = validateHardwareCompatibility(compiled, destination)) {
    return error;
  }
  const auto& a = compiled.payloadSpecification();
  const auto& b = destination.payloadSpecification();
  const bool versionsCompatible =
      a.versionRange() && b.versionRange()
          ? a.versionRange()->isSubsetOf(*b.versionRange())
          : a.versionRange() == b.versionRange();
  if (a.format().id != b.format().id ||
      a.format().profile != b.format().profile ||
      a.format().encoding != b.format().encoding || !versionsCompatible ||
      !llvm::all_of(a.capabilities(), [&](const auto& capability) {
        return llvm::any_of(b.capabilities(), [&](const auto& supported) {
          return supportsCapability(capability, supported);
        });
      })) {
    return incompatible("payload format or capabilities differ");
  }
  return Error::success();
}

CompiledProgram::CompiledProgram(TargetEnvironment environment,
                                 std::string payload,
                                 QDMI_Program_Format format,
                                 std::optional<ResultLayout> resultLayout,
                                 std::optional<size_t> resultWidth)
    : environment_(std::move(environment)), payload_(std::move(payload)),
      format_(format), resultLayout_(std::move(resultLayout)),
      resultWidth_(resultWidth) {}

static Expected<std::string> serializeQIR(QIRProgram program,
                                          QDMI_Program_Format format) {
  auto entryPoint = qir::getMainFunction(program.module());
  if (!entryPoint || entryPoint.isVarArg() ||
      entryPoint.getNumArguments() != 0 ||
      !entryPoint.getFunctionType().getReturnType().isInteger(64)) {
    return createStringError(
        std::errc::invalid_argument,
        "Compiled QDMI QIR requires an i64 () entry point");
  }
  const auto context = program.context();
  CompilerDiagnostics diagnostics(context.get());
  if (qdmi::isBinaryProgramFormat(format)) {
    std::string bytes;
    llvm::raw_string_ostream stream(bytes);
    if (succeeded(std::move(program).intoBitcode(stream))) {
      return bytes;
    }
  } else if (auto source = std::move(program).intoLLVMIR(); succeeded(source)) {
    return std::move(*source);
  }
  return diagnostics.takeError(
      std::make_error_code(std::errc::invalid_argument));
}

Expected<CompiledProgram>
CompiledProgram::compile(CompilerInput program,
                         const TargetEnvironment& environment,
                         const CompilationOptions& options) {
  if (!environment.target().hasDeviceConstraints()) {
    return createStringError(std::errc::invalid_argument,
                             "Executable programs require a device target");
  }
  return withActionTrace<CompiledProgram>(
      program, options,
      [&](const CompilationOptions& stepOptions) -> Expected<CompiledProgram> {
        auto native = runDefaultPipeline(std::move(program), ProgramFormat::QC,
                                         environment, stepOptions);
        if (!native) {
          return native.takeError();
        }
        // Target compilation attached the environment.
        return serializeAttached(std::move(std::get<QCProgram>(*native)),
                                 environment, stepOptions);
      });
}

// Some payload formats and barriers accept any static site, so reject sites
// outside the target once before serialization.
static Error checkPhysicalSites(ModuleOp moduleOp,
                                const CompilerTarget& target) {
  std::string message;
  moduleOp.walk([&](qc::StaticOp wire) {
    if (target.vertexForSite(
            static_cast<CompilerTarget::SiteId>(wire.getIndex()))) {
      return WalkResult::advance();
    }
    llvm::raw_string_ostream stream(message);
    if (!isa<UnknownLoc>(wire.getLoc())) {
      stream << wire.getLoc() << ": ";
    }
    stream << "target does not contain physical site " << wire.getIndex();
    return WalkResult::interrupt();
  });
  return message.empty()
             ? Error::success()
             : createStringError(
                   std::make_error_code(std::errc::invalid_argument), message);
}

Expected<CompiledProgram>
CompiledProgram::serialize(QCProgram program,
                           const TargetEnvironment& environment,
                           const CompilationOptions& options) {
  if (!environment.target().hasDeviceConstraints()) {
    return createStringError(std::errc::invalid_argument,
                             "Executable programs require a device target");
  }
  if (auto error = checkPhysicalSites(program.module(), environment.target())) {
    return std::move(error);
  }
  attachTargetEnvironment(program.module(), environment);
  return serializeAttached(std::move(program), environment, options);
}

Expected<CompiledProgram>
CompiledProgram::serializeAttached(QCProgram program,
                                   const TargetEnvironment& environment,
                                   const CompilationOptions& options) {
  auto format = qdmiFormatForPayload(environment.payloadSpecification());
  if (!format) {
    return format.takeError();
  }
  const auto output = environment.payloadSpecification().compilerOutput();
  const bool openQASM =
      output == ProgramFormat::OpenQASM2 || output == ProgramFormat::OpenQASM3;
  const auto context = program.context();
  CompilerDiagnostics diagnostics(context.get());
  // Native cleanup preserves physical site IDs and their recorded layout.
  const auto prepare = [&](OpPassManager& pm) {
    if (output) {
      // Drop phase-only computations before checking payload control flow
      // and terminal readout, even when QIR conversion follows later.
      populateExportPreparationPipeline(
          pm, *output, environment.dropsGlobalPhases(), *context);
    }
    if (openQASM) {
      // OpenQASM preparation owns memory promotion and phase handling.
      populateQCStructuralCleanupPipeline(pm);
    } else {
      populateQCCleanupPipeline(pm);
    }
    if (mayContain<BranchOpInterface, RegionBranchOpInterface>(
            program.module())) {
      pm.addPass(mqt::createLegalizeControlFlow());
    }
  };
  if (failed(runWithPassManager(program.module(), prepare,
                                "failed to prepare native QC", options,
                                true))) {
    return diagnostics.takeError(
        std::make_error_code(std::errc::invalid_argument));
  }
  auto entry = mqt::getEntryPoint(program.module());
  std::optional<size_t> resultWidth = 0;
  for (auto type : entry.getResultTypes()) {
    if (auto reg = dyn_cast<cbit::RegisterType>(type)) {
      *resultWidth += reg.getWidth();
    } else if (type.isInteger(1)) {
      ++*resultWidth;
    } else {
      resultWidth.reset();
      break;
    }
  }
  std::optional<ResultLayout> layout;
  auto normalized = normalizeTerminalReadout(entry);
  if (!normalized) {
    return normalized.takeError();
  }
  if (*normalized && !(*normalized)->isIdentity()) {
    layout = std::move(**normalized);
  }
  Expected<std::string> payload = [&]() -> Expected<std::string> {
    if (*format == QDMI_PROGRAM_FORMAT_QPY) {
      const auto exporter = getQPYExporter();
      if (exporter == nullptr) {
        return createStringError(
            std::make_error_code(std::errc::not_supported),
            "QPY output requires the Python Qiskit bindings");
      }
      return exporter(std::move(program));
    }
    // qdmiFormatForPayload accepted the format, so the compiler emits it.
    size_t extraBits = 0;
    auto exported =
        finishQCExport(std::move(program), *output, environment, options,
                       resultWidth && !*normalized ? &extraBits : nullptr);
    if (failed(exported)) {
      return diagnostics.takeError(
          std::make_error_code(std::errc::invalid_argument));
    }
    if (auto* source = std::get_if<OpenQASMProgram>(&*exported)) {
      if (extraBits != 0) {
        layout.emplace();
        layout->rawWidth = *resultWidth + extraBits;
        layout->bits.resize(*resultWidth);
        std::iota(layout->bits.begin(), layout->bits.end(), size_t{0});
      }
      return std::move(*source).intoSource();
    }
    if (auto* json = std::get_if<IQMJSONProgram>(&*exported)) {
      return std::move(*json).intoSource();
    }
    return serializeQIR(std::move(std::get<QIRProgram>(*exported)), *format);
  }();
  if (!payload) {
    return payload.takeError();
  }
  return CompiledProgram(environment, std::move(*payload), *format,
                         std::move(layout), resultWidth);
}

Expected<CompiledProgram>
CompiledProgram::serialize(QCProgram program, const qdmi::Device& device,
                           std::optional<QDMI_Program_Format> format) {
  auto environment = snapshotTargetEnvironment(
      device, format, /*includeCalibration=*/false, /*requireSerializer=*/true);
  if (!environment) {
    return environment.takeError();
  }
  return serialize(std::move(program), *environment);
}

Expected<CompiledProgram>
compileProgram(CompilerInput program, const qdmi::Device& device,
               std::optional<QDMI_Program_Format> format,
               const CompilationOptions& options) {
  auto environment = targetEnvironmentFromDevice(device, format);
  if (!environment) {
    return environment.takeError();
  }
  return CompiledProgram::compile(std::move(program), *environment, options);
}

static Expected<qdmi::Job>
requireSubmission(Expected<std::optional<qdmi::Job>> submitted) {
  if (!submitted) {
    return submitted.takeError();
  }
  if (!*submitted) {
    return createStringError(
        "Device declined the compiled program before submission");
  }
  return std::move(**submitted);
}

Expected<std::optional<QDMI_Program_Format>>
detectQIRFormat(const StringRef payload, const bool otherText) {
  const bool binary =
      llvm::identify_magic(payload) == llvm::file_magic::bitcode;
  llvm::LLVMContext context;
  llvm::SMDiagnostic diagnostic;
  const auto module = llvm::getLazyIRModule(
      llvm::MemoryBuffer::getMemBuffer(payload, "<qir>", false), diagnostic,
      context);
  if (!module) {
    if (otherText && !binary) {
      return std::nullopt;
    }
    std::string message;
    llvm::raw_string_ostream stream(message);
    diagnostic.print("qir", stream);
    return createStringError(std::make_error_code(std::errc::invalid_argument),
                             message);
  }
  std::optional<QDMI_Program_Format> format;
  for (const auto& function : *module) {
    if (!function.hasFnAttribute(::qir::ENTRY_POINT_ATTR)) {
      continue;
    }
    if (format) {
      return createStringError(
          std::make_error_code(std::errc::invalid_argument),
          "QIR requires exactly one entry point");
    }
    const auto attribute = function.getFnAttribute(::qir::QIR_PROFILES_ATTR);
    const auto profile = attribute.isStringAttribute()
                             ? attribute.getValueAsString()
                             : StringRef{};
    if (profile == StringRef(::qir::BASE_PROFILE)) {
      format = binary ? QDMI_PROGRAM_FORMAT_QIRBASEMODULE
                      : QDMI_PROGRAM_FORMAT_QIRBASESTRING;
    } else if (profile == StringRef(::qir::ADAPTIVE_PROFILE)) {
      format = binary ? QDMI_PROGRAM_FORMAT_QIRADAPTIVEMODULE
                      : QDMI_PROGRAM_FORMAT_QIRADAPTIVESTRING;
    } else {
      return createStringError(
          std::make_error_code(std::errc::invalid_argument),
          "QIR entry point requires a Base or Adaptive profile");
    }
  }
  if (!format) {
    return createStringError(std::make_error_code(std::errc::invalid_argument),
                             "QIR requires exactly one entry point");
  }
  return format;
}

Expected<qdmi::Job> submitProgram(const qdmi::Device& device,
                                  const CompiledProgram& program,
                                  const qdmi::JobParameters& parameters,
                                  const TargetEnvironment* destination) {
  return requireSubmission(
      trySubmitPrograms(device, {&program}, parameters, destination));
}

Expected<qdmi::Job> submitProgram(const qdmi::Device& device,
                                  CompilerInput program,
                                  const qdmi::JobParameters& parameters,
                                  std::optional<QDMI_Program_Format> format,
                                  const CompilationOptions& options) {
  auto compiled = compileProgram(std::move(program), device, format, options);
  if (!compiled) {
    return compiled.takeError();
  }
  if (compiled->resultLayout()) {
    return createStringError(std::errc::invalid_argument,
                             "Compile explicitly and retain the result layout "
                             "before submitting this program");
  }
  return submitProgram(device, *compiled, parameters, &compiled->environment());
}

// A newly queried destination is owned by the caller. A retained destination
// only needs validating, so submission can reuse it without copying it.
static Expected<std::optional<TargetEnvironment>>
checkProgramSubmission(const qdmi::Device& device,
                       ArrayRef<const CompiledProgram*> programs,
                       const TargetEnvironment* destination) {
  if (programs.empty() || llvm::is_contained(programs, nullptr)) {
    return llvm::createStringError(
        std::make_error_code(std::errc::invalid_argument),
        "A program batch requires non-null programs");
  }
  const auto format = programs.front()->programFormat();
  std::optional<TargetEnvironment> snapshot;
  if (destination == nullptr) {
    // A device can accept the compiled version and prefer a newer one for
    // fresh compilations. Revalidate the version that was actually selected.
    const auto& payload =
        programs.front()->environment().payloadSpecification();
    auto environment = snapshotTargetEnvironment(
        device, format, /*includeCalibration=*/false,
        /*requireSerializer=*/false, payload.versionRange());
    if (!environment) {
      return environment.takeError();
    }
    snapshot = std::move(*environment);
    destination = &*snapshot;
  }
  for (const auto* program : programs) {
    if (program->programFormat() != format) {
      return llvm::createStringError(
          std::make_error_code(std::errc::invalid_argument),
          "A program batch must use the same payload format");
    }
    if (auto error =
            validateTargetCompatibility(program->environment(), *destination)) {
      return error;
    }
  }
  return snapshot;
}

Expected<TargetEnvironment>
prepareProgramSubmission(const qdmi::Device& device,
                         ArrayRef<const CompiledProgram*> programs,
                         const TargetEnvironment* destination) {
  auto snapshot = checkProgramSubmission(device, programs, destination);
  if (!snapshot) {
    return snapshot.takeError();
  }
  if (*snapshot) {
    return std::move(**snapshot);
  }
  return *destination;
}

llvm::Expected<std::optional<qdmi::Job>>
trySubmitPrograms(const qdmi::Device& device,
                  ArrayRef<const CompiledProgram*> programs,
                  const qdmi::JobParameters& parameters,
                  const TargetEnvironment* destination) {
  auto prepared = checkProgramSubmission(device, programs, destination);
  if (!prepared) {
    return prepared.takeError();
  }
  const auto format = programs.front()->programFormat();
  SmallVector<std::span<const std::byte>, 1> payloads;
  payloads.reserve(programs.size());
  for (const auto* program : programs) {
    auto bytes = qdmi::detail::programBytes(program->payload(), format);
    if (!bytes) {
      return bytes.takeError();
    }
    payloads.push_back(*bytes);
  }
  return device.trySubmitJob(payloads, format, parameters);
}

} // namespace mlir
