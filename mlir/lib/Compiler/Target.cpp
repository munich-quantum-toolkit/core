/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "mqt/Compiler/Target.h"

#include "mqt/Dialect/MQT/IR/MQTAttributes.h"
#include "mqt/Dialect/MQT/Utils/ConstantFolding.h"
#include "mqt/Dialect/MQT/Utils/Modifiers.h"
#include "mqt/Dialect/MQT/Utils/Parameters.h"
#include "mqt/Dialect/QC/Translation/StandardGate.h"
#include "mqt/Dialect/QCO/IR/QCOInterfaces.h"
#include "mqt/Dialect/QCO/IR/QCOOps.h"

#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/Operation.h"
#include "mlir/Support/LLVM.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/SmallBitVector.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/SmallVectorExtras.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/ADT/StringSwitch.h"
#include "llvm/Support/CheckedArithmetic.h"
#include "llvm/Support/Error.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <mutex>
#include <numbers>
#include <optional>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

namespace mlir {
namespace {

using GateKind = CompilerTarget::GateKind;
using SiteId = CompilerTarget::SiteId;

/// The standard gate, with named controls, that realizes a gate kind.
struct GateSpecification {
  GateKind kind{};
  qc::StandardGate gate{};
  size_t numControls = 0;
};

constexpr std::array GATE_SPECIFICATIONS{
    GateSpecification{GateKind::U, qc::StandardGate::U},
    GateSpecification{GateKind::X, qc::StandardGate::X},
    GateSpecification{GateKind::SX, qc::StandardGate::SX},
    GateSpecification{GateKind::RZ, qc::StandardGate::RZ},
    GateSpecification{GateKind::RX, qc::StandardGate::RX},
    GateSpecification{GateKind::RY, qc::StandardGate::RY},
    GateSpecification{GateKind::R, qc::StandardGate::R},
    GateSpecification{GateKind::RXX, qc::StandardGate::RXX},
    GateSpecification{GateKind::RYY, qc::StandardGate::RYY},
    GateSpecification{GateKind::RZX, qc::StandardGate::RZX},
    GateSpecification{GateKind::RZZ, qc::StandardGate::RZZ},
    GateSpecification{GateKind::SQRTISWAP, qc::StandardGate::XXPlusYY},
    GateSpecification{GateKind::ISWAP, qc::StandardGate::iSWAP},
    GateSpecification{GateKind::CZ, qc::StandardGate::Z, 1},
    GateSpecification{GateKind::CX, qc::StandardGate::X, 1},
    GateSpecification{GateKind::ECR, qc::StandardGate::ECR},
    GateSpecification{GateKind::CP, qc::StandardGate::P, 1},
};

} // namespace

/// Return whether targets may name controlled forms of `op`, such as `cx`.
[[nodiscard]] static bool isStandardGate(Operation* op) {
  return isa<qco::GPhaseOp
#define MQT_GATE(KEY, NAME, GETTER, TARGETS, PARAMS, SUFFIX, CTL_SUFFIX)       \
  , qco::KEY##Op
#include "mqt/Conversion/GateTable.def"
             >(op);
}

[[nodiscard]] static const GateSpecification& gateSpecification(GateKind gate) {
  // NOLINTNEXTLINE(readability-qualified-auto): portable iterator type.
  const auto specification =
      std::ranges::find(GATE_SPECIFICATIONS, gate, &GateSpecification::kind);
  assert(specification != GATE_SPECIFICATIONS.end() &&
         "unknown compiler target gate");
  return *specification;
}

/// Fixed parameters must admit the entangler used by native synthesis.
static std::optional<double> synthesisParameter(GateKind gate,
                                                size_t parameter) {
  if (gate == GateKind::RXX || gate == GateKind::RYY || gate == GateKind::RZX ||
      gate == GateKind::RZZ) {
    return std::numbers::pi / 2.;
  }
  if (gate == GateKind::CP) {
    return std::numbers::pi;
  }
  if (gate == GateKind::SQRTISWAP) {
    return nativeGateAlias("sqrt_iswap")->parameters[parameter];
  }
  return std::nullopt;
}

[[nodiscard]] static llvm::Error invalidTarget(const Twine& message) {
  return llvm::createStringError(
      std::make_error_code(std::errc::invalid_argument), message);
}

[[nodiscard]] static llvm::Error
validatePositiveCoherenceTime(std::optional<uint64_t> time,
                              StringRef description) {
  if (time && *time == 0) {
    return invalidTarget(description + " must be positive");
  }
  return llvm::Error::success();
}

[[nodiscard]] static llvm::Error
validateFidelity(std::optional<double> fidelity, StringRef description) {
  if (fidelity &&
      (!std::isfinite(*fidelity) || *fidelity < 0. || *fidelity > 1.)) {
    return invalidTarget(description + " must be finite and in [0, 1]");
  }
  return llvm::Error::success();
}

CompilerTarget::Connectivity CompilerTarget::Connectivity::allToAll() {
  return {Kind::AllToAll, {}};
}

CompilerTarget::Connectivity
CompilerTarget::Connectivity::fromCouplings(ArrayRef<Coupling> couplings) {
  return {Kind::Explicit, couplings};
}

CompilerTarget::Connectivity::Kind
CompilerTarget::Connectivity::kind() const noexcept {
  return kind_;
}

ArrayRef<CompilerTarget::Coupling>
CompilerTarget::Connectivity::couplings() const noexcept {
  return couplings_;
}

CompilerTarget::Connectivity::Connectivity(Kind kind,
                                           ArrayRef<Coupling> couplings)
    : kind_(kind), couplings_(couplings) {}

[[nodiscard]] static llvm::Expected<std::vector<CompilerTarget::Site>>
makeDenseSites(size_t numSites) {
  if (numSites == 0) {
    return invalidTarget("Compiler target must contain at least one site");
  }
  constexpr auto maxNumSites =
      static_cast<uintmax_t>(std::numeric_limits<int64_t>::max()) + 1;
  if (static_cast<uintmax_t>(numSites) > maxNumSites) {
    return invalidTarget(
        "Compiler target site count exceeds the nonnegative i64 site domain");
  }

  std::vector<CompilerTarget::Site> sites;
  sites.reserve(numSites);
  for (size_t id = 0; id < numSites; ++id) {
    auto site = CompilerTarget::Site::create(static_cast<SiteId>(id));
    if (!site) {
      return site.takeError();
    }
    sites.emplace_back(std::move(*site));
  }
  return sites;
}

llvm::Expected<CompilerTarget::DurationUnit>
CompilerTarget::DurationUnit::create(std::string unit, double scaleFactor) {
  if (StringRef(unit).trim().empty()) {
    return invalidTarget("Compiler target duration unit must not be empty");
  }
  if (!std::isfinite(scaleFactor) || scaleFactor <= 0.) {
    return invalidTarget(
        "Compiler target duration scale factor must be positive and finite");
  }
  return DurationUnit(std::move(unit), scaleFactor);
}

CompilerTarget::DurationUnit::DurationUnit(std::string unit, double scaleFactor)
    : unit_(std::move(unit)), scaleFactor_(scaleFactor) {}

StringRef CompilerTarget::DurationUnit::unit() const noexcept { return unit_; }

std::optional<double> CompilerTarget::DurationUnit::seconds() const noexcept {
  // QDMI uses case-sensitive ASCII symbols for SI units of time.
  const auto seconds = llvm::StringSwitch<double>(unit_)
                           .Case("qs", 1e-30)
                           .Case("rs", 1e-27)
                           .Case("ys", 1e-24)
                           .Case("zs", 1e-21)
                           .Case("as", 1e-18)
                           .Case("fs", 1e-15)
                           .Case("ps", 1e-12)
                           .Case("ns", 1e-9)
                           .Case("us", 1e-6)
                           .Case("ms", 1e-3)
                           .Case("cs", 1e-2)
                           .Case("ds", 1e-1)
                           .Case("s", 1.)
                           .Case("das", 1e1)
                           .Case("hs", 1e2)
                           .Case("ks", 1e3)
                           .Case("Ms", 1e6)
                           .Case("Gs", 1e9)
                           .Case("Ts", 1e12)
                           .Case("Ps", 1e15)
                           .Case("Es", 1e18)
                           .Case("Zs", 1e21)
                           .Case("Ys", 1e24)
                           .Case("Rs", 1e27)
                           .Case("Qs", 1e30)
                           .Default(0.);
  const auto tick = seconds * scaleFactor_;
  return tick > 0. && std::isfinite(tick) ? std::optional(tick) : std::nullopt;
}

double CompilerTarget::DurationUnit::scaleFactor() const noexcept {
  return scaleFactor_;
}

llvm::Expected<CompilerTarget::Site>
CompilerTarget::Site::create(SiteId id, std::optional<std::string> name,
                             std::optional<uint64_t> t1,
                             std::optional<uint64_t> t2) {
  if (id < 0) {
    return invalidTarget("Compiler target site ID must be nonnegative");
  }
  if (name && name->empty()) {
    return invalidTarget(
        "Compiler target site name must not be empty when present");
  }
  if (auto error =
          validatePositiveCoherenceTime(t1, "Compiler target site T1")) {
    return std::move(error);
  }
  if (auto error =
          validatePositiveCoherenceTime(t2, "Compiler target site T2")) {
    return std::move(error);
  }
  return Site(id, std::move(name), t1, t2);
}

CompilerTarget::Site::Site(SiteId id, std::optional<std::string> name,
                           std::optional<uint64_t> t1,
                           std::optional<uint64_t> t2)
    : id_(id), name_(std::move(name)), t1_(t1), t2_(t2) {}

CompilerTarget::SiteId CompilerTarget::Site::id() const noexcept { return id_; }

std::optional<StringRef> CompilerTarget::Site::name() const noexcept {
  if (!name_) {
    return std::nullopt;
  }
  return *name_;
}

std::optional<uint64_t> CompilerTarget::Site::t1() const noexcept {
  return t1_;
}

std::optional<uint64_t> CompilerTarget::Site::t2() const noexcept {
  return t2_;
}

llvm::Expected<CompilerTarget::SiteTuple>
CompilerTarget::SiteTuple::create(ArrayRef<SiteId> sites,
                                  std::optional<uint64_t> duration,
                                  std::optional<double> fidelity) {
  llvm::SmallDenseSet<SiteId> uniqueSites;
  for (const auto site : sites) {
    if (site < 0) {
      return invalidTarget(
          "Compiler target site tuple contains a negative site ID");
    }
    if (!uniqueSites.insert(site).second) {
      return invalidTarget(
          "Compiler target site tuple contains a duplicate site");
    }
  }
  if (auto error =
          validateFidelity(fidelity, "Compiler target site-tuple fidelity")) {
    return std::move(error);
  }
  return SiteTuple(sites, duration, fidelity);
}

CompilerTarget::SiteTuple::SiteTuple(ArrayRef<SiteId> sites,
                                     std::optional<uint64_t> duration,
                                     std::optional<double> fidelity)
    : sites_(sites), duration_(duration), fidelity_(fidelity) {}

ArrayRef<SiteId> CompilerTarget::SiteTuple::sites() const noexcept {
  return sites_;
}

std::optional<uint64_t> CompilerTarget::SiteTuple::duration() const noexcept {
  return duration_;
}

std::optional<double> CompilerTarget::SiteTuple::fidelity() const noexcept {
  return fidelity_;
}

CompilerTarget::OperationCapability::Arity
CompilerTarget::OperationCapability::Arity::fixed(size_t value) noexcept {
  return {Kind::Fixed, value};
}

CompilerTarget::OperationCapability::Arity
CompilerTarget::OperationCapability::Arity::variadic(size_t minimum) noexcept {
  return {Kind::Variadic, minimum};
}

CompilerTarget::OperationCapability::Arity::Kind
CompilerTarget::OperationCapability::Arity::kind() const noexcept {
  return kind_;
}

size_t CompilerTarget::OperationCapability::Arity::value() const noexcept {
  return value_;
}

bool CompilerTarget::OperationCapability::Arity::accepts(
    size_t width) const noexcept {
  return kind_ == Kind::Variadic ? width >= value_ : width == value_;
}

CompilerTarget::OperationCapability::Arity::Arity(Kind kind,
                                                  size_t value) noexcept
    : kind_(kind), value_(value) {}

llvm::Expected<CompilerTarget::OperationCapability>
CompilerTarget::OperationCapability::create(
    std::string name, size_t arity, size_t numParameters,
    std::vector<SiteTuple> siteTuples, std::optional<uint64_t> duration,
    std::optional<double> fidelity,
    std::vector<std::optional<double>> fixedParameters,
    std::optional<std::string> canonicalName,
    std::vector<std::optional<ParameterBounds>> parameterBounds) {
  return create(std::move(name), Arity::fixed(arity), numParameters,
                std::move(siteTuples), duration, fidelity,
                std::move(fixedParameters), std::move(canonicalName),
                std::move(parameterBounds));
}

llvm::Expected<CompilerTarget::OperationCapability>
CompilerTarget::OperationCapability::create(
    std::string name, Arity arity, size_t numParameters,
    std::vector<SiteTuple> siteTuples, std::optional<uint64_t> duration,
    std::optional<double> fidelity,
    std::vector<std::optional<double>> fixedParameters,
    std::optional<std::string> canonicalName,
    std::vector<std::optional<ParameterBounds>> parameterBounds) {
  const auto reported = canonicalOperationName(name);
  if (reported.empty()) {
    return invalidTarget("Compiler target operation name must not be empty");
  }
  auto canonical =
      canonicalName ? canonicalOperationName(*canonicalName) : reported;
  if (canonical.empty()) {
    return invalidTarget(
        "Compiler target canonical operation name must not be empty");
  }
  if (auto error =
          validateFidelity(fidelity, "Compiler target operation fidelity")) {
    return std::move(error);
  }
  if (arity.kind() == Arity::Kind::Variadic && !siteTuples.empty()) {
    return invalidTarget(
        "Compiler target variadic operation cannot contain site tuples");
  }
  if (arity.kind() == Arity::Kind::Fixed && arity.value() == 0 &&
      !siteTuples.empty()) {
    return invalidTarget(
        "Compiler target zero-arity operation cannot contain site tuples");
  }

  if (!fixedParameters.empty() && fixedParameters.size() != numParameters) {
    return invalidTarget(
        "Compiler target fixed parameters must match its parameter count");
  }
  if (llvm::any_of(fixedParameters, [](const auto value) {
        return value && !std::isfinite(*value);
      })) {
    return invalidTarget("Compiler target fixed parameters must be finite");
  }
  if (llvm::none_of(fixedParameters,
                    [](const auto value) { return value.has_value(); })) {
    fixedParameters.clear();
  }

  if (!parameterBounds.empty() && parameterBounds.size() != numParameters) {
    return invalidTarget(
        "Compiler target parameter bounds must match its parameter count");
  }
  for (const auto [index, bounds] : llvm::enumerate(parameterBounds)) {
    if (!bounds) {
      continue;
    }
    if (std::isnan(bounds->first) || std::isnan(bounds->second) ||
        bounds->first > bounds->second) {
      return invalidTarget(
          "Compiler target parameter bounds must be ordered and not NaN");
    }
    if (!fixedParameters.empty() && fixedParameters[index] &&
        (*fixedParameters[index] < bounds->first ||
         *fixedParameters[index] > bounds->second)) {
      return invalidTarget(
          "Compiler target fixed parameter lies outside its bounds");
    }
    if (bounds->first == -std::numeric_limits<double>::infinity() &&
        bounds->second == std::numeric_limits<double>::infinity()) {
      parameterBounds[index].reset();
    }
  }
  if (llvm::none_of(parameterBounds,
                    [](const auto& bounds) { return bounds.has_value(); })) {
    parameterBounds.clear();
  }

  llvm::SmallDenseSet<ArrayRef<SiteId>> uniqueSiteCombinations;
  for (const auto& siteTuple : siteTuples) {
    if (!arity.accepts(siteTuple.sites().size())) {
      return invalidTarget(
          "Compiler target operation site tuple does not match its arity");
    }
    if (!uniqueSiteCombinations.insert(siteTuple.sites()).second) {
      return invalidTarget(
          "Compiler target operation contains a duplicate site tuple");
    }
  }

  // Native aliases match their standard gate with the fixed parameters.
  const auto alias = nativeGateAlias(canonical);
  if (alias && canonical != reported) {
    return invalidTarget("A native gate alias must use its reported name");
  }
  if (alias && arity == Arity::fixed(alias->numQubits) &&
      numParameters == alias->numNativeParameters()) {
    fixedParameters.resize(numParameters);
    parameterBounds.resize(numParameters);
    const auto parameters = alias->expandParameters<std::optional<double>>(
        fixedParameters, [](double value) { return std::optional(value); });
    const auto bounds = alias->expandParameters<std::optional<ParameterBounds>>(
        parameterBounds, [](double) { return std::nullopt; });
    canonical = alias->canonicalName;
    numParameters = parameters.size();
    fixedParameters.assign(parameters.begin(), parameters.end());
    parameterBounds.clear();
    if (llvm::any_of(bounds,
                     [](const auto& entry) { return entry.has_value(); })) {
      parameterBounds.assign(bounds.begin(), bounds.end());
    }
  }

  return OperationCapability(std::move(name), std::move(canonical), arity,
                             numParameters, std::move(siteTuples), duration,
                             fidelity, std::move(fixedParameters),
                             std::move(parameterBounds));
}

CompilerTarget::OperationCapability::OperationCapability(
    std::string name, std::string canonicalName, Arity arity,
    size_t numParameters, std::vector<SiteTuple> siteTuples,
    std::optional<uint64_t> duration, std::optional<double> fidelity,
    std::vector<std::optional<double>> fixedParameters,
    std::vector<std::optional<ParameterBounds>> parameterBounds)
    : name_(std::move(name)), canonicalName_(std::move(canonicalName)),
      arity_(arity), numParameters_(numParameters),
      fixedParameters_(std::move(fixedParameters)),
      parameterBounds_(std::move(parameterBounds)),
      siteTuples_(std::move(siteTuples)), duration_(duration),
      fidelity_(fidelity) {}

ArrayRef<std::optional<CompilerTarget::OperationCapability::ParameterBounds>>
CompilerTarget::OperationCapability::parameterBounds() const noexcept {
  return parameterBounds_;
}

bool CompilerTarget::OperationCapability::acceptsParameter(
    size_t index, std::optional<double> value) const {
  assert(index < numParameters_);
  if (!fixedParameters_.empty() && fixedParameters_[index] &&
      (!value ||
       std::abs(*value - *fixedParameters_[index]) >
           mqt::PARAMETER_COMPARISON_TOLERANCE ||
       !std::isfinite(*value))) {
    return false;
  }
  if (!parameterBounds_.empty() && parameterBounds_[index]) {
    const auto [lower, upper] = *parameterBounds_[index];
    return value && lower <= *value && *value <= upper;
  }
  return true;
}

StringRef CompilerTarget::OperationCapability::name() const noexcept {
  return name_;
}

StringRef CompilerTarget::OperationCapability::canonicalName() const noexcept {
  return canonicalName_;
}

std::optional<NativeGateAlias>
CompilerTarget::OperationCapability::nativeAlias() const {
  // Most operations already use their standard name. Only a different
  // spelling can denote a gate with fixed parameters and a phase correction.
  if (name_ == canonicalName_) {
    return std::nullopt;
  }
  const auto alias = nativeGateAlias(canonicalOperationName(name_));
  return alias && alias->canonicalName == canonicalName_ ? alias : std::nullopt;
}

CompilerTarget::OperationCapability::Arity
CompilerTarget::OperationCapability::arity() const noexcept {
  return arity_;
}

size_t CompilerTarget::OperationCapability::numParameters() const noexcept {
  return numParameters_;
}

ArrayRef<std::optional<double>>
CompilerTarget::OperationCapability::fixedParameters() const noexcept {
  return fixedParameters_;
}

ArrayRef<CompilerTarget::SiteTuple>
CompilerTarget::OperationCapability::siteTuples() const noexcept {
  return siteTuples_;
}

std::optional<uint64_t>
CompilerTarget::OperationCapability::duration() const noexcept {
  return duration_;
}

std::optional<double>
CompilerTarget::OperationCapability::fidelity() const noexcept {
  return fidelity_;
}

CompilerTarget::NativeOperations
CompilerTarget::NativeOperations::unrestricted() {
  return {Kind::Unrestricted, {}};
}

CompilerTarget::NativeOperations
CompilerTarget::NativeOperations::fromOperations(
    ArrayRef<OperationCapability> operations) {
  return {Kind::Explicit, operations};
}

CompilerTarget::NativeOperations::Kind
CompilerTarget::NativeOperations::kind() const noexcept {
  return kind_;
}

ArrayRef<CompilerTarget::OperationCapability>
CompilerTarget::NativeOperations::operations() const noexcept {
  return operations_;
}

CompilerTarget::NativeOperations::NativeOperations(
    Kind kind, ArrayRef<OperationCapability> operations)
    : kind_(kind), operations_(operations) {}

struct CompilerTarget::Storage {
  Storage(std::optional<std::string> targetName, std::vector<Site> targetSites,
          Connectivity::Kind targetConnectivityKind,
          SmallVector<Coupling> targetCouplings,
          NativeOperations::Kind targetNativeOperationsKind,
          SmallVector<OperationCapability> targetOperations,
          std::optional<DurationUnit> targetDurationUnit,
          std::optional<double> targetDt);

  [[nodiscard]] llvm::Error initialize(bool deviceConstraints);
  [[nodiscard]] bool containsCoupling(SiteId a, SiteId b) const {
    return std::ranges::binary_search(couplings, Coupling{std::minmax(a, b)});
  }
  [[nodiscard]] bool permitsPlacement(ArrayRef<SiteId> placement) const;
  /// Fill shortest distances and return whether every vertex was reached.
  bool computeDistances(size_t source, MutableArrayRef<uint32_t> row,
                        MutableArrayRef<size_t> worklist) const;

  [[nodiscard]] bool supportsOperation(
      StringRef name, size_t arity, std::optional<size_t> numParameters,
      std::optional<ArrayRef<SiteId>> orderedSites = std::nullopt,
      bool variadicOnly = false, ParameterLookup parameterAt = nullptr,
      function_ref<bool(const OperationCapability&)> capabilityFilter =
          nullptr) const;
  [[nodiscard]] OperationMatch
  findOperation(StringRef name, size_t arity, size_t numParameters,
                std::optional<ArrayRef<SiteId>> sites, size_t numControls,
                function_ref<bool(const OperationCapability&)> accepts) const;
  /// Use the same subtraction as acceptsParameter at the tolerance boundary.
  [[nodiscard]] ArrayRef<size_t> matchingAngles(ArrayRef<size_t> sorted,
                                                double angle) const {
    const auto delta = [&](size_t i) {
      return *operations[i].fixedParameters().front() - angle;
    };
    const auto* const begin = llvm::partition_point(sorted, [&](size_t i) {
      return delta(i) < -mqt::PARAMETER_COMPARISON_TOLERANCE;
    });
    return ArrayRef(begin, sorted.end()).take_while([&](size_t i) {
      return delta(i) <= mqt::PARAMETER_COMPARISON_TOLERANCE;
    });
  }
  [[nodiscard]] ArrayRef<size_t> canonicalCandidates(StringRef name) const;
  [[nodiscard]] const OperationCapability*
  findCapability(ArrayRef<size_t> candidates, size_t arity,
                 std::optional<size_t> numParameters,
                 std::optional<ArrayRef<SiteId>> orderedSites,
                 bool variadicOnly,
                 function_ref<bool(const OperationCapability&)> accepts) const;
  [[nodiscard]] bool
  supportsGate(GateKind gate,
               std::optional<ArrayRef<SiteId>> orderedSites = std::nullopt,
               AngleSupport angles = AngleSupport::Fixed,
               bool requireAllSites = false) const;
  [[nodiscard]] std::optional<SynthesisBasis>
  resolveSingleQubitBasis(std::optional<ArrayRef<SiteId>> locus) const;
  [[nodiscard]] std::optional<SynthesisBasis> resolveSynthesisBasis();
  [[nodiscard]] bool coversAllSites(const OperationCapability& operation) const;

  std::optional<std::string> name;
  std::optional<DurationUnit> durationUnit;
  std::optional<double> dt;
  std::vector<Site> sites;
  SmallVector<SiteId> siteIds;
  llvm::DenseMap<SiteId, size_t> siteToVertex;
  Connectivity::Kind connectivityKind;
  SmallVector<Coupling> couplings;
  SmallVector<Coupling, 0> interactionCouplings;
  // Keep per-site storage compact.
  SmallVector<SmallVector<size_t, 4>> adjacency;
  // The checked square site count bounds all finite distances below UINT32_MAX.
  static constexpr auto UNREACHABLE = std::numeric_limits<uint32_t>::max();
  mutable std::vector<uint32_t> distances;
  mutable std::once_flag distancesOnce;
  size_t maximumDegree = 0;
  NativeOperations::Kind nativeOperationsKind;
  SmallVector<OperationCapability> operations;
  // Keys borrow the immutable strings owned by operations.
  llvm::DenseMap<StringRef, SmallVector<size_t, 1>> capabilities;
  llvm::DenseMap<StringRef, SmallVector<size_t, 1>> reportedCapabilities;
  llvm::DenseMap<StringRef, SmallVector<size_t, 0>> fixedAngles;
  // Empty sets mean unrestricted placements or full one-qubit coverage.
  // Nonempty keys borrow immutable site tuples owned by operations.
  std::vector<llvm::DenseSet<ArrayRef<SiteId>>> operationSites;
  llvm::SmallBitVector allSiteCoverage;
  SmallVector<GateKind> supportedGates;
  // The prefix contains entanglers usable on every coupling.
  SmallVector<Entangler> entanglers;
  size_t globalEntanglers = 0;
  std::optional<SynthesisBasis> basis;
};

CompilerTarget::Storage::Storage(
    std::optional<std::string> targetName, std::vector<Site> targetSites,
    Connectivity::Kind targetConnectivityKind,
    SmallVector<Coupling> targetCouplings,
    NativeOperations::Kind targetNativeOperationsKind,
    SmallVector<OperationCapability> targetOperations,
    std::optional<DurationUnit> targetDurationUnit,
    std::optional<double> targetDt)
    : name(std::move(targetName)), durationUnit(std::move(targetDurationUnit)),
      dt(targetDt), sites(std::move(targetSites)),
      connectivityKind(targetConnectivityKind),
      couplings(std::move(targetCouplings)),
      nativeOperationsKind(targetNativeOperationsKind),
      operations(std::move(targetOperations)) {}

bool CompilerTarget::Storage::computeDistances(
    size_t source, MutableArrayRef<uint32_t> row,
    MutableArrayRef<size_t> worklist) const {
  row[source] = 0;
  worklist[0] = source;
  size_t end = 1;
  for (size_t cursor = 0; cursor < end && end < row.size(); ++cursor) {
    const auto vertex = worklist[cursor];
    for (const auto neighbour : adjacency[vertex]) {
      if (row[neighbour] == UNREACHABLE) {
        row[neighbour] = row[vertex] + 1;
        worklist[end++] = neighbour;
      }
    }
  }
  return end == row.size();
}

bool CompilerTarget::Storage::permitsPlacement(
    ArrayRef<SiteId> placement) const {
  if (placement.size() == 2 &&
      connectivityKind == Connectivity::Kind::Explicit) {
    return containsCoupling(placement[0], placement[1]);
  }
  return llvm::all_of(llvm::enumerate(placement), [&](const auto& entry) {
    const auto [index, site] = entry;
    return site >= 0 && (sites.empty() || siteToVertex.contains(site)) &&
           !llvm::is_contained(placement.take_front(index), site);
  });
}

static void sortCouplings(SmallVectorImpl<CompilerTarget::Coupling>& edges) {
  if (!llvm::is_sorted(edges)) {
    llvm::sort(edges);
  }
  edges.erase(llvm::unique(edges), edges.end());
}

llvm::Error CompilerTarget::Storage::initialize(bool deviceConstraints) {
  if (name && name->empty()) {
    return invalidTarget("Compiler target name must not be empty when present");
  }
  if (dt && (!std::isfinite(*dt) || *dt <= 0.)) {
    return invalidTarget(
        "Compiler target sample period must be positive and finite");
  }
  if (deviceConstraints && sites.empty()) {
    return invalidTarget("Compiler target must contain at least one site");
  }
  if (!deviceConstraints &&
      (!sites.empty() || connectivityKind != Connectivity::Kind::AllToAll ||
       !couplings.empty() || durationUnit || dt)) {
    return invalidTarget("Gate-set target cannot contain device constraints");
  }

  siteIds.reserve(sites.size());
  siteToVertex.reserve(sites.size());
  for (const auto [vertex, site] : llvm::enumerate(sites)) {
    if (!siteToVertex.try_emplace(site.id(), vertex).second) {
      return invalidTarget("Compiler target contains duplicate site IDs");
    }
    siteIds.emplace_back(site.id());
  }

  if (connectivityKind == Connectivity::Kind::Explicit) {
    for (auto& [source, target] : couplings) {
      if (!siteToVertex.contains(source) || !siteToVertex.contains(target)) {
        return invalidTarget(
            "Compiler target topology references an unknown site");
      }
      if (source == target) {
        return invalidTarget(
            "Compiler target topology contains a self-coupling");
      }
      if (target < source) {
        std::swap(source, target);
      }
    }
    sortCouplings(couplings);

    adjacency.resize(sites.size());
    for (const auto& [source, target] : couplings) {
      const auto sourceVertex = siteToVertex.lookup(source);
      const auto targetVertex = siteToVertex.lookup(target);
      adjacency[sourceVertex].emplace_back(targetVertex);
      adjacency[targetVertex].emplace_back(sourceVertex);
    }
    // Sorted couplings already visit neighbours in site ID order.
    const bool ordered = llvm::is_sorted(siteIds);
    for (auto& neighbours : adjacency) {
      if (!ordered) {
        llvm::sort(neighbours);
      }
      maximumDegree = std::max(maximumDegree, neighbours.size());
    }

    if (sites.size() > std::numeric_limits<size_t>::max() / sites.size()) {
      return invalidTarget(
          "Compiler target topology distance matrix is too large");
    }
    SmallVector<uint32_t> row(sites.size(), UNREACHABLE);
    SmallVector<size_t> worklist(sites.size());
    if (!computeDistances(0, row, worklist)) {
      return invalidTarget("Compiler target topology must be connected");
    }
  } else {
    maximumDegree = sites.empty() ? 0 : sites.size() - 1;
  }

  if (nativeOperationsKind == NativeOperations::Kind::Explicit) {
    // Devices report broken placements with a fidelity of zero. An operation
    // without any placement left must go, since an empty list means every site.
    llvm::erase_if(operations, [](OperationCapability& operation) {
      auto& placements = operation.siteTuples_;
      if (placements.empty()) {
        return operation.fidelity() == 0.;
      }
      llvm::erase_if(placements, [&](const SiteTuple& placement) {
        return (placement.fidelity() ? placement.fidelity()
                                     : operation.fidelity()) == 0.;
      });
      return placements.empty();
    });
    operationSites.resize(operations.size());
    for (const auto& [index, operation] : llvm::enumerate(operations)) {
      if (!deviceConstraints && !operation.siteTuples().empty()) {
        return invalidTarget(
            "Gate-set target cannot contain site-specific operations");
      }
      if (deviceConstraints && operation.arity().value() > sites.size()) {
        if (operation.arity().kind() ==
            OperationCapability::Arity::Kind::Variadic) {
          return invalidTarget("Compiler target operation variadic minimum "
                               "exceeds its site count");
        }
        return invalidTarget(
            "Compiler target operation arity exceeds its site count");
      }
      auto& supportedSites = operationSites[index];
      const bool everySite = operation.arity().value() == 1 &&
                             operation.siteTuples().size() == sites.size();
      if (!everySite) {
        supportedSites.reserve(operation.siteTuples().size());
      }
      for (const auto& siteTuple : operation.siteTuples()) {
        auto tupleSites = siteTuple.sites();
        if (llvm::any_of(tupleSites, [&](SiteId site) {
              return !siteToVertex.contains(site);
            })) {
          return invalidTarget("Compiler target operation site tuple "
                               "references an unknown site");
        }
        if (tupleSites.size() == 2 &&
            connectivityKind == Connectivity::Kind::Explicit &&
            !containsCoupling(tupleSites[0], tupleSites[1])) {
          return invalidTarget(Twine("native operation '") + operation.name() +
                               "' on sites " + Twine(tupleSites[0]) + ", " +
                               Twine(tupleSites[1]) + " requires a coupling");
        }
        if (!everySite) {
          supportedSites.insert(tupleSites);
        }
      }
      capabilities[operation.canonicalName()].emplace_back(index);
      reportedCapabilities[operation.name()].emplace_back(index);
    }
  }

  // Keep the reported order for aliases. Index fixed rotations separately.
  for (const auto& [symbol, indices] : capabilities) {
    if (indices.size() > 1 && llvm::all_of(indices, [&](size_t i) {
          return operations[i].fixedParameters().size() == 1;
        })) {
      auto& sorted = fixedAngles[symbol];
      sorted.assign(indices);
      std::ranges::sort(sorted, {}, [&](size_t i) {
        return *operations[i].fixedParameters().front();
      });
    }
  }

  allSiteCoverage.resize(operations.size());
  llvm::SmallBitVector coverageComputed(operations.size());
  for (const auto& [index, operation] : llvm::enumerate(operations)) {
    if (coverageComputed[index]) {
      continue;
    }
    if (operation.siteTuples().empty()) {
      allSiteCoverage[index] = true;
      continue;
    }
    size_t count = 1;
    if (connectivityKind == Connectivity::Kind::Explicit &&
        operation.arity().value() == 2) {
      // Each undirected coupling has two ordered placements.
      count = 2 * couplings.size();
    } else {
      for (size_t i = 0; i < operation.arity().value(); ++i) {
        auto next = llvm::checkedMulUnsigned(count, sites.size() - i);
        if (!next) {
          count = 0;
          break;
        }
        count = *next;
      }
    }
    if (count == 0) {
      continue;
    }
    if (operation.siteTuples().size() == count) {
      allSiteCoverage[index] = true;
      continue;
    }
    const auto found = capabilities.find(operation.canonicalName());
    assert(found != capabilities.end());
    if (found->second.size() == 1) {
      continue;
    }
    llvm::DenseSet<ArrayRef<SiteId>> covered;
    SmallVector<size_t> group;
    bool unrestricted = false;
    for (const auto candidateIndex : found->second) {
      const auto& candidate = operations[candidateIndex];
      if (candidate.arity() != operation.arity() ||
          candidate.numParameters() != operation.numParameters() ||
          candidate.fixedParameters() != operation.fixedParameters() ||
          candidate.parameterBounds() != operation.parameterBounds()) {
        continue;
      }
      group.push_back(candidateIndex);
      if (candidate.siteTuples().empty()) {
        unrestricted = true;
      } else {
        for (const auto& tuple : candidate.siteTuples()) {
          covered.insert(tuple.sites());
        }
      }
    }
    for (const auto candidateIndex : group) {
      coverageComputed[candidateIndex] = true;
      allSiteCoverage[candidateIndex] = unrestricted || covered.size() == count;
    }
  }

  const auto hasSiteTiming =
      std::ranges::any_of(sites, &Site::hasCoherenceTimes);
  const auto hasOperationTiming =
      llvm::any_of(operations, [](const auto& operation) {
        return operation.duration().has_value() ||
               llvm::any_of(operation.siteTuples(), [](const auto& siteTuple) {
                 return siteTuple.duration().has_value();
               });
      });
  if ((hasSiteTiming || hasOperationTiming) && !durationUnit) {
    return invalidTarget(
        "Compiler target timing metadata requires a duration unit");
  }

  for (const auto& specification : GATE_SPECIFICATIONS) {
    if (supportsGate(specification.kind)) {
      supportedGates.emplace_back(specification.kind);
    }
  }
  basis = resolveSynthesisBasis();
  // A common entangler already covers every physical link. Otherwise the
  // union of the reported pairs can be smaller than the coupling graph.
  if (!couplings.empty() && globalEntanglers == 0) {
    for (const auto& operation : operations) {
      if (!operation.arity().accepts(2)) {
        continue;
      }
      if (operation.siteTuples().empty()) {
        interactionCouplings.clear();
        break;
      }
      for (const auto& pair : operation.siteTuples()) {
        interactionCouplings.push_back(
            std::minmax(pair.sites()[0], pair.sites()[1]));
      }
    }
    sortCouplings(interactionCouplings);
  }
  return llvm::Error::success();
}

bool CompilerTarget::Storage::coversAllSites(
    const OperationCapability& operation) const {
  return allSiteCoverage[static_cast<size_t>(&operation - operations.data())];
}

static bool
matchesParameters(const CompilerTarget::OperationCapability& operation,
                  CompilerTarget::ParameterLookup parameterAt) {
  if (operation.fixedParameters().empty() &&
      operation.parameterBounds().empty()) {
    return true;
  }
  for (size_t i = 0; i < operation.numParameters(); ++i) {
    if (operation.acceptsParameter(i, std::nullopt)) {
      continue;
    }
    const auto parameter = parameterAt ? parameterAt(i) : std::nullopt;
    if (!parameter) {
      return false;
    }
    if (std::holds_alternative<Value>(*parameter)) {
      if (auto bounds = mqt::knownFloatBounds(std::get<Value>(*parameter));
          bounds && operation.acceptsParameter(i, bounds->first) &&
          operation.acceptsParameter(i, bounds->second)) {
        continue;
      }
    }
    if (!operation.acceptsParameter(
            i, mqt::parameterToConstantDouble(*parameter))) {
      return false;
    }
  }
  return true;
}

/// A device may report a separate capability for each value of a rotation.
/// Fold its operand once, and only if a fixed candidate needs it.
static auto parameterMatcher(CompilerTarget::ParameterLookup parameterAt) {
  return [parameterAt, folded = false, angle = std::optional<double>{}](
             const CompilerTarget::OperationCapability& operation) mutable {
    if (!parameterAt || operation.fixedParameters().size() != 1) {
      return matchesParameters(operation, parameterAt);
    }
    if (!folded) {
      if (const auto parameter = parameterAt(0)) {
        angle = mqt::parameterToConstantDouble(*parameter);
      }
      folded = true;
    }
    return operation.acceptsParameter(0, angle);
  };
}

bool CompilerTarget::Storage::supportsOperation(
    StringRef operationName, size_t arity, std::optional<size_t> numParameters,
    std::optional<ArrayRef<SiteId>> orderedSites, bool variadicOnly,
    ParameterLookup parameterAt,
    function_ref<bool(const OperationCapability&)> capabilityFilter) const {
  if (nativeOperationsKind == NativeOperations::Kind::Unrestricted) {
    return !operationName.trim().empty() &&
           (sites.empty() || arity <= sites.size()) &&
           (!orderedSites ||
            (orderedSites->size() == arity && permitsPlacement(*orderedSites)));
  }
  return findCapability(
             canonicalCandidates(operationName), arity, numParameters,
             orderedSites, variadicOnly, [&](const auto& operation) {
               return capabilityFilter
                          ? capabilityFilter(operation)
                          : matchesParameters(operation, parameterAt);
             }) != nullptr;
}

ArrayRef<size_t>
CompilerTarget::Storage::canonicalCandidates(StringRef name) const {
  auto found = capabilities.find(name);
  if (found == capabilities.end()) {
    found = capabilities.find(canonicalOperationName(name));
  }
  return found != capabilities.end() ? ArrayRef(found->second)
                                     : ArrayRef<size_t>{};
}

const CompilerTarget::OperationCapability*
CompilerTarget::Storage::findCapability(
    ArrayRef<size_t> candidates, size_t arity,
    std::optional<size_t> numParameters,
    std::optional<ArrayRef<SiteId>> orderedSites, bool variadicOnly,
    function_ref<bool(const OperationCapability&)> accepts) const {
  if ((!sites.empty() && arity > sites.size()) ||
      (orderedSites && orderedSites->size() != arity)) {
    return nullptr;
  }
  for (const auto index : candidates) {
    const auto& operation = operations[index];
    if ((!variadicOnly || operation.arity().kind() ==
                              OperationCapability::Arity::Kind::Variadic) &&
        operation.arity().accepts(arity) &&
        (!numParameters || operation.numParameters() == *numParameters) &&
        (!orderedSites ||
         (operationSites[index].empty()
              ? permitsPlacement(*orderedSites)
              : operationSites[index].contains(*orderedSites))) &&
        accepts(operation)) {
      return &operation;
    }
  }
  return nullptr;
}

static bool
matchesSynthesisParameters(const CompilerTarget::OperationCapability& operation,
                           GateKind gate, CompilerTarget::AngleSupport angles) {
  if (angles == CompilerTarget::AngleSupport::ZeroToHalfPi) {
    return operation.numParameters() == 1 &&
           operation.acceptsParameter(0, 0.) &&
           operation.acceptsParameter(0, std::numbers::pi / 2.);
  }
  return matchesParameters(operation, [gate, angles](size_t parameter) {
    return angles == CompilerTarget::AngleSupport::Unrestricted
               ? std::nullopt
               : synthesisParameter(gate, parameter);
  });
}

bool CompilerTarget::Storage::supportsGate(
    GateKind gate, std::optional<ArrayRef<SiteId>> orderedSites,
    AngleSupport angles, bool requireAllSites) const {
  const auto& specification = gateSpecification(gate);
  const auto& descriptor = qc::getStandardGateDescriptor(specification.gate);
  const auto arity = descriptor.targetCount + specification.numControls;
  const auto supports = [&](StringRef name, bool variadicOnly) {
    return supportsOperation(
        name, arity, descriptor.parameterCount, orderedSites, variadicOnly,
        nullptr, [&](const auto& operation) {
          return (!requireAllSites || coversAllSites(operation)) &&
                 matchesSynthesisParameters(operation, gate, angles);
        });
  };
  if (specification.numControls == 0) {
    return supports(descriptor.operationSymbol, false);
  }
  // Controlled gates are native under their name or as variadic controls.
  return supports(qc::controlledGateName(descriptor.operationSymbol,
                                         specification.numControls),
                  false) ||
         supports(descriptor.operationSymbol, true);
}

std::optional<CompilerTarget::SynthesisBasis>
CompilerTarget::Storage::resolveSingleQubitBasis(
    std::optional<ArrayRef<SiteId>> locus) const {
  const auto coversLocus = [&](const OperationCapability& operation) {
    return locus.has_value() || coversAllSites(operation);
  };
  const auto supports = [&](GateKind gate) {
    return supportsGate(gate, locus, AngleSupport::Fixed, !locus);
  };
  const auto supportsSingleQubitOp = [&](StringRef name, size_t numParameters,
                                         ParameterLookup parameterAt =
                                             nullptr) {
    return supportsOperation(name, 1, numParameters, locus, false, nullptr,
                             [&](const auto& operation) {
                               return coversLocus(operation) &&
                                      matchesParameters(operation, parameterAt);
                             });
  };
  std::optional<SingleQubitBasis> singleQubit;
  std::optional<QuarterTurnGates> quarterTurnGates;
  bool hasHalfTurn = true;
  const bool hasRZ = supports(GateKind::RZ);
  const bool phaseRotation = !hasRZ && supportsSingleQubitOp("p", 1);
  const bool hasZRotation = hasRZ || phaseRotation;
  if (supports(GateKind::U)) {
    singleQubit = SingleQubitBasis::U;
  } else if (supports(GateKind::RX) && hasZRotation) {
    singleQubit = SingleQubitBasis::ZXZ;
  } else if (supports(GateKind::SX) && hasZRotation) {
    singleQubit = SingleQubitBasis::ZSXX;
    hasHalfTurn = supports(GateKind::X);
  } else if (supports(GateKind::R)) {
    singleQubit = SingleQubitBasis::R;
  } else if (supports(GateKind::RX) && supports(GateKind::RY)) {
    singleQubit = SingleQubitBasis::XYX;
  } else if (supports(GateKind::RY) && hasZRotation) {
    singleQubit = SingleQubitBasis::ZYZ;
  } else if (hasZRotation) {
    for (const auto gate : {GateKind::RX, GateKind::RY, GateKind::R}) {
      const auto& descriptor =
          qc::getStandardGateDescriptor(gateSpecification(gate).gate);
      const auto supportsFixedRotation = [&](double angle) {
        return supportsSingleQubitOp(
            descriptor.operationSymbol, descriptor.parameterCount,
            [angle](size_t parameter) {
              return std::optional{parameter == 0 ? angle : 0.};
            });
      };
      for (double quarter : {std::numbers::pi / 2., -std::numbers::pi / 2.}) {
        if (!supportsFixedRotation(quarter)) {
          continue;
        }
        quarterTurnGates = {
            .gate = gate,
            .quarterTurnAngle = quarter,
            .halfTurnAngle = std::nullopt,
        };
        hasHalfTurn = gate != GateKind::RY && supports(GateKind::X);
        if (!hasHalfTurn) {
          for (double half : {std::numbers::pi, -std::numbers::pi}) {
            if (supportsFixedRotation(half)) {
              quarterTurnGates->halfTurnAngle = half;
              hasHalfTurn = true;
              break;
            }
          }
        }
        singleQubit = SingleQubitBasis::ZSXX;
        break;
      }
      if (singleQubit) {
        break;
      }
    }
  }

  if (!singleQubit &&
      llvm::all_of(std::array{std::numbers::pi, std::numbers::pi / 2.},
                   [&](double angle) {
                     return supportsSingleQubitOp(
                         "r", 2,
                         [angle](size_t parameter) -> std::optional<double> {
                           return parameter == 0 ? std::optional{angle}
                                                 : std::nullopt;
                         });
                   })) {
    singleQubit = SingleQubitBasis::GPI;
  }
  const bool useSXdg =
      !singleQubit && hasZRotation && supportsSingleQubitOp("sxdg", 0);
  if (useSXdg) {
    singleQubit = SingleQubitBasis::ZSXX;
    hasHalfTurn = supports(GateKind::X);
  }
  const bool xRotationViaHadamard =
      !singleQubit && hasZRotation && supportsSingleQubitOp("h", 0);
  if (xRotationViaHadamard) {
    singleQubit = SingleQubitBasis::ZXZ;
  }
  if (!singleQubit) {
    return std::nullopt;
  }

  return SynthesisBasis{
      .singleQubit = *singleQubit,
      .entangler = std::nullopt,
      .quarterTurnGates = quarterTurnGates,
      .hasHalfTurn = hasHalfTurn,
      .phaseRotation = phaseRotation,
      .xRotationViaHadamard = xRotationViaHadamard,
      .useSXdg = useSXdg,
  };
}

std::optional<CompilerTarget::SynthesisBasis>
CompilerTarget::Storage::resolveSynthesisBasis() {
  auto result = resolveSingleQubitBasis(std::nullopt);
  if (!result) {
    return std::nullopt;
  }
  const auto supportsOnEveryCoupling = [&](GateKind gate, AngleSupport angles) {
    if (supportsGate(gate, std::nullopt, angles, true)) {
      return true;
    }
    if (sites.size() < 2) {
      return false;
    }
    // A directed entangler suffices in either orientation of each routing edge.
    const auto supportsPair = [&](SiteId source, SiteId target) {
      const std::array forward{source, target};
      const std::array reverse{target, source};
      return supportsGate(gate, forward, angles) ||
             supportsGate(gate, reverse, angles);
    };
    if (connectivityKind == Connectivity::Kind::Explicit) {
      return llvm::all_of(couplings, [&](const auto& coupling) {
        return supportsPair(coupling.first, coupling.second);
      });
    }
    for (size_t source = 0; source < siteIds.size(); ++source) {
      for (size_t target = source + 1; target < siteIds.size(); ++target) {
        if (!supportsPair(siteIds[source], siteIds[target])) {
          return false;
        }
      }
    }
    return true;
  };

  constexpr std::array entanglerPreference{
      GateKind::RXX,       GateKind::RYY, GateKind::RZX, GateKind::RZZ,
      GateKind::ISWAP,     GateKind::CZ,  GateKind::CX,  GateKind::ECR,
      GateKind::SQRTISWAP, GateKind::CP,
  };
  SmallVector<Entangler> local;
  const auto addEntangler = [&](GateKind gate, AngleSupport angles) {
    // A wider domain on one link can coexist with a narrower global one.
    if (llvm::any_of(entanglers,
                     [gate](const auto& item) { return item.gate == gate; }) ||
        !supportsGate(gate, std::nullopt, angles)) {
      return;
    }
    auto& recipes = supportsOnEveryCoupling(gate, angles) ? entanglers : local;
    recipes.push_back({.gate = gate, .angles = angles});
  };
  // An arbitrary-angle Pauli entangler realizes each Cartan rotation directly.
  for (const auto gate :
       {GateKind::RXX, GateKind::RYY, GateKind::RZX, GateKind::RZZ}) {
    addEntangler(gate, AngleSupport::Unrestricted);
  }
  for (const auto gate :
       {GateKind::RZZ, GateKind::RXX, GateKind::RYY, GateKind::RZX}) {
    addEntangler(gate, AngleSupport::ZeroToHalfPi);
  }
  for (const auto gate : entanglerPreference) {
    addEntangler(gate, AngleSupport::Fixed);
  }
  if (!entanglers.empty()) {
    result->entangler = entanglers.front();
  }
  globalEntanglers = entanglers.size();
  entanglers.append(local);
  return result;
}

llvm::Expected<CompilerTarget>
CompilerTarget::forGateSet(NativeOperations nativeOperations) {
  return createImpl(std::nullopt, {}, Connectivity::allToAll(),
                    std::move(nativeOperations), std::nullopt, std::nullopt,
                    false);
}

bool CompilerTarget::hasDeviceConstraints() const noexcept {
  return !storage_->sites.empty();
}

llvm::Expected<CompilerTarget> CompilerTarget::create(
    size_t numSites, Connectivity connectivity,
    NativeOperations nativeOperations, std::optional<DurationUnit> durationUnit,
    std::optional<std::string> name, std::optional<double> dt) {
  auto sites = makeDenseSites(numSites);
  if (!sites) {
    return sites.takeError();
  }
  return createImpl(std::move(name), std::move(*sites), std::move(connectivity),
                    std::move(nativeOperations), std::move(durationUnit), dt);
}

llvm::Expected<CompilerTarget> CompilerTarget::create(
    std::vector<Site> sites, Connectivity connectivity,
    NativeOperations nativeOperations, std::optional<DurationUnit> durationUnit,
    std::optional<std::string> name, std::optional<double> dt) {
  return createImpl(std::move(name), std::move(sites), std::move(connectivity),
                    std::move(nativeOperations), std::move(durationUnit), dt);
}

llvm::Expected<CompilerTarget>
CompilerTarget::create(const mqt::CompilationTargetAttr attribute) {
  if (!attribute) {
    return invalidTarget("Compiler target attribute must not be null");
  }
  if (attribute.getConnectivity() != mqt::ConnectivityKind::Explicit &&
      !attribute.getCouplings().empty()) {
    return invalidTarget(
        "Compiler target couplings require explicit connectivity");
  }
  if (attribute.getNativeOperations() != mqt::NativeOperationsKind::Explicit &&
      !attribute.getOperations().empty()) {
    return invalidTarget(
        "Compiler target operations require explicit native operations");
  }

  std::optional<std::string> name;
  if (const auto nameAttr = attribute.getName()) {
    name = nameAttr.getValue().str();
  }

  std::vector<Site> sites;
  sites.reserve(attribute.getSites().size());
  for (const auto siteAttr : attribute.getSites()) {
    std::optional<std::string> siteName;
    if (const auto nameAttr = siteAttr.getName()) {
      siteName = nameAttr.getValue().str();
    }
    auto site = Site::create(siteAttr.getId(), std::move(siteName),
                             siteAttr.getT1(), siteAttr.getT2());
    if (!site) {
      return site.takeError();
    }
    sites.emplace_back(std::move(*site));
  }

  std::optional<DurationUnit> durationUnit;
  if (const auto unitAttr = attribute.getDurationUnit()) {
    auto unit =
        DurationUnit::create(unitAttr.getUnit().getValue().str(),
                             unitAttr.getScaleFactor().getValueAsDouble());
    if (!unit) {
      return unit.takeError();
    }
    durationUnit = std::move(*unit);
  }

  auto connectivity = Connectivity::allToAll();
  if (attribute.getConnectivity() == mqt::ConnectivityKind::Explicit) {
    connectivity.kind_ = Connectivity::Kind::Explicit;
    connectivity.couplings_.reserve(attribute.getCouplings().size());
    for (const auto coupling : attribute.getCouplings()) {
      connectivity.couplings_.emplace_back(coupling.getSource(),
                                           coupling.getTarget());
    }
  }

  auto nativeOperations = NativeOperations::unrestricted();
  if (attribute.getNativeOperations() == mqt::NativeOperationsKind::Explicit) {
    nativeOperations.kind_ = NativeOperations::Kind::Explicit;
    auto& operations = nativeOperations.operations_;
    operations.reserve(attribute.getOperations().size());
    for (const auto operationAttr : attribute.getOperations()) {
      if (operationAttr.getArity().getValue() >
              std::numeric_limits<size_t>::max() ||
          operationAttr.getNumParameters() >
              std::numeric_limits<size_t>::max()) {
        return invalidTarget(
            "Compiler target operation size exceeds the host size domain");
      }
      std::vector<SiteTuple> siteTuples;
      siteTuples.reserve(operationAttr.getSiteTuples().size());
      for (const auto tupleAttr : operationAttr.getSiteTuples()) {
        std::optional<double> fidelity;
        if (const auto fidelityAttr = tupleAttr.getFidelity()) {
          fidelity = fidelityAttr.getValueAsDouble();
        }
        auto siteTuple = SiteTuple::create(tupleAttr.getSites(),
                                           tupleAttr.getDuration(), fidelity);
        if (!siteTuple) {
          return siteTuple.takeError();
        }
        siteTuples.emplace_back(std::move(*siteTuple));
      }

      std::optional<double> fidelity;
      if (const auto fidelityAttr = operationAttr.getFidelity()) {
        fidelity = fidelityAttr.getValueAsDouble();
      }
      const auto arity =
          operationAttr.getArity().getKind() == mqt::OperationArityKind::Fixed
              ? OperationCapability::Arity::fixed(
                    static_cast<size_t>(operationAttr.getArity().getValue()))
              : OperationCapability::Arity::variadic(
                    static_cast<size_t>(operationAttr.getArity().getValue()));
      std::vector<std::optional<double>> fixedParameters;
      if (auto parameters = operationAttr.getFixedParameters()) {
        for (Attribute parameter : parameters) {
          auto value = dyn_cast<FloatAttr>(parameter);
          if ((!value && !isa<UnitAttr>(parameter)) ||
              (value && !value.getType().isF64())) {
            return invalidTarget("Compiler target fixed parameters must be "
                                 "finite f64 values or unit");
          }
          fixedParameters.emplace_back(
              value ? std::optional{value.getValueAsDouble()} : std::nullopt);
        }
      }
      std::vector<std::optional<OperationCapability::ParameterBounds>>
          parameterBounds;
      if (auto bounds = operationAttr.getParameterBounds()) {
        for (Attribute bound : bounds) {
          auto values = dyn_cast<DenseF64ArrayAttr>(bound);
          if ((!values && !isa<UnitAttr>(bound)) ||
              (values && values.size() != 2)) {
            return invalidTarget("Compiler target parameter bounds must "
                                 "contain two f64 endpoints or unit");
          }
          parameterBounds.emplace_back(
              values ? std::optional{std::pair{values[0], values[1]}}
                     : std::nullopt);
        }
      }
      auto operation = OperationCapability::create(
          operationAttr.getName().getValue().str(), arity,
          static_cast<size_t>(operationAttr.getNumParameters()),
          std::move(siteTuples), operationAttr.getDuration(), fidelity,
          std::move(fixedParameters),
          operationAttr.getCanonicalName()
              ? std::optional{operationAttr.getCanonicalName().getValue().str()}
              : std::nullopt,
          std::move(parameterBounds));
      if (!operation) {
        return operation.takeError();
      }
      operations.emplace_back(std::move(*operation));
    }
  }

  const auto period = attribute.getDt();
  return createImpl(std::move(name), std::move(sites), std::move(connectivity),
                    std::move(nativeOperations), std::move(durationUnit),
                    period ? std::optional(period.getValueAsDouble())
                           : std::nullopt,
                    !attribute.getGateSet());
}

llvm::Expected<CompilerTarget>
CompilerTarget::createImpl(std::optional<std::string> name,
                           std::vector<Site> sites, Connectivity connectivity,
                           NativeOperations nativeOperations,
                           std::optional<DurationUnit> durationUnit,
                           std::optional<double> dt, bool deviceConstraints) {
  auto storage = std::make_shared<Storage>(
      std::move(name), std::move(sites), connectivity.kind_,
      std::move(connectivity.couplings_), nativeOperations.kind_,
      std::move(nativeOperations.operations_), std::move(durationUnit), dt);
  if (auto error = storage->initialize(deviceConstraints)) {
    return std::move(error);
  }
  return CompilerTarget(std::move(storage));
}

CompilerTarget::CompilerTarget(std::shared_ptr<const Storage> storage)
    : storage_(std::move(storage)) {}

std::optional<StringRef> CompilerTarget::name() const noexcept {
  if (!storage_->name) {
    return std::nullopt;
  }
  return *storage_->name;
}

const std::optional<CompilerTarget::DurationUnit>&
CompilerTarget::durationUnit() const noexcept {
  return storage_->durationUnit;
}

std::optional<double> CompilerTarget::dt() const noexcept {
  return storage_->dt;
}

size_t CompilerTarget::numSites() const noexcept {
  return storage_->sites.size();
}

std::optional<SiteId> CompilerTarget::maxSiteId() const noexcept {
  if (auto ids = siteIds(); !ids.empty()) {
    return *llvm::max_element(ids);
  }
  return std::nullopt;
}

ArrayRef<CompilerTarget::Site> CompilerTarget::sites() const noexcept {
  return storage_->sites;
}

std::vector<SiteId> CompilerTarget::placeableSites() const {
  if (auto subset = placeableSiteSubset()) {
    return {subset->begin(), subset->end()};
  }
  return {siteIds().begin(), siteIds().end()};
}

std::optional<SmallVector<SiteId>> CompilerTarget::placeableSiteSubset() const {
  if (nativeOperationsKind() == NativeOperations::Kind::Unrestricted) {
    return std::nullopt;
  }
  const auto numVertices = storage_->siteToVertex.size();
  // Engaged masks hold enumerated sites. An empty mask means no capability;
  // a disengaged mask means all sites are covered.
  std::optional<llvm::SmallBitVector> unary(std::in_place);
  std::optional<llvm::SmallBitVector> measured(std::in_place);
  for (const auto& op : operations()) {
    const auto name = op.canonicalName();
    if (!op.arity().accepts(1) || name == "reset" || name == "barrier") {
      continue;
    }
    if (name != "measure") {
      const auto* gate = qc::lookupStandardGateByOperationSymbol(name);
      if (gate == nullptr || gate->controlCount != 0 ||
          gate->targetCount != 1 ||
          gate->parameterCount != op.numParameters()) {
        continue;
      }
    }
    auto& supported = name == "measure" ? measured : unary;
    if (!supported) {
      continue;
    }
    if (storage_->coversAllSites(op)) {
      supported.reset();
      continue;
    }
    supported->resize(numVertices);
    for (const auto& tuple : op.siteTuples()) {
      supported->set(static_cast<unsigned>(
          storage_->siteToVertex.at(tuple.sites().front())));
    }
  }
  if (measured && !measured->empty()) {
    if (!unary) {
      unary = std::move(measured);
    } else if (!unary->empty()) {
      *unary &= *measured;
    }
  }
  if (!unary || (unary->size() == numVertices && unary->all())) {
    return std::nullopt;
  }
  SmallVector<SiteId> result;
  result.reserve(unary->count());
  for (const auto vertex : unary->set_bits()) {
    result.push_back(siteForVertex(vertex));
  }
  return result;
}

std::vector<SiteId>
CompilerTarget::singleQubitSynthesisSites(ArrayRef<SiteId> candidates) const {
  // Uniform capabilities cannot yield a local basis if the global one failed.
  if (!synthesisBasis() && llvm::none_of(operations(), [&](const auto& op) {
        return op.arity().accepts(1) && !storage_->coversAllSites(op);
      })) {
    return {};
  }
  std::vector<SiteId> result;
  for (const auto site : candidates) {
    if (vertexForSite(site) &&
        (synthesisBasis() ||
         storage_->resolveSingleQubitBasis(ArrayRef(&site, 1)))) {
      result.push_back(site);
    }
  }
  return result;
}

ArrayRef<SiteId> CompilerTarget::siteIds() const noexcept {
  return storage_->siteIds;
}

std::optional<size_t>
CompilerTarget::vertexForSite(SiteId site) const noexcept {
  const auto found = storage_->siteToVertex.find(site);
  if (found == storage_->siteToVertex.end()) {
    return std::nullopt;
  }
  return found->second;
}

SiteId CompilerTarget::siteForVertex(size_t vertex) const {
  assert(vertex < numSites() && "Compiler target vertex is out of range");
  return storage_->siteIds[vertex];
}

CompilerTarget::Connectivity::Kind
CompilerTarget::connectivityKind() const noexcept {
  return storage_->connectivityKind;
}

ArrayRef<CompilerTarget::Coupling> CompilerTarget::couplings() const noexcept {
  return storage_->couplings;
}

ArrayRef<CompilerTarget::Coupling>
CompilerTarget::interactionCouplings() const noexcept {
  if (storage_->interactionCouplings.empty()) {
    return couplings();
  }
  return storage_->interactionCouplings;
}

bool CompilerTarget::areAdjacent(size_t source, size_t target) const {
  assert(source < numSites() && target < numSites() &&
         "Compiler target vertex is out of range");
  if (connectivityKind() == Connectivity::Kind::AllToAll) {
    return source != target;
  }
  return llvm::is_contained(explicitNeighbours(source), target);
}

ArrayRef<size_t> CompilerTarget::explicitNeighbours(size_t vertex) const {
  assert(connectivityKind() == Connectivity::Kind::Explicit &&
         vertex < numSites());
  return storage_->adjacency[vertex];
}

void CompilerTarget::forEachNeighbour(
    size_t vertex, llvm::function_ref<void(size_t)> callback) const {
  assert(vertex < numSites() && "Compiler target vertex is out of range");
  if (connectivityKind() == Connectivity::Kind::AllToAll) {
    for (size_t neighbour = 0; neighbour < numSites(); ++neighbour) {
      if (neighbour != vertex) {
        callback(neighbour);
      }
    }
    return;
  }
  for (const auto neighbour : explicitNeighbours(vertex)) {
    callback(neighbour);
  }
}

size_t CompilerTarget::distanceBetween(size_t source, size_t target) const {
  assert(source < numSites() && target < numSites() &&
         "Compiler target vertex is out of range");
  if (connectivityKind() == Connectivity::Kind::AllToAll) {
    return source == target ? 0 : 1;
  }
  return distanceMatrix()[(source * numSites()) + target];
}

ArrayRef<uint32_t> CompilerTarget::distanceMatrix() const {
  if (connectivityKind() == Connectivity::Kind::AllToAll) {
    return {};
  }
  std::call_once(storage_->distancesOnce, [&] {
    const auto n = numSites();
    storage_->distances.assign(n * n, Storage::UNREACHABLE);
    SmallVector<size_t> worklist(n);
    MutableArrayRef<uint32_t> distances(storage_->distances);
    for (size_t vertex = 0; vertex < n; ++vertex) {
      storage_->computeDistances(vertex, distances.slice(vertex * n, n),
                                 worklist);
    }
  });
  return storage_->distances;
}

SmallVector<size_t> CompilerTarget::shortestPathBetween(size_t source,
                                                        size_t target) const {
  const auto distance = distanceBetween(source, target);
  SmallVector<size_t> path(distance + 1);
  path.front() = source;
  path.back() = target;
  for (size_t step = 1; step < distance; ++step) {
    const auto& neighbours = storage_->adjacency[path[step - 1]];
    // Undirected distances let each step read the same destination row.
    const auto* const next = llvm::find_if(neighbours, [&](size_t neighbour) {
      return storage_->distances[target * numSites() + neighbour] ==
             distance - step;
    });
    assert(next != neighbours.end() &&
           "Connected topology must have a distance-reducing neighbour");
    path[step] = *next;
  }
  return path;
}

size_t CompilerTarget::maxDegree() const noexcept {
  return storage_->maximumDegree;
}

CompilerTarget::NativeOperations::Kind
CompilerTarget::nativeOperationsKind() const noexcept {
  return storage_->nativeOperationsKind;
}

ArrayRef<CompilerTarget::OperationCapability>
CompilerTarget::operations() const noexcept {
  return storage_->operations;
}

bool CompilerTarget::supportsOperation(
    StringRef operationName, size_t arity,
    std::optional<size_t> numParameters) const {
  return storage_->supportsOperation(operationName, arity, numParameters);
}

bool CompilerTarget::supportsOperation(StringRef operationName, size_t arity,
                                       std::optional<size_t> numParameters,
                                       ArrayRef<SiteId> sites) const {
  return storage_->supportsOperation(operationName, arity, numParameters,
                                     sites);
}

bool CompilerTarget::supportsOperation(
    StringRef operationName, size_t arity, std::optional<size_t> numParameters,
    std::optional<ArrayRef<SiteId>> sites,
    ArrayRef<std::optional<double>> parameters) const {
  if (!parameters.empty()) {
    if (numParameters && *numParameters != parameters.size()) {
      return false;
    }
    numParameters = parameters.size();
  }
  return storage_->supportsOperation(
      operationName, arity, numParameters, sites, false, [&](size_t index) {
        return parameters.empty() ? std::nullopt : parameters[index];
      });
}

CompilerTarget::OperationMatch CompilerTarget::findOperation(
    StringRef name, size_t arity, ArrayRef<std::optional<double>> parameters,
    std::optional<ArrayRef<SiteId>> sites, size_t numControls,
    function_ref<bool(const OperationCapability&)> filter) const {
  return findOperation(
      name, arity, parameters.size(),
      [&](size_t index) { return parameters[index]; }, sites, numControls,
      filter);
}

CompilerTarget::OperationMatch CompilerTarget::findOperation(
    StringRef name, size_t arity, size_t numParameters,
    ParameterLookup parameterAt, std::optional<ArrayRef<SiteId>> sites,
    size_t numControls,
    function_ref<bool(const OperationCapability&)> filter) const {
  auto matches = parameterMatcher(parameterAt);
  const auto accepts = [&](const OperationCapability& operation) {
    return matches(operation) && (!filter || filter(operation));
  };
  return storage_->findOperation(name, arity, numParameters, sites, numControls,
                                 accepts);
}

CompilerTarget::OperationMatch CompilerTarget::Storage::findOperation(
    StringRef name, size_t arity, size_t numParameters,
    std::optional<ArrayRef<SiteId>> sites, size_t numControls,
    function_ref<bool(const OperationCapability&)> accepts) const {
  const auto select = [&](StringRef spelling, bool variadicOnly) {
    return findCapability(
        canonicalCandidates(spelling), arity, numParameters, sites,
        variadicOnly, [&](const OperationCapability& operation) {
          return (sites || coversAllSites(operation)) && accepts(operation);
        });
  };
  if (numControls != 0) {
    if (const auto* operation =
            select(qc::controlledGateName(name, numControls), false)) {
      return {.capability = operation, .genericControls = false};
    }
  }
  return {
      .capability = select(name, numControls != 0),
      .genericControls = numControls != 0,
  };
}

void CompilerTarget::forEachFixedParameters(
    qco::UnitaryOpInterface gate, size_t numControls,
    std::optional<ArrayRef<SiteId>> sites,
    function_ref<void(ArrayRef<std::optional<double>>)> visit) const {
  const auto collect = [&](const OperationCapability& cap) {
    const auto fixed = cap.fixedParameters();
    const auto parameterAt = [&](size_t i) -> mqt::FloatParameter {
      if (fixed[i]) {
        return *fixed[i];
      }
      return gate.getParameter(i);
    };
    if (!fixed.empty() && (cap.parameterBounds().empty() ||
                           matchesParameters(cap, parameterAt))) {
      visit(fixed);
    }
    return false;
  };
  (void)storage_->findOperation(
      gate.getBaseSymbol(), gate.getNumQubits() + numControls,
      gate.getNumParams(), sites, numControls, collect);
}

const CompilerTarget::OperationCapability* CompilerTarget::findNativeCall(
    StringRef name, size_t arity, ArrayRef<std::optional<double>> parameters,
    std::optional<ArrayRef<SiteId>> sites,
    function_ref<bool(const OperationCapability&)> filter) const {
  // An exact reported name takes precedence over compiler-name matching.
  const auto reported = storage_->reportedCapabilities.find(name);
  const auto candidates = reported != storage_->reportedCapabilities.end()
                              ? ArrayRef(reported->second)
                              : storage_->canonicalCandidates(name);
  return storage_->findCapability(
      candidates, arity, std::nullopt, sites, false,
      [&](const OperationCapability& operation) {
        if ((!sites && !storage_->coversAllSites(operation)) ||
            (filter && !filter(operation))) {
          return false;
        }
        const auto matches = [&](ArrayRef<std::optional<double>> values) {
          return values.size() == operation.numParameters() &&
                 matchesParameters(operation,
                                   [&](size_t i) { return values[i]; });
        };
        if (const auto alias = operation.nativeAlias()) {
          // A canonical spelling cannot identify which fixed parameters to
          // supply.
          return name == operation.name() &&
                 parameters.size() == alias->numNativeParameters() &&
                 matches(alias->expandParameters<std::optional<double>>(
                     parameters,
                     [](double value) { return std::optional(value); }));
        }
        return matches(parameters);
      });
}

bool CompilerTarget::supports(::mlir::Operation* operation) const {
  return supportsImpl(operation, std::nullopt);
}

bool CompilerTarget::supports(::mlir::Operation* operation,
                              ArrayRef<SiteId> sites) const {
  return supportsImpl(operation, sites);
}

bool CompilerTarget::supportsImpl(::mlir::Operation* operation,
                                  std::optional<ArrayRef<SiteId>> sites) const {
  if (operation == nullptr) {
    return false;
  }

  const auto supports = [&](StringRef name, size_t arity, size_t parameters,
                            bool variadicOnly = false,
                            ParameterLookup parameterAt = nullptr) {
    if (parameters == 1 && parameterAt && !storage_->fixedAngles.empty()) {
      if (const auto found = storage_->fixedAngles.find(name);
          found != storage_->fixedAngles.end()) {
        const auto angle = mqt::parameterToConstantDouble(*parameterAt(0));
        if (!angle || !std::isfinite(*angle)) {
          return false;
        }
        const auto candidates = storage_->matchingAngles(found->second, *angle);
        return storage_->findCapability(
                   candidates, arity, 1, sites, variadicOnly,
                   [&](const auto& cap) {
                     return (sites || storage_->coversAllSites(cap)) &&
                            cap.acceptsParameter(0, angle);
                   }) != nullptr;
      }
    }
    auto matches = parameterMatcher(parameterAt);
    return storage_->supportsOperation(
        name, arity, parameters, sites, variadicOnly, nullptr,
        [&](const auto& capability) {
          return (sites || storage_->coversAllSites(capability)) &&
                 matches(capability);
        });
  };

  if (auto unitary = dyn_cast<qco::UnitaryOpInterface>(operation)) {
    if (isa<qco::BarrierOp>(operation)) {
      return true;
    }
    if (auto controlled = dyn_cast<qco::CtrlOp>(operation)) {
      if (controlled.getNumControls() == 0) {
        return false;
      }
      auto body = mqt::getSoleBodyUnitary<qco::UnitaryOpInterface>(
          *controlled.getBody());
      if (!body || body.getNumQubits() != controlled.getNumTargets()) {
        return false;
      }
      const auto parameterAt = [&](size_t index) {
        return body.getParameter(index);
      };
      if (nativeOperationsKind() == NativeOperations::Kind::Explicit &&
          isStandardGate(body)) {
        return findOperation(body.getBaseSymbol(), controlled.getNumQubits(),
                             body.getNumParams(), parameterAt, sites,
                             controlled.getNumControls())
                   .capability != nullptr;
      }
      return supports(body.getBaseSymbol(), controlled.getNumQubits(),
                      body.getNumParams(), /*variadicOnly=*/true, parameterAt);
    }
    return supports(unitary.getBaseSymbol(), unitary.getNumQubits(),
                    unitary.getNumParams(), false,
                    [&](size_t index) { return unitary.getParameter(index); });
  }
  if (isa<qco::DelayOp>(operation)) {
    return supports("delay", 1, 1);
  }
  if (isa<qco::MeasureOp>(operation)) {
    return supports("measure", 1, 0);
  }
  if (isa<qco::ResetOp>(operation)) {
    return supports("reset", 1, 0);
  }
  return false;
}

bool CompilerTarget::supports(GateKind gate) const {
  return llvm::is_contained(storage_->supportedGates, gate);
}

bool CompilerTarget::supportsUnrestricted(GateKind gate) const {
  return storage_->supportsGate(gate, std::nullopt, AngleSupport::Unrestricted,
                                /*requireAllSites=*/true);
}

bool CompilerTarget::supports(GateKind gate, ArrayRef<SiteId> sites) const {
  return storage_->supportsGate(gate, sites);
}

bool CompilerTarget::supports(Entangler entangler) const {
  return storage_->supportsGate(entangler.gate, std::nullopt, entangler.angles,
                                true);
}

bool CompilerTarget::supports(Entangler entangler,
                              ArrayRef<SiteId> sites) const {
  return storage_->supportsGate(entangler.gate, sites, entangler.angles);
}

const std::optional<CompilerTarget::SynthesisBasis>&
CompilerTarget::synthesisBasis() const noexcept {
  return storage_->basis;
}

bool CompilerTarget::hasUniformOperationSupport() const noexcept {
  return storage_->allSiteCoverage.all();
}

bool CompilerTarget::hasUniformRoutingCosts() const noexcept {
  if (hasUniformOperationSupport()) {
    return true;
  }
  // Synthesis can reverse a CZ at no cost. Keep checking ordered placements
  // for every other capability, including optional gates on selected edges.
  return llvm::is_contained(synthesisEntanglers(),
                            Entangler{.gate = GateKind::CZ}) &&
         llvm::all_of(operations(), [&](const auto& op) {
           return storage_->coversAllSites(op) ||
                  (op.canonicalName() == "cz" &&
                   op.arity() == OperationCapability::Arity::fixed(2) &&
                   op.numParameters() == 0);
         });
}

bool CompilerTarget::supportsIndexedSynthesis() const noexcept {
  if (hasUniformOperationSupport()) {
    return true;
  }
  if (!storage_->basis ||
      (numSites() > 1 &&
       llvm::none_of(synthesisEntanglers(),
                     [&](Entangler gate) { return supports(gate); }))) {
    return false;
  }
  return llvm::all_of(std::array{StringRef{"measure"}, StringRef{"reset"}},
                      [&](StringRef name) {
                        return !storage_->capabilities.contains(name) ||
                               storage_->supportsOperation(
                                   name, 1, 0, std::nullopt, false, nullptr,
                                   [&](const auto& operation) {
                                     return storage_->coversAllSites(operation);
                                   });
                      });
}

ArrayRef<CompilerTarget::Entangler>
CompilerTarget::synthesisEntanglers() const noexcept {
  return entanglerCandidates().take_front(storage_->globalEntanglers);
}

ArrayRef<CompilerTarget::Entangler>
CompilerTarget::entanglerCandidates() const noexcept {
  return storage_->entanglers;
}

mqt::CompilationTargetAttr
CompilerTarget::buildAttribute(MLIRContext& context) const {
  Builder builder(&context);

  const auto stringAttr = [&](std::optional<StringRef> value) {
    return value ? builder.getStringAttr(*value) : StringAttr{};
  };
  const auto floatAttr = [&](std::optional<double> value) {
    return value ? builder.getF64FloatAttr(*value) : FloatAttr{};
  };
  const auto siteAttrs = llvm::map_to_vector(sites(), [&](const Site& site) {
    return mqt::SiteAttr::get(&context, site.id(), stringAttr(site.name()),
                              site.t1(), site.t2());
  });

  mqt::DurationUnitAttr durationUnitAttr;
  if (const auto& unit = durationUnit()) {
    durationUnitAttr = mqt::DurationUnitAttr::get(
        &context, builder.getStringAttr(unit->unit()),
        builder.getF64FloatAttr(unit->scaleFactor()));
  }

  const auto couplingAttrs =
      llvm::map_to_vector(couplings(), [&](const Coupling& edge) {
        return mqt::CouplingAttr::get(&context, edge.first, edge.second);
      });

  SmallVector<mqt::NativeOperationAttr> operationAttrs;
  operationAttrs.reserve(operations().size());
  for (const auto& operation : operations()) {
    const auto siteTupleAttrs = llvm::map_to_vector(
        operation.siteTuples(), [&](const SiteTuple& tuple) {
          return mqt::SiteTupleAttr::get(&context, tuple.sites(),
                                         tuple.duration(),
                                         floatAttr(tuple.fidelity()));
        });

    const auto arityKind =
        operation.arity().kind() == OperationCapability::Arity::Kind::Fixed
            ? mqt::OperationArityKind::Fixed
            : mqt::OperationArityKind::Variadic;
    const auto arityAttr = mqt::OperationArityAttr::get(
        &context, arityKind, operation.arity().value());
    ArrayAttr fixedParameters;
    if (!operation.fixedParameters().empty()) {
      SmallVector<Attribute> values;
      for (const auto parameter : operation.fixedParameters()) {
        values.push_back(parameter
                             ? Attribute(builder.getF64FloatAttr(*parameter))
                             : Attribute(builder.getUnitAttr()));
      }
      fixedParameters = builder.getArrayAttr(values);
    }
    ArrayAttr parameterBounds;
    if (!operation.parameterBounds().empty()) {
      SmallVector<Attribute> values;
      for (const auto& bounds : operation.parameterBounds()) {
        values.push_back(bounds ? Attribute(builder.getDenseF64ArrayAttr(
                                      {bounds->first, bounds->second}))
                                : Attribute(builder.getUnitAttr()));
      }
      parameterBounds = builder.getArrayAttr(values);
    }
    operationAttrs.emplace_back(mqt::NativeOperationAttr::get(
        &context, builder.getStringAttr(operation.name()), arityAttr,
        operation.numParameters(), siteTupleAttrs, operation.duration(),
        floatAttr(operation.fidelity()), fixedParameters,
        operation.canonicalName() != canonicalOperationName(operation.name())
            ? builder.getStringAttr(operation.canonicalName())
            : StringAttr{},
        parameterBounds));
  }

  const auto connectivity = connectivityKind() == Connectivity::Kind::AllToAll
                                ? mqt::ConnectivityKind::AllToAll
                                : mqt::ConnectivityKind::Explicit;
  const auto nativeOperations =
      nativeOperationsKind() == NativeOperations::Kind::Unrestricted
          ? mqt::NativeOperationsKind::Unrestricted
          : mqt::NativeOperationsKind::Explicit;
  return mqt::CompilationTargetAttr::get(
      &context, stringAttr(name()), siteAttrs, durationUnitAttr, connectivity,
      couplingAttrs, nativeOperations, operationAttrs,
      hasDeviceConstraints() ? UnitAttr{} : builder.getUnitAttr(),
      floatAttr(dt()));
}

} // namespace mlir
