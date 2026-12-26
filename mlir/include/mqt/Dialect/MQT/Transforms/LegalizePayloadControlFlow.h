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

#include "mlir/IR/Value.h"
#include "mlir/Support/LLVM.h"

#include "llvm/ADT/APInt.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/StringRef.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>

namespace mlir {
class ConversionTarget;
class ModuleOp;
class Operation;
class PayloadSpecification;
class RewritePatternSet;
class TargetEnvironmentAnalysis;
namespace scf {
class ForOp;
class WhileOp;
} // namespace scf
} // namespace mlir

namespace mlir::mqt {

/// Structured control-flow capabilities of a payload.
enum class PayloadControlFeature : uint8_t {
  ForwardBranching,
  CountedIteration,
  ConditionalLoop,
  MultiwayBranching,
  Count,
};

/// Payload limits shared by structured control-flow legalization and unrolling.
class PayloadControlSupport {
public:
  /// Read an explicit payload, or the attached target environment when empty.
  ///
  /// Diagnose invalid specifications and return no support on failure.
  [[nodiscard]] static std::optional<PayloadControlSupport>
  read(ModuleOp moduleOp, const TargetEnvironmentAnalysis& analysis,
       StringRef specification = {});

  [[nodiscard]] static PayloadControlSupport
  forPayload(const PayloadSpecification& payload);

  /// Keep branches and loops but expand switches into Boolean branches.
  [[nodiscard]] static PayloadControlSupport branchesAndLoops() {
    PayloadControlSupport support;
    support.get(PayloadControlFeature::ForwardBranching).usable = true;
    support.get(PayloadControlFeature::CountedIteration).usable = true;
    support.get(PayloadControlFeature::ConditionalLoop).usable = true;
    return support;
  }

  [[nodiscard]] bool supportsIndexedQubits() const { return indexedQubits_; }

  /// Keep whole register reads available for constrained comparisons.
  [[nodiscard]] bool requiresRegisterEquality() const {
    return get(PayloadControlFeature::ForwardBranching)
        .requiresRegisterEquality;
  }

  /// Validate the condition and branch bodies against forward-branching limits.
  [[nodiscard]] bool coversBranch(Operation* operation, Value condition,
                                  uint64_t depth) const;
  [[nodiscard]] bool coversBranch(Operation* operation, Value condition) const;

  /// Validate a branch with bodies emitted by an exporter.
  ///
  /// A null condition represents a generated single-bit local variable.
  [[nodiscard]] bool coversBranch(Value condition, uint64_t depth,
                                  function_ref<bool()> unitaryBranches) const;
  [[nodiscard]] bool coversDepth(PayloadControlFeature feature,
                                 Operation* operation) const;
  [[nodiscard]] bool coversDepth(PayloadControlFeature feature,
                                 uint64_t depth) const;
  [[nodiscard]] bool
  coversIteration(PayloadControlFeature feature, Operation* operation,
                  const std::optional<llvm::APInt>& tripCount) const;
  [[nodiscard]] bool
  coversIteration(PayloadControlFeature feature, uint64_t depth,
                  const std::optional<llvm::APInt>& tripCount) const;
  [[nodiscard]] bool coversMultiwayBranching(Operation* operation,
                                             uint64_t caseCount) const;
  [[nodiscard]] bool coversMultiwayBranching(uint64_t depth,
                                             uint64_t caseCount) const;

  /// Check expansion of a switch with at least one explicit case.
  [[nodiscard]] bool canLowerSwitch(Operation* operation,
                                    uint64_t caseCount) const;

private:
  struct CapabilityGroup {
    bool usable = false;
    std::optional<uint64_t> maxNestingDepth;
    std::optional<uint64_t> maxIterationCount;
    std::optional<uint64_t> maxCaseCount;
    std::optional<uint64_t> maxConditionWidth;
    bool requiresRegisterEquality = false;
    bool unitaryOnlyBranches = false;
  };

  [[nodiscard]] const CapabilityGroup& get(PayloadControlFeature feature) const;
  [[nodiscard]] CapabilityGroup& get(PayloadControlFeature feature);
  [[nodiscard]] static uint64_t controlDepth(Operation* operation);
  [[nodiscard]] static bool isStructuredControl(Operation* operation);
  static void applyConstraint(CapabilityGroup& group,
                              PayloadControlFeature feature, StringRef id,
                              uint64_t value);

  std::array<CapabilityGroup, static_cast<size_t>(PayloadControlFeature::Count)>
      groups_{};
  bool indexedQubits_ = false;
};

/// A signed, increasing while loop with an optional continuation flag.
struct CountedWhile {
  unsigned induction;
  Value upper;
  Value step;
  BlockArgument active;
  /// The leading index or i64 counter cannot wrap and its exit value is unused.
  bool canElideInduction;
};

/// Match a pure range test and positive constant increment.
[[nodiscard]] std::optional<CountedWhile> matchCountedWhile(scf::WhileOp loop);

/// Return the exact trip count of a loop with literal bounds and step.
[[nodiscard]] std::optional<llvm::APInt>
getExactConstantTripCount(scf::ForOp loop);

/// Add SCF legality rules and switch lowering, optionally including QCO
/// branches after the caller has verified their linear state.
///
/// Reject other branch interfaces except scf.execute_region. Callers can add
/// dialect-specific rules and patterns before applying partial conversion.
/// The support object must outlive the target and patterns.
void populatePayloadControlFlowPatternsAndLegality(
    ConversionTarget& target, RewritePatternSet& patterns,
    const PayloadControlSupport& support, bool includeQCO = false);

} // namespace mlir::mqt
