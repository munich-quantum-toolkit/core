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

#include "mqt/Compiler/Target.h"

#include "mlir/Support/LLVM.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/SmallVector.h"

#include <cstddef>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

namespace mlir {

class AnalysisManager;
class Operation;
class Pass;
class RewriterBase;
class Value;
namespace qc {
class CtrlOp;
} // namespace qc

/// Return the required operand reversal, or no value for a non-native CZ.
[[nodiscard]] std::optional<bool> reverseNativeCZ(const CompilerTarget& target,
                                                  CompilerTarget::SiteId a,
                                                  CompilerTarget::SiteId b);

/// Visit virtual CZ routes through sites excluded from program-qubit placement.
///
/// The callback receives the moving qubit, stationary qubit, resonator, and
/// whether the native CZ lists the resonator first.
void forEachVirtualCZ(
    const CompilerTarget& target, ArrayRef<CompilerTarget::SiteId> sites,
    function_ref<void(CompilerTarget::SiteId, CompilerTarget::SiteId,
                      CompilerTarget::SiteId, bool)>
        visit);

/// Calibrated virtual CZs shared by placement and MOVE insertion.
///
/// Only target information is cached. Site values and gate order come
/// from the current IR in each pass.
struct ResonatorAnalysis {
  using SiteId = CompilerTarget::SiteId;
  struct Pair {
    SmallVector<SiteId, 2> forward;
    SmallVector<SiteId, 2> reverse;
    std::optional<SmallVector<size_t, 2>> eligible;

    /// Return the bus and whether the lower-numbered site moves.
    [[nodiscard]] std::pair<SiteId, bool> closedRoute() const {
      return forward.empty() ? std::pair{reverse.front(), false}
                             : std::pair{forward.front(), true};
    }
  };
  std::vector<SiteId> computational;
  SmallVector<SiteId> buses;
  DenseMap<SiteId, size_t> busIndex;
  DenseMap<std::pair<size_t, SiteId>, bool> busFirst;
  DenseMap<CompilerTarget::Coupling, Pair> pairs;

  ResonatorAnalysis(Operation*, AnalysisManager& analyses);
  ArrayRef<size_t> commonBuses(const CompilerTarget& target, SiteId a,
                               SiteId b);
};

/// Match a controlled Z. Only closed visits may move around supporting
/// classical operations in the control body.
[[nodiscard]] bool isResonatorCZ(qc::CtrlOp ctrl, bool allowSupport = false);

/// Retarget a single-control, single-target CZ.
void setCZOperands(RewriterBase& rewriter, qc::CtrlOp ctrl, Value control,
                   Value target);

/// Place allocated QC wires and expand routing SWAPs before MOVE insertion.
[[nodiscard]] std::unique_ptr<Pass> createMapResonatorQubitsPass();

/// Route static virtual QC CZs using the attached execution target.
///
/// In function body blocks, schedule runs of static CZs and single-qubit R
/// rotations to share MOVEs through buses that support either endpoint as
/// the resident. Other virtual CZs use a closed MOVE pair.
/// Follow the target's native CZ operand order and schedule independent
/// terminal readout after MOVEs. Run after QCO-to-QC conversion.
///
/// Without a target, leave the module unchanged. Diagnose invalid target
/// environments. A resonator used for a virtual CZ must not already hold a
/// state from an explicit MOVE in the input. The pass assumes this
/// precondition.
[[nodiscard]] std::unique_ptr<Pass> createLowerResonatorCZPass();

} // namespace mlir
