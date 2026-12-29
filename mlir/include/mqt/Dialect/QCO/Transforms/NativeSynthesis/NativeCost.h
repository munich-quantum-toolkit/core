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
#include "mqt/Dialect/QCO/Transforms/Decomposition/Weyl.h"
#include "mqt/Dialect/QCO/Utils/Matrix.h"
#include "mqt/Dialect/QCO/Utils/WireIterator.h"

#include "mlir/Support/LLVM.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/SmallVector.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <optional>
#include <utility>
#include <vector>

namespace mlir::qco {

class UnitaryOpInterface;

/// Return the forward matrix of a constant single-qubit run member.
[[nodiscard]] std::optional<Matrix2x2>
oneQubitRunMemberMatrix(UnitaryOpInterface unitary);

/// Can this interaction still skip ranking on a uniform basis without iSWAP?
[[nodiscard]] bool preservesRunCost(UnitaryOpInterface gate,
                                    bool& requiresIdentity);

/// Gate data and lazily computed Weyl coordinates shared by routing trials.
///
/// Construction requires linear QCO IR. Supplying a target also caches
/// two-qubit gate data for repeated traversal. Only that mode borrows
/// the target and the original gates. Keep their parameters unchanged.
class NativeCostTable {
  struct Gate {
    const Matrix4x4* matrix = nullptr;
    std::optional<size_t> cost;
    std::optional<uint8_t> weylVertex;
    bool isolated = false;
  };

public:
  /// A uniform-cost gate with no adjacent inverse candidate.
  ///
  /// The handle borrows this table and the original wire connections.
  using RecordedPair = const Gate*;

  /// Return null for gates that still require live cost or inverse checks.
  [[nodiscard]] RecordedPair recordedPair(Operation* op) const;

  static std::unique_ptr<const NativeCostTable>
  precompute(Operation* root, uint64_t seed,
             const CompilerTarget* target = nullptr);

private:
  friend class NativeCostAnalysis;
  friend class NativeCostTracker;
  const CompilerTarget* target_ = nullptr;
  DenseMap<Operation*, Gate> gates_;
  // Native costs of the four Weyl vertices on a uniform routing graph.
  std::array<std::optional<size_t>, 4> vertexCosts_;

  struct Entry {
    Matrix4x4 matrix;
    std::optional<std::array<double, 3>> coordinates;
  };

  struct Slot {
    std::once_flag once;
    std::unique_ptr<Entry> entry;
  };
  uint64_t seed_ = 0;
  // Stable addresses even when the next gate needs a new matrix.
  std::deque<Matrix4x4> matrices_;
  mutable std::vector<Slot> slots_;
};

/// Read-only native synthesis decisions with bounded numerical caches.
///
/// Keep instances local to a routing state or synthesis invocation. They retain
/// no IR handles or target state. Supplied sites follow operand order and match
/// the operation's arity. Unavailable results cover unsupported lowering and
/// numerical failure.
class NativeCostAnalysis {
public:
  using Sites = std::optional<ArrayRef<CompilerTarget::SiteId>>;

  /// The optional shared table must outlive this analysis.
  ///
  /// Routing uses compact coordinates with a local fallback; emission caches
  /// full decompositions.
  explicit NativeCostAnalysis(uint64_t seed,
                              const NativeCostTable* shared = nullptr)
      : seed_(seed), shared_(shared) {}

  /// Construct a recipe only if its count passes the optional benefit test.
  ///
  /// The returned reference is invalidated by the next decomposition query.
  const std::optional<decomposition::TwoQubitNativeDecomposition>&
  decompose(const Matrix4x4& matrix, CompilerTarget::Entangler entangler,
            function_ref<bool(size_t)> improves = {});

  struct Selection {
    CompilerTarget::Entangler entangler;
    bool reverse;
    size_t count;
  };

  struct SelectedDecomposition {
    Selection selection;
    const decomposition::TwoQubitNativeDecomposition* native;
  };

  /// Minimize native interactions. On ties, avoid bounded rotations,
  /// then preserve target order.
  [[nodiscard]] std::optional<Selection>
  select(const Matrix4x4& matrix, const CompilerTarget& target, Sites sites);
  [[nodiscard]] static std::optional<Selection>
  select(size_t rotations, const CompilerTarget& target, Sites sites);

  /// Fusion before routing keeps more choices open for later rewrites.
  enum class Stage : uint8_t { BeforeRouting, NativeSynthesis };

  /// Construct the cheapest supported recipe, trying the next on failure.
  ///
  /// The optional benefit test runs before factor construction. Rejection
  /// stops selection, so accepting a count must also accept smaller counts.
  /// Before routing, preserve the target's preferred basis on ties so that
  /// rotations can still fuse. The next query invalidates the pointer.
  [[nodiscard]] std::optional<SelectedDecomposition>
  decompose(const Matrix4x4& matrix, const CompilerTarget& target, Sites sites,
            function_ref<bool(size_t)> improves = {},
            Stage stage = Stage::NativeSynthesis);

  /// Native two-qubit count.
  ///
  /// Supply the operation matrix when it is already available in operand order.
  /// Unavailable lowering is never a zero-cost gate.
  std::optional<size_t> operationCost(UnitaryOpInterface operation,
                                      const CompilerTarget& target, Sites sites,
                                      const Matrix4x4* knownMatrix = nullptr);
  std::optional<size_t> matrixCost(const Matrix4x4& matrix,
                                   const CompilerTarget& target, Sites sites);
  std::optional<size_t> swapCost(const CompilerTarget& target,
                                 ArrayRef<CompilerTarget::SiteId> sites);

  /// Preserve individual lowering unless resynthesis strictly reduces count.
  size_t runCost(const Matrix4x4& matrix, size_t separateCost,
                 const CompilerTarget& target, Sites sites);

private:
  std::optional<std::array<double, 3>> coordinates(
      const Matrix4x4& matrix,
      std::optional<decomposition::TwoQubitWeylDecomposition>* computed =
          nullptr);
  const std::optional<decomposition::TwoQubitNativeDecomposition>&
  cachedDecompose(const Matrix4x4& matrix, CompilerTarget::Entangler entangler,
                  std::optional<decomposition::TwoQubitWeylDecomposition>& weyl,
                  function_ref<bool(size_t)> improves = {});

  struct DecompositionEntry {
    Matrix4x4 matrix;
    CompilerTarget::Entangler entangler;
    std::optional<decomposition::TwoQubitNativeDecomposition> native;
  };
  static constexpr size_t CACHE_SIZE = 64;
  uint64_t seed_;
  const NativeCostTable* shared_;
  // Allocate on first use. A hash selects a slot, never a recipe.
  std::vector<std::optional<NativeCostTable::Entry>> coordinates_;
  std::vector<std::optional<DecompositionEntry>> decompositions_;
};

/// Estimate a routed block without building IR.
///
/// Vertices use the target's dense numbering. Pending runs occupy disjoint
/// physical pairs; state is O(sites). Depth counts qubit dependencies only,
/// without classical scheduling.
class NativeCostTracker {
public:
  /// The optional SWAP cost must hold on every coupling of the target.
  NativeCostTracker(const CompilerTarget& target, uint64_t seed,
                    const NativeCostTable* shared = nullptr,
                    std::optional<size_t> uniformSwapCost = std::nullopt);

  /// Start a traversal with empty accounting state, retaining numerical caches.
  ///
  /// Refinement only needs pending runs for local SWAP decisions. Disable
  /// totals when the traversal will not query the final score.
  void reset(WireDirection direction, bool trackTotals = true);

  /// Observe one original operation in traversal order, with vertices in its
  /// operand order.
  ///
  /// Matrices always represent forward circuit execution.
  void append(Operation* operation, ArrayRef<size_t> vertices);
  /// Score a non-null pair from this tracker's table before rewiring.
  void appendRecordedPair(NativeCostTable::RecordedPair pair, size_t a,
                          size_t b);
  /// Observe a numeric single-qubit gate with zero entangler cost.
  void appendSingle(const Matrix2x2& matrix, size_t vertex);
  /// Observe a routing SWAP before updating the logical-to-physical layout.
  void appendSwap(size_t first, size_t second);
  /// End pending runs before entering another region; retain this block's
  /// depth.
  void flush();
  /// Include a finished nested block once, without execution-frequency weights.
  void merge(NativeCostTracker& child);
  /// Estimate when a site becomes free, charging one gate for a pending pair.
  [[nodiscard]] size_t estimatedDepth(size_t site) const {
    const auto partner = partners_[site];
    return partner == partners_.size()
               ? depths_[site]
               : std::max(depths_[site], depths_[partner]) + 1;
  }
  /// Count and depth already charged, excluding runs that can still fuse.
  [[nodiscard]] std::pair<size_t, size_t> committedScore() const {
    return {count_, depth_};
  }
  /// Return count and depth if lowering is available and totals are enabled.
  std::optional<std::pair<size_t, size_t>> score();
  /// Signed first-SWAP adjustment: extended run minus current and standalone
  /// costs.
  ///
  /// Append in forward traversal; prepend in backward traversal. May be
  /// positive. Does not consume the pending run. Assumes first < second.
  int64_t swapCostAdjustment(size_t first, size_t second,
                             size_t standaloneCost);

private:
  struct Run {
    Matrix4x4 matrix;
    size_t separateCost = 0;
    // Only another two-qubit gate can change a known Weyl vertex.
    std::optional<uint8_t> weylVertex;
    bool composed = false;
  };

  [[nodiscard]] size_t vertexCost(size_t a, size_t b, size_t vertex,
                                  size_t separate) const;
  size_t pendingCost(size_t a, size_t b);
  void flush(size_t vertex);
  void appendPair(const Matrix4x4& matrix, size_t cost, size_t a, size_t b,
                  std::optional<uint8_t> weylVertex);
  void charge(size_t cost, size_t a, size_t b);

  const CompilerTarget& target_;
  NativeCostAnalysis analysis_;
  const NativeCostTable* prepared_;
  std::optional<size_t> uniformSwapCost_;
  // Keep per-site matrix buffers on the heap to limit each tracker's size.
  SmallVector<Run, 0> runs_;
  SmallVector<size_t> partners_;
  SmallVector<size_t> depths_;
  SmallVector<std::optional<Matrix2x2>, 0> trailingGates_;
  WireDirection direction_ = WireDirection::Forward;
  /// Immediate inverse pairs are consumed in traversal order.
  SmallPtrSet<Operation*, 4> cancellations_;
  size_t count_ = 0;
  size_t depth_ = 0;
  bool available_ = true;
  bool trackTotals_ = true;
};

} // namespace mlir::qco
