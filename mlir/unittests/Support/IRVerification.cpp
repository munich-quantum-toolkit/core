/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "Support/IRVerification.h"

#include "mqt/Dialect/CBit/IR/CBitOps.h"
#include "mqt/Dialect/QC/IR/QCOps.h"
#include "mqt/Dialect/QCO/IR/QCOInterfaces.h"
#include "mqt/Dialect/QCO/IR/QCOOps.h"
#include "mqt/Dialect/QCO/Utils/WireIterator.h"
#include "mqt/Dialect/QTensor/IR/QTensorOps.h"

#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/Attributes.h"
#include "mlir/IR/Block.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/OperationSupport.h"
#include "mlir/IR/Region.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Transforms/RegionUtils.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallBitVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/Casting.h"

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <iterator>

using namespace mlir;

bool areModulesStructurallyEquivalent(ModuleOp lhs, ModuleOp rhs) {
  IRMapping mapping;
  bool consistent = true;
  const auto matchValue = [&](Value lhsValue, Value rhsValue) {
    if (auto mapped = mapping.lookupOrNull(lhsValue)) {
      return success(mapped == rhsValue);
    }
    mapping.map(lhsValue, rhsValue);
    return success();
  };
  // A use can precede its definition in region order. Check that each later
  // definition agrees with the correspondence established by its uses.
  const auto markValue = [&](Value lhsValue, Value rhsValue) {
    consistent &= succeeded(matchValue(lhsValue, rhsValue));
  };
  return OperationEquivalence::isEquivalentTo(
             lhs, rhs, matchValue, markValue,
             OperationEquivalence::IgnoreLocations |
                 OperationEquivalence::IgnoreCommutativity) &&
         consistent;
}

namespace {
struct TensorMapping {
  /// Maps all tensor values of the lhs to its equiv group.
  DenseMap<Value, size_t> lhsEquivGroups;
  /// Maps all tensor values of the rhs to its equiv group.
  DenseMap<Value, size_t> rhsEquivGroups;
  /// Maps the i-th group of lhs to the j-th group of rhs.
  DenseMap<size_t, size_t> equivGroupMapping;

  /// Map equivalence group identifiers of two tensors.
  void map(Value lhs, Value rhs) {
    equivGroupMapping[lhsEquivGroups[lhs]] = rhsEquivGroups[rhs];
  }

  /// Return true if the given tensor values have the same equiv group.
  [[nodiscard]] bool equals(Value lhs, Value rhs) const {
    const auto i = lhsEquivGroups.at(lhs);
    return equivGroupMapping.at(i) == rhsEquivGroups.at(rhs);
  }

  /// Return true if the given lhs value takes part in the equivalence tracking.
  ///
  /// Only tensors reachable from a `qtensor` allocation are tracked; builtin
  /// tensors of qubits are compared through the regular SSA mapping.
  [[nodiscard]] bool tracksLhs(Value lhs) const {
    return lhsEquivGroups.contains(lhs);
  }

  /// Return true if the given rhs value takes part in the equivalence
  /// tracking.
  [[nodiscard]] bool tracksRhs(Value rhs) const {
    return rhsEquivGroups.contains(rhs);
  }
};
} // namespace

static bool compareRegions(Region& lhs, Region& rhs,
                           SetVector<Operation*>& lhsClosed,
                           SetVector<Operation*>& rhsClosed, IRMapping& m,
                           TensorMapping& tm);

/// Recursively initialize the equivalence group for a tensor value.
static void initEquivGroup(Value tensor, size_t id,
                           DenseMap<Value, size_t>& group) {
  for (qco::WireIterator it(tensor); it != std::default_sentinel; ++it) {
    group[it.value()] = id;
    auto* op = it.operation();
    if (op == nullptr) {
      continue;
    }
    if (isa<qco::IfOp, qco::IndexSwitchOp>(op)) {
      auto inputs = cast<qco::WireOpInterface>(op).getInputQubits();
      const auto input = llvm::find(inputs, std::prev(it).value());
      assert(input != inputs.end());
      const auto index = std::distance(inputs.begin(), input);
      for (auto& region : op->getRegions()) {
        initEquivGroup(region.getArgument(index), id, group);
      }
    } else if (auto forOp = dyn_cast<scf::ForOp>(op)) {
      auto arg = forOp.getTiedLoopRegionIterArg(cast<OpResult>(it.value()));
      initEquivGroup(arg, id, group);
    } else if (auto whileOp = dyn_cast<scf::WhileOp>(op)) {
      const auto init = llvm::find(whileOp.getInits(), std::prev(it).value());
      assert(init != whileOp.getInits().end());
      const auto initNumber = static_cast<unsigned>(
          std::distance(whileOp.getInits().begin(), init));
      initEquivGroup(whileOp.getBeforeBody()->getArgument(initNumber), id,
                     group);
      auto result = cast<OpResult>(it.value());
      initEquivGroup(
          whileOp.getAfterBody()->getArgument(result.getResultNumber()), id,
          group);
    }
  }
}

/// Generate equivalence group for all allocated and created tensors.
static DenseMap<Value, size_t> getEquivGroup(ModuleOp mod) {
  size_t id = 0;
  DenseMap<Value, size_t> group;

  mod->walk([&](Operation* op) {
    if (auto alloc = dyn_cast<qtensor::AllocOp>(op)) {
      initEquivGroup(alloc.getResult(), id, group);
      ++id;
    } else if (auto from = dyn_cast<qtensor::FromElementsOp>(op)) {
      initEquivGroup(from.getResult(), id, group);
      ++id;
    }
  });

  return group;
}

/// Compare values using the established SSA or tensor correspondence.
static bool compareValues(Value lhs, Value rhs, const IRMapping& mapping,
                          const TensorMapping& tensors) {
  if (tensors.tracksLhs(lhs)) {
    return tensors.tracksRhs(rhs) && tensors.equals(lhs, rhs);
  }
  return mapping.lookupOrNull(lhs) == rhs;
}

/// Each operand must match exactly one operand in the same segment.
static FailureOr<SmallVector<size_t>> getPermutation(ValueRange lhs,
                                                     ValueRange rhs,
                                                     const IRMapping& m,
                                                     const TensorMapping& tm) {
  if (lhs.size() != rhs.size()) {
    return failure();
  }
  SmallVector<size_t> permutation;
  llvm::SmallBitVector used(rhs.size());
  for (const auto value : lhs) {
    const auto it = llvm::find_if(
        rhs, [&](Value other) { return compareValues(value, other, m, tm); });
    if (it == rhs.end()) {
      return failure();
    }
    const auto index = static_cast<unsigned>(it - rhs.begin());
    if (used.test(index)) {
      return failure();
    }
    used.set(index);
    permutation.push_back(index);
  }
  return permutation;
}

namespace {
struct WireOperands {
  Value selector;
  ValueRange controls;
  ValueRange targets;
};
} // namespace

static WireOperands getWireOperands(Operation* op) {
  if (auto ctrl = dyn_cast<qc::CtrlOp>(op)) {
    return {{}, ctrl.getControls(), ctrl.getTargets()};
  }
  if (auto ctrl = dyn_cast<qco::CtrlOp>(op)) {
    return {{}, ctrl.getInputControls(), ctrl.getInputTargets()};
  }
  return {
      op->getOperand(0),
      {},
      cast<qco::WireOpInterface>(op).getInputQubits(),
  };
}

/// Use the same target permutation for all regions and their parent results.
/// Commit the mappings only after both segments match.
static bool matchWires(Operation* lhs, Operation* rhs, IRMapping& m,
                       const TensorMapping& tm) {
  const auto left = getWireOperands(lhs);
  const auto right = getWireOperands(rhs);
  if (left.selector && !compareValues(left.selector, right.selector, m, tm)) {
    return false;
  }
  const auto controls = getPermutation(left.controls, right.controls, m, tm);
  const auto targets = getPermutation(left.targets, right.targets, m, tm);
  if (failed(controls) || failed(targets)) {
    return false;
  }

  const auto map = [&](ValueRange a, ValueRange b, ArrayRef<size_t> order) {
    for (auto [i, j] : llvm::enumerate(order)) {
      m.map(a[i], b[j]);
    }
  };
  for (auto [a, b] : llvm::zip_equal(lhs->getRegions(), rhs->getRegions())) {
    map(a.getArguments(), b.getArguments(), *targets);
  }
  if (isa<qc::CtrlOp>(lhs)) {
    return true;
  }
  // Branches return a positional classical prefix where ctrl returns controls.
  const auto a = lhs->getResults().drop_back(targets->size());
  const auto b = rhs->getResults().drop_back(targets->size());
  if (left.selector) {
    m.map(a, b);
  } else {
    map(a, b, *controls);
  }
  map(lhs->getResults().take_back(targets->size()),
      rhs->getResults().take_back(targets->size()), *targets);
  return true;
}

static bool matchOperations(Operation* lhs, Operation* rhs, IRMapping& m,
                            TensorMapping& tm) {

  // Compare top-level signature-like characteristics.

  if (lhs->getName() != rhs->getName() ||
      lhs->getNumOperands() != rhs->getNumOperands() ||
      lhs->getOperandTypes() != rhs->getOperandTypes() ||
      lhs->getNumResults() != rhs->getNumResults() ||
      lhs->getResultTypes() != rhs->getResultTypes() ||
      lhs->getNumRegions() != rhs->getNumRegions() ||
      lhs->getNumSuccessors() != rhs->getNumSuccessors() ||
      lhs->getAttrDictionary() != rhs->getAttrDictionary()) {
    return false;
  }

  for (auto [lhsSuccessor, rhsSuccessor] :
       llvm::zip_equal(lhs->getSuccessors(), rhs->getSuccessors())) {
    if (m.lookupOrNull(lhsSuccessor) != rhsSuccessor) {
      return false;
    }
  }

  if (isa<qc::CtrlOp, qco::CtrlOp, qco::IfOp, qco::IndexSwitchOp>(lhs)) {
    return matchWires(lhs, rhs, m, tm);
  }
  if (isa<qco::YieldOp>(lhs)) {
    // Controls are the only parent results not supplied by qco.yield.
    auto parentResults =
        lhs->getParentOp()->getResults().take_back(lhs->getNumOperands());
    const auto rhsOffset =
        rhs->getParentOp()->getNumResults() - rhs->getNumOperands();
    for (auto [value, result] :
         llvm::zip_equal(lhs->getOperands(), parentResults)) {
      const auto position = cast<OpResult>(m.lookup(result)).getResultNumber();
      if (!compareValues(value, rhs->getOperand(position - rhsOffset), m, tm)) {
        return false;
      }
    }
  } else {
    for (auto [lhsOperand, rhsOperand] :
         llvm::zip_equal(lhs->getOperands(), rhs->getOperands())) {
      if (!compareValues(lhsOperand, rhsOperand, m, tm)) {
        return false;
      }
    }
  }

  if (isa<qtensor::AllocOp, qtensor::FromElementsOp>(lhs)) {
    tm.map(lhs->getResult(0), rhs->getResult(0));
  } else {
    m.map(lhs->getResults(), rhs->getResults());
  }
  return true;
}

/// Extract and return "ready" operations.
///
/// These are operations that are independent from each other.
static SetVector<Operation*> getReadyOps(const SetVector<Operation*>& open,
                                         const SetVector<Operation*>& closed) {
  const auto isReady = [&closed](Value v) {
    if (isa<BlockArgument>(v)) {
      return true;
    }
    return closed.contains(v.getDefiningOp());
  };

  SetVector<Operation*> ready;
  Operation* firstEffect = nullptr;
  bool blockedEffects = false;
  for (Operation* op : open) {
    if (ready.contains(op)) {
      continue;
    }

    // SSA dependencies do not order writes to QC references or other memory.
    // Fresh QC/CBit/QCO allocations and independently owned linear quantum
    // disposal can commute; SSA dependencies preserve their lifetimes.
    // Module symbols are definitions, not execution-order dependencies.
    if (!isMemoryEffectFree(op) &&
        !(isa<SymbolOpInterface>(op) && isa<ModuleOp>(op->getParentOp())) &&
        !isa<cbit::AllocOp, qc::AllocOp, qco::AllocOp, qco::SinkOp,
             qtensor::AllocOp, qtensor::DeallocOp>(op)) {
      if (firstEffect != nullptr) {
        if (blockedEffects ||
            !(isa<qc::DeallocOp>(firstEffect) && isa<qc::DeallocOp>(op))) {
          blockedEffects = true;
          continue;
        }
      } else {
        firstEffect = op;
      }
    }
    SetVector<Value> captures;
    getUsedValuesDefinedAbove(op->getRegions(), captures);
    if (!llvm::all_of(captures, isReady)) {
      continue;
    }

    if (isa<qtensor::InsertOp, qtensor::ExtractOp>(op)) {
      // Accesses can commute only after their input tensor is available.
      // Both operations thread the tensor through result zero and put the
      // index last; insert also consumes a scalar before its tensor operand.
      const bool isInsert = isa<qtensor::InsertOp>(op);
      if (!isReady(op->getOperand(isInsert ? 1 : 0))) {
        continue;
      }
      llvm::SmallDenseSet<int64_t> indices;
      for (Operation* access = op;
           open.contains(access) && access->getName() == op->getName();
           access = *access->getResult(0).user_begin()) {
        auto indexValue = access->getOperands().back();
        auto index = getConstantIntValue(indexValue);
        // Only distinct constant slots commute; dynamic accesses need an alias
        // proof.
        if ((access != op && !index) ||
            (index && !indices.insert(*index).second)) {
          break;
        }
        if (isReady(indexValue) &&
            (!isInsert || isReady(access->getOperand(0)))) {
          ready.insert(access);
        }
        if (!index) {
          break;
        }
      }
    } else if (auto dealloc = dyn_cast<qtensor::DeallocOp>(op)) {

      bool fullChain{true};
      for (qco::WireIterator it(dealloc.getTensor());
           it != std::default_sentinel; --it) {
        if (!isReady(it.value())) {
          fullChain = false;
          break;
        }
      }
      if (fullChain) {
        ready.insert(dealloc);
      }

    } else {

      // Otherwise, simply check if all operands are ready.

      if (llvm::all_of(op->getOperands(), isReady)) {
        ready.insert(op);
      }
    }
  }

  return ready;
}

static bool compareBlocks(Block& lhs, Block& rhs,
                          SetVector<Operation*>& lhsClosed,
                          SetVector<Operation*>& rhsClosed, IRMapping& m,
                          TensorMapping& tm) {
  SetVector<Operation*> lhsOpen;
  SetVector<Operation*> rhsOpen;

  for_each(lhs.getOperations(), [&](auto& op) { lhsOpen.insert(&op); });
  for_each(rhs.getOperations(), [&](auto& op) { rhsOpen.insert(&op); });

  // Compare block operations topologically.

  while (true) {
    const auto lhsReady = getReadyOps(lhsOpen, lhsClosed);
    const auto rhsReady = getReadyOps(rhsOpen, rhsClosed);

    if (lhsReady.empty() && rhsReady.empty()) {
      break;
    }

    if (lhsReady.size() != rhsReady.size()) {
      return false;
    }

    // Because there may be multiple structural equivalent operations (think
    // arith.constant, for example), we apply the assumption that the first
    // occurrence on the lhs corresponds to the first one on the rhs, etc.

    DenseSet<Operation*> matched;
    matched.reserve(rhsReady.size());

    for (Operation* lhsOp : lhsReady) {
      SetVector<Operation*>::iterator it = rhsReady.begin();
      for (; it != rhsReady.end(); it = std::next(it)) {
        Operation* rhsOp = *it;

        if (matched.contains(rhsOp)) {
          continue;
        }

        if (matchOperations(lhsOp, rhsOp, m, tm)) {
          matched.insert(rhsOp);

          m.map(lhsOp, rhsOp);
          break;
        }
      }

      if (it == rhsReady.end()) {
        return false;
      }
    }

    // At this point, we've successfully matched each operation on the lhs
    // with one on the rhs. Subsequently, update the open and closed sets and
    // recursively compare the nested regions of each operation pair.

    lhsOpen.set_subtract(lhsReady);
    lhsClosed.set_union(lhsReady);

    rhsOpen.set_subtract(rhsReady);
    rhsClosed.set_union(rhsReady);

    for (Operation* lhsOp : lhsReady) {
      Operation* rhsOp = m.lookup(lhsOp);
      for (auto [lhsRegion, rhsRegion] :
           llvm::zip_equal(lhsOp->getRegions(), rhsOp->getRegions())) {
        if (!compareRegions(lhsRegion, rhsRegion, lhsClosed, rhsClosed, m,
                            tm)) {
          return false;
        }
      }
    }
  }

  return lhsOpen.empty() && rhsOpen.empty();
}

/// Compare two regions for structural equivalence.
static bool compareRegions(Region& lhs, Region& rhs,
                           SetVector<Operation*>& lhsClosed,
                           SetVector<Operation*>& rhsClosed, IRMapping& m,
                           TensorMapping& tm) {
  if (lhs.getBlocks().size() != rhs.getBlocks().size()) {
    return false;
  }

  // Map CFG destinations and block arguments before comparing operations.
  for (auto [lhsBlock, rhsBlock] : llvm::zip_equal(lhs, rhs)) {
    if (lhsBlock.getArgumentTypes() != rhsBlock.getArgumentTypes()) {
      return false;
    }
    m.map(&lhsBlock, &rhsBlock);
    // matchWires already aligned the arguments of permutable regions.
    for (auto [a, b] :
         llvm::zip_equal(lhsBlock.getArguments(), rhsBlock.getArguments())) {
      if (!m.contains(a)) {
        m.map(a, b);
      }
    }
  }
  for (auto [lhsBlock, rhsBlock] : llvm::zip_equal(lhs, rhs)) {
    if (!compareBlocks(lhsBlock, rhsBlock, lhsClosed, rhsClosed, m, tm)) {
      return false;
    }
  }

  return true;
}

bool areModulesEquivalentWithPermutations(ModuleOp lhs, ModuleOp rhs) {
  if (areModulesStructurallyEquivalent(lhs, rhs)) {
    return true;
  }
  IRMapping m;
  SetVector<Operation*> lhsClosed;
  SetVector<Operation*> rhsClosed;
  TensorMapping tm{
      .lhsEquivGroups = getEquivGroup(lhs),
      .rhsEquivGroups = getEquivGroup(rhs),
      .equivGroupMapping = DenseMap<size_t, size_t>{},
  };

  return matchOperations(lhs, rhs, m, tm) &&
         compareRegions(lhs.getBodyRegion(), rhs.getBodyRegion(), lhsClosed,
                        rhsClosed, m, tm);
}
