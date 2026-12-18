/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "mqt/Dialect/MQT/IR/MQTDialect.h"
#include "mqt/Dialect/QCO/IR/QCODialect.h"
#include "mqt/Dialect/QCO/IR/QCOInterfaces.h"
#include "mqt/Dialect/QCO/IR/QCOOps.h"
#include "mqt/Dialect/QCO/QCOUtils.h"
#include "mqt/Dialect/QCO/Transforms/Passes.h"
#include "mqt/Dialect/QCO/Utils/LinearityUtils.h"

#include "mlir/IR/Block.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/IR/RegionKindInterface.h"
#include "mlir/IR/Threading.h"
#include "mlir/IR/Value.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <utility>

namespace mlir::qco {

#define GEN_PASS_DEF_RESYNTHESIZECNOTPHASE
#include "mqt/Dialect/QCO/Transforms/Passes.h.inc"

using Parity = uint64_t;

static Parity parityBit(unsigned index) { return Parity{1} << index; }

namespace {

/// A phase on a wire, or a CNOT from the indexed control to the wire.
struct ParityStep {
  unsigned target;
  unsigned index;
  bool phase = false;
};

/// GraySynth (Algorithm 1 of arXiv:1712.01859) followed by elimination.
struct ParityPlan {
  SmallVector<ParityStep> steps;
  SmallVector<Parity> masks;
  size_t budget;

  explicit ParityPlan(size_t cnots) : budget(cnots) {}

  bool partition(MutableArrayRef<unsigned> terms,
                 std::optional<unsigned> target = {}) {
    Parity columns = 0;
    Parity common = ~Parity{0};
    for (auto i : terms) {
      columns |= masks[i];
      common &= masks[i];
    }
    if (columns == 0) {
      return terms.empty();
    }
    if (target) {
      // Common controls commute. Update the coordinates of the pending
      // phases and the output map once for the whole run.
      columns &= ~common;
      common &= ~parityBit(*target);
      for (auto bits = common; bits != 0; bits &= bits - 1) {
        if (--budget == 0) {
          return false;
        }
        steps.push_back(
            {*target, static_cast<unsigned>(std::countr_zero(bits))});
      }
      if (common != 0) {
        for (auto& mask : masks) {
          if ((mask & parityBit(*target)) != 0) {
            mask ^= common;
          }
        }
      }
      if (columns == 0) {
        for (auto i : terms) {
          steps.push_back({*target, i, true});
        }
        return true;
      }
    }
    // Choose the most unbalanced split, visiting the zero branch first.
    unsigned split = 0;
    size_t best = terms.size();
    for (auto bits = columns; bits != 0 && best != 0; bits &= bits - 1) {
      const auto bit = static_cast<unsigned>(std::countr_zero(bits));
      const auto ones = static_cast<size_t>(llvm::count_if(
          terms, [&](auto i) { return (masks[i] & parityBit(bit)) != 0; }));
      if (const auto score = std::min(ones, terms.size() - ones);
          score < best) {
        split = bit;
        best = score;
      }
    }
    auto ones = std::ranges::stable_partition(
        terms, [&](auto i) { return (masks[i] & parityBit(split)) == 0; });
    return partition(terms.drop_back(ones.size()), target) &&
           partition(terms.take_back(ones.size()), target.value_or(split));
  }

  bool synthesize(ArrayRef<Parity> phases, ArrayRef<Parity> desired) {
    masks.assign(phases);
    masks.append(desired.begin(), desired.end());
    SmallVector<unsigned> terms;
    for (unsigned i = 0; i < phases.size(); ++i) {
      if (std::has_single_bit(phases[i])) {
        steps.push_back(
            {static_cast<unsigned>(std::countr_zero(phases[i])), i, true});
      } else {
        terms.push_back(i);
      }
    }
    if (!partition(terms)) {
      return false;
    }
    // Reduce A B^-1 to the identity. Reversing the row operations restores A.
    auto rows = MutableArrayRef(masks).take_back(desired.size());
    const auto start = steps.size();
    const auto add = [&](unsigned control, unsigned target) {
      rows[target] ^= rows[control];
      steps.push_back({target, control});
      return --budget != 0;
    };
    for (unsigned i = 0; i < rows.size(); ++i) {
      const auto bit = parityBit(i);
      if ((rows[i] & bit) == 0) {
        auto pivot = i + 1;
        while (pivot < rows.size() && (rows[pivot] & bit) == 0) {
          ++pivot;
        }
        if (pivot == rows.size() || !add(pivot, i)) {
          return false;
        }
      }
      for (unsigned j = 0; j < rows.size(); ++j) {
        if (i != j && (rows[j] & bit) != 0 && !add(i, j)) {
          return false;
        }
      }
    }
    std::reverse(steps.begin() + start, steps.end());
    // Replay independently. Every nonzero phase parity must be consumed once.
    SmallVector<Parity> pending(phases);
    for (auto [target, index, phase] : steps) {
      if (phase) {
        if (std::exchange(pending[index], 0) != rows[target]) {
          return false;
        }
      } else {
        rows[target] ^= rows[index];
      }
    }
    return llvm::equal(rows, desired) &&
           llvm::all_of(pending, [](Parity p) { return p == 0; });
  }
};

struct ParityNetwork {
  SmallVector<Value> inputs, outputs;
  SmallVector<Parity> rows, parities;
  SmallVector<UnitaryOpInterface> cnots, phases;

  [[nodiscard]] bool touches(Operation* op) const {
    return llvm::any_of(op->getOperands(), [&](Value v) {
      return llvm::is_contained(outputs, v);
    });
  }

  bool append(UnitaryOpInterface op, unsigned width, unsigned limit) {
    const auto newWire = [&](Value v) {
      return !llvm::is_contained(outputs, v);
    };
    if (cnots.size() + phases.size() == limit ||
        (outputs.size() + op.getNumQubits() > width &&
         llvm::count_if(op.getInputQubits(), newWire) >
             width - outputs.size())) {
      return false;
    }
    const auto wire = [&](unsigned i) {
      auto input = op.getInputQubit(i);
      const auto index =
          static_cast<unsigned>(llvm::find(outputs, input) - outputs.begin());
      if (index == outputs.size()) {
        inputs.push_back(input);
        outputs.push_back(input);
        rows.push_back(parityBit(index));
      }
      outputs[index] = op.getOutputQubit(i);
      return index;
    };
    const auto first = wire(0);
    if (op.isTwoQubit()) {
      const auto second = wire(1);
      rows[second] ^= rows[first];
      cnots.push_back(op);
    } else {
      phases.push_back(op);
      parities.push_back(rows[first]);
    }
    return true;
  }

  bool optimize(Operation* boundary) {
    ParityPlan plan(cnots.size());
    if (cnots.size() < 2 || !plan.synthesize(parities, rows)) {
      return false;
    }
    if (boundary == nullptr) {
      return true;
    }
    // Linearity gives exactly one external use per output. Save those
    // operands before moving gates so internal uses are never redirected.
    auto users =
        llvm::map_to_vector(outputs, [](Value v) { return &*v.use_begin(); });
    size_t next = 0;
    for (auto [target, index, phase] : plan.steps) {
      auto gate = phase ? phases[index] : cnots[next++];
      gate->moveBefore(boundary);
      const auto offset = gate.getInputQubits().getBeginOperandIndex();
      if (!phase) {
        gate->setOperand(offset, inputs[index]);
        inputs[index] = gate.getOutputQubit(0);
      }
      gate->setOperand(offset + (phase ? 0 : 1), inputs[target]);
      inputs[target] = gate.getOutputQubit(phase ? 0 : 1);
    }
    for (auto [use, value] : llvm::zip_equal(users, inputs)) {
      use->set(value);
    }
    for (auto gate : llvm::reverse(ArrayRef(cnots).drop_front(next))) {
      gate->erase();
    }
    return true;
  }
};

} // namespace

static bool optimizeBlock(Block& block, unsigned maxQubits, unsigned maxGates,
                          bool probe = false) {
  // Graph regions may use a wire before its definition. This scan requires
  // every boundary input to precede its consumers.
  if (maxQubits < 2 || mayBeGraphRegion(*block.getParent())) {
    return false;
  }
  bool changed = false;
  ParityNetwork region;
  for (auto& operation : llvm::make_early_inc_range(block)) {
    auto* op = &operation;
    if (probe) {
      // Check eligibility even after finding a shorter network.
      if (isa<StaticOp>(op) ||
          (op->getNumRegions() != 0 && !isa<UnitaryOpInterface>(op))) {
        return false;
      }
      if (changed) {
        continue;
      }
    }
    const bool cnot = isCX(dyn_cast<CtrlOp>(op));
    if (!cnot && region.cnots.empty()) {
      continue;
    }
    if (op->getNumRegions() == 0 && !op->hasTrait<OpTrait::IsTerminator>() &&
        !region.touches(op) && isMemoryEffectFree(op)) {
      continue;
    }
    if ((cnot || isa<RZOp, POp, ZOp, SOp, SdgOp, TOp, TdgOp>(op)) &&
        region.append(cast<UnitaryOpInterface>(op), maxQubits, maxGates)) {
      continue;
    }
    changed |= region.optimize(probe ? nullptr : op);
    region = ParityNetwork{};
    // Only a CNOT can start a new block at a size limit.
    if (cnot) {
      region.append(cast<UnitaryOpInterface>(op), maxQubits, maxGates);
    }
  }
  return changed;
}

static SmallVector<OwningOpRef<ModuleOp>>
createCandidates(ModuleOp moduleOp, unsigned maxQubits, unsigned maxGates,
                 bool earlyCancellation) {
  auto entry = mqt::getEntryPoint(moduleOp);
  if (!entry || !entry.getBody().hasOneBlock() ||
      !optimizeBlock(entry.front(), maxQubits, maxGates, /*probe=*/true) ||
      failed(verifyLinearity(moduleOp))) {
    return {};
  }
  // Keep the phase candidate first to preserve the order of tied results.
  SmallVector<OwningOpRef<ModuleOp>> candidates(earlyCancellation ? 2 : 1);
  parallelFor(moduleOp.getContext(), 0, candidates.size(), [&](size_t i) {
    auto& candidate = candidates[i];
    candidate = moduleOp.clone();
    if (i == 0) {
      optimizeBlock(mqt::getEntryPoint(*candidate).front(), maxQubits,
                    maxGates);
    } else if (!cancelCommutingPairs(*candidate)) {
      candidate = {};
    }
  });
  if (!candidates.back()) {
    candidates.pop_back();
  }
  return candidates;
}

namespace {

struct ResynthesizeCNOTPhasePass final
    : impl::ResynthesizeCNOTPhaseBase<ResynthesizeCNOTPhasePass> {
  using ResynthesizeCNOTPhaseBase::ResynthesizeCNOTPhaseBase;

protected:
  void runOnOperation() override {
    auto moduleOp = getOperation();
    if (maxQubits < 1 || maxQubits > 64 || maxGates < 1) {
      moduleOp.emitError("resynthesize-cnot-phase requires max-qubits in [1, "
                         "64] and positive max-gates");
      return signalPassFailure();
    }
    if (preserveDepth) {
      auto candidates = createCandidates(moduleOp, maxQubits, maxGates,
                                         /*earlyCancellation=*/false);
      if (failed(verifyLinearity(candidates.empty() ? moduleOp
                                                    : *candidates.front()))) {
        return signalPassFailure();
      }
      if (!selectCircuit(moduleOp, candidates, /*preserveDepth=*/true)) {
        markAllAnalysesPreserved();
      }
      return;
    }
    if (failed(verifyLinearity(moduleOp))) {
      return signalPassFailure();
    }
    bool changed = false;
    moduleOp.walk([&](Block* block) {
      changed |= optimizeBlock(*block, maxQubits, maxGates);
    });
    if (!changed) {
      markAllAnalysesPreserved();
    } else if (failed(verifyLinearity(moduleOp))) {
      signalPassFailure();
    }
  }
};

} // namespace

SmallVector<OwningOpRef<ModuleOp>>
createCNOTPhaseCandidates(ModuleOp moduleOp, bool earlyCancellation) {
  const ResynthesizeCNOTPhaseOptions limits;
  return createCandidates(moduleOp, limits.maxQubits, limits.maxGates,
                          earlyCancellation);
}

} // namespace mlir::qco
