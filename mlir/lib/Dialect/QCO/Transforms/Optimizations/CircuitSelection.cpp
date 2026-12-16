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
#include "mqt/Dialect/QTensor/IR/QTensorOps.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Block.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/IR/Region.h"
#include "mlir/IR/Threading.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/Support/LLVM.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"

#include <algorithm>
#include <compare>
#include <cstddef>
#include <numeric>
#include <optional>

namespace mlir::qco {
namespace {

// Member order defines the preference between native circuits.
struct CircuitCost {
  size_t twoQubitGates = 0;
  size_t twoQubitDepth = 0;
  size_t depth = 0;
  size_t gates = 0;

  auto operator<=>(const CircuitCost&) const = default;
};

struct Level {
  size_t all = 0;
  size_t twoQubit = 0;
};

// Region arguments and results continue their inputs positionally. Count
// each arm once, like the static gate count, without guessing frequencies.
struct Dependencies {
  DenseMap<Value, Level> levels;
  CircuitCost cost;

  bool transfer(ValueRange from, ValueRange to) {
    return llvm::all_of(
        llvm::zip_equal(getQubitValues(from), getQubitValues(to)),
        [&](auto pair) {
          auto [input, output] = pair;
          const auto it = levels.find(input);
          if (it == levels.end()) {
            return false;
          }
          const auto level = it->second;
          levels.erase(it);
          levels[output] = level;
          return true;
        });
  }

  bool scan(Block& block) {
    for (auto& op : block) {
      if (isa<AllocOp, StaticOp, qtensor::AllocOp, qtensor::ExtractOp>(op)) {
        // Only fresh registers and the remainder of an extraction start
        // at depth zero. A reinserted qubit can carry an earlier path.
        if (auto extract = dyn_cast<qtensor::ExtractOp>(op);
            extract && !levels.erase(extract.getTensor())) {
          return false;
        }
        for (auto result : op.getResults()) {
          levels.try_emplace(result);
        }
        continue;
      }
      if (isa<IfOp, IndexSwitchOp, scf::ForOp, scf::WhileOp>(op)) {
        ValueRange inputs = op.getOperands();
        for (auto& region : op.getRegions()) {
          if (region.empty()) {
            continue;
          }
          auto& body = region.front();
          if (!transfer(inputs, body.getArguments()) || !scan(body)) {
            return false;
          }
          inputs = body.getTerminator()->getOperands();
        }
        if (!transfer(inputs, op.getResults())) {
          return false;
        }
        continue;
      }
      auto wire = dyn_cast<WireOpInterface>(op);
      if (!wire) {
        continue;
      }
      auto inputs = wire.getInputQubits();
      Level level;
      for (auto input : inputs) {
        const auto it = levels.find(input);
        if (it == levels.end() || !isa<QubitType>(input.getType())) {
          return false;
        }
        level.all = std::max(level.all, it->second.all);
        level.twoQubit = std::max(level.twoQubit, it->second.twoQubit);
        levels.erase(it);
      }
      if (!inputs.empty() && !isa<BarrierOp>(op)) {
        if (inputs.size() > 2) {
          return false;
        }
        if (inputs.size() == 2) {
          ++cost.twoQubitGates;
          ++level.twoQubit;
          cost.twoQubitDepth = std::max(cost.twoQubitDepth, level.twoQubit);
        }
        ++cost.gates;
        ++level.all;
        cost.depth = std::max(cost.depth, level.all);
      }
      for (auto output : wire.getOutputQubits()) {
        levels[output] = level;
      }
    }
    return true;
  }
};

} // namespace

static std::optional<CircuitCost> circuitCost(ModuleOp moduleOp) {
  auto entry = mqt::getEntryPoint(moduleOp);
  Dependencies dependencies;
  if (!entry || !entry.getBody().hasOneBlock() ||
      !dependencies.scan(entry.front())) {
    return std::nullopt;
  }
  return dependencies.cost;
}

bool preferCliffordRewrite(ModuleOp original, ModuleOp rewritten,
                           ArrayRef<OwningOpRef<ModuleOp>> variants,
                           size_t width) {
  SmallVector<std::optional<CircuitCost>, 4> costs(variants.size() + 2);
  parallelFor(original.getContext(), 0, costs.size(), [&](size_t i) {
    if (i < 2) {
      costs[i] = circuitCost(i == 0 ? rewritten : original);
    } else if (variants[i - 2]) {
      costs[i] = circuitCost(*variants[i - 2]);
    }
  });
  const auto& candidate = costs.front();
  const size_t window = ResynthesizeCNOTPhaseOptions{}.maxGates;
  // Reserve the shorter search for long networks. If a phase or
  // cancellation rewrite closes half the gap, the device can easily
  // change the ranking. Keep those alternatives in the full search.
  const auto& input = costs[1];
  if (!candidate || !input || width == 0 ||
      candidate->twoQubitGates / width < window) {
    return false;
  }
  const auto ahead = [window](size_t best, size_t baseline, size_t other) {
    return other >= best + window && other > std::midpoint(best, baseline);
  };
  return llvm::all_of(llvm::drop_begin(costs), [&](const auto& cost) {
    return cost && cost->depth > candidate->depth &&
           ahead(candidate->twoQubitGates, input->twoQubitGates,
                 cost->twoQubitGates) &&
           ahead(candidate->twoQubitDepth, input->twoQubitDepth,
                 cost->twoQubitDepth);
  });
}

void exchangeCircuits(ModuleOp first, ModuleOp second) {
  Region prior;
  prior.takeBody(first.getBodyRegion());
  auto attributes = first->getAttrDictionary();
  first->setAttrs(second->getAttrDictionary());
  first.getBodyRegion().takeBody(second.getBodyRegion());
  second->setAttrs(attributes);
  second.getBodyRegion().takeBody(prior);
}

bool selectCircuit(ModuleOp moduleOp,
                   ArrayRef<OwningOpRef<ModuleOp>> candidates,
                   bool preserveDepth) {
  if (candidates.empty()) {
    return false;
  }
  // Score in parallel and break ties in input order.
  SmallVector<std::optional<CircuitCost>, 4> costs(1 + candidates.size());
  parallelFor(moduleOp.getContext(), 0, costs.size(), [&](size_t i) {
    if (i == 0) {
      costs[i] = circuitCost(moduleOp);
    } else if (const auto& candidate = candidates[i - 1]) {
      costs[i] = circuitCost(*candidate);
    }
  });
  if (!costs.front()) {
    return false;
  }
  size_t best = 0;
  for (size_t i = 1; i < costs.size(); ++i) {
    if (costs[i] && *costs[i] < *costs[best] &&
        (!preserveDepth || costs[i]->depth <= costs.front()->depth)) {
      best = i;
    }
  }
  if (best == 0) {
    return false;
  }
  // Retire the former body with the other discarded circuits.
  exchangeCircuits(moduleOp, *candidates[best - 1]);
  return true;
}

} // namespace mlir::qco
