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
#include <optional>
#include <utility>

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
  auto entry = moduleOp ? mqt::getEntryPoint(moduleOp) : nullptr;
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
  const auto best = circuitCost(rewritten);
  const auto beats = [&](ModuleOp other) {
    const auto cost = circuitCost(other);
    return cost && cost->twoQubitGates > best->twoQubitGates + width &&
           cost->twoQubitDepth > best->twoQubitDepth;
  };
  return best && beats(original) &&
         llvm::all_of(variants, [&](const auto& variant) {
           return beats(variant.get());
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

static bool selectBest(ModuleOp moduleOp,
                       ArrayRef<OwningOpRef<ModuleOp>> candidates,
                       auto accept) {
  if (!moduleOp || candidates.empty()) {
    return false;
  }
  // Score independent modules concurrently. Reduce in input order so the
  // original circuit and earlier candidates retain precedence on ties.
  SmallVector<std::optional<CircuitCost>, 4> costs(candidates.size() + 1);
  parallelFor(moduleOp.getContext(), 0, costs.size(), [&](size_t i) {
    costs[i] = circuitCost(i == 0 ? moduleOp : candidates[i - 1].get());
  });
  auto best = costs.front();
  if (!best) {
    return false;
  }
  const auto original = *best;
  ModuleOp winner;
  for (const auto& [candidate, cost] :
       llvm::zip_equal(candidates, ArrayRef(costs).drop_front())) {
    if (cost && *cost < *best && accept(*cost, original)) {
      best = cost;
      winner = *candidate;
    }
  }
  if (!winner) {
    return false;
  }
  exchangeCircuits(moduleOp, winner);
  return true;
}

bool selectCircuit(ModuleOp moduleOp,
                   ArrayRef<OwningOpRef<ModuleOp>> candidates,
                   bool preserveDepth) {
  return selectBest(
      moduleOp, candidates,
      [preserveDepth](const CircuitCost& cost, const CircuitCost& input) {
        return !preserveDepth || cost.depth <= input.depth;
      });
}

void selectNativeImprovement(ModuleOp moduleOp,
                             ArrayRef<OwningOpRef<ModuleOp>> candidates) {
  selectBest(moduleOp, candidates,
             [](const CircuitCost& cost, const CircuitCost& input) {
               return cost.twoQubitDepth <= input.twoQubitDepth &&
                      cost.depth <= input.depth &&
                      cost.gates - cost.twoQubitGates <=
                          input.gates - input.twoQubitGates;
             });
}

} // namespace mlir::qco
