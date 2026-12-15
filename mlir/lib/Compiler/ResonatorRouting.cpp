/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "ResonatorRouting.h"

#include "mqt/Compiler/TargetEnvironment.h"
#include "mqt/Dialect/MQT/IR/MQTAttributes.h"
#include "mqt/Dialect/MQT/IR/MQTDialect.h"
#include "mqt/Dialect/MQT/Utils/Modifiers.h"
#include "mqt/Dialect/QC/IR/QCDialect.h"
#include "mqt/Dialect/QC/IR/QCInterfaces.h"
#include "mqt/Dialect/QC/IR/QCOps.h"

#include "ResonatorScheduler.h"
#include "TerminalReadout.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Block.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/IR/Value.h"
#include "mlir/Pass/AnalysisManager.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Support/LLVM.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <utility>

namespace mlir {

namespace {

using SiteId = CompilerTarget::SiteId;

} // namespace

std::optional<bool> reverseNativeCZ(const CompilerTarget& target, SiteId a,
                                    SiteId b) {
  if (target.supports(CompilerTarget::GateKind::CZ, std::array{a, b})) {
    return false;
  }
  if (target.supports(CompilerTarget::GateKind::CZ, std::array{b, a})) {
    return true;
  }
  return std::nullopt;
}

void forEachVirtualCZ(const CompilerTarget& target, ArrayRef<SiteId> sites,
                      function_ref<void(SiteId, SiteId, SiteId, bool)> visit) {
  const DenseSet<SiteId> placeable(sites.begin(), sites.end());
  DenseMap<SiteId, SmallVector<std::pair<SiteId, bool>>> neighbours;
  for (const auto& move : target.operations()) {
    if (move.canonicalName() != "move" ||
        move.arity() != CompilerTarget::OperationCapability::Arity::fixed(2) ||
        move.numParameters() != 0) {
      continue;
    }
    for (const auto& tuple : move.siteTuples()) {
      const auto a = tuple.sites()[0];
      const auto r = tuple.sites()[1];
      if (!placeable.contains(a) || placeable.contains(r)) {
        continue;
      }
      auto [it, inserted] = neighbours.try_emplace(r);
      if (inserted) {
        target.forEachNeighbour(*target.vertexForSite(r), [&](size_t vertex) {
          const auto b = target.siteForVertex(vertex);
          if (placeable.contains(b)) {
            if (auto reverse = reverseNativeCZ(target, b, r)) {
              it->second.emplace_back(b, *reverse);
            }
          }
        });
      }
      for (auto [b, reverse] : it->second) {
        if (a != b) {
          visit(a, b, r, reverse);
        }
      }
    }
  }
}

bool isResonatorCZ(qc::CtrlOp ctrl, bool allowSupport) {
  if (!ctrl || ctrl.getNumControls() != 1 || ctrl.getNumTargets() != 1) {
    return false;
  }
  auto& body = *ctrl.getBody();
  if (llvm::hasSingleElement(body.without_terminator())) {
    return isa<qc::ZOp>(body.front());
  }
  if (!allowSupport) {
    return false;
  }
  auto unitary = mqt::getSoleBodyUnitary<qc::UnitaryOpInterface>(body);
  return unitary && isa<qc::ZOp>(unitary.getOperation());
}

static std::optional<std::array<qc::StaticOp, 2>> staticCZ(qc::CtrlOp ctrl,
                                                           bool allowSupport) {
  if (!isResonatorCZ(ctrl, allowSupport)) {
    return std::nullopt;
  }
  auto control = ctrl.getControl(0).getDefiningOp<qc::StaticOp>();
  auto target = ctrl.getTarget(0).getDefiningOp<qc::StaticOp>();
  if (control && target) {
    return std::array{control, target};
  }
  return std::nullopt;
}

void setCZOperands(RewriterBase& rewriter, qc::CtrlOp ctrl, Value control,
                   Value target) {
  rewriter.modifyOpInPlace(ctrl, [&] {
    ctrl.getControlsMutable()[0].set(control);
    ctrl.getTargetsMutable()[0].set(target);
  });
}

ResonatorAnalysis::ResonatorAnalysis(Operation*, AnalysisManager& analyses) {
  const auto& target =
      analyses.getAnalysis<TargetEnvironmentAnalysis>().environment().target();
  computational = target.placeableSites();
  forEachVirtualCZ(target, computational,
                   [&](auto a, auto b, auto r, bool first) {
                     busIndex.try_emplace(r, 0);
                     auto& pair = pairs[std::minmax(a, b)];
                     (a < b ? pair.forward : pair.reverse).push_back(r);
                     busFirst.try_emplace({*target.vertexForSite(b), r}, first);
                   });
  for (auto id : target.siteIds()) {
    if (auto it = busIndex.find(id); it != busIndex.end()) {
      it->second = buses.size();
      buses.push_back(id);
    }
  }
}

// A standalone routing pass may use only a few of the calibrated pairs.
ArrayRef<size_t> ResonatorAnalysis::commonBuses(const CompilerTarget& target,
                                                SiteId a, SiteId b) {
  auto it = pairs.find(std::minmax(a, b));
  if (it == pairs.end()) {
    return {};
  }
  auto& pair = it->second;
  if (pair.eligible) {
    return *pair.eligible;
  }
  auto& common = pair.eligible.emplace();
  if (pair.reverse.empty() || pair.forward.empty() ||
      reverseNativeCZ(target, a, b).has_value()) {
    return {};
  }
  for (auto bus : pair.forward) {
    if (llvm::is_contained(pair.reverse, bus)) {
      common.push_back(busIndex.at(bus));
    }
  }
  llvm::sort(common);
  common.erase(llvm::unique(common), common.end());
  return common;
}

static void
schedulePlacedBlock(Block& block, const CompilerTarget& target,
                    ResonatorAnalysis& routes, IRRewriter& rewriter,
                    function_ref<void(Location, Value, Value)> emitMove,
                    function_ref<void(qc::CtrlOp)> lowerCZ) {
  SmallVector<resonator::PlacedGate> gates;
  SmallVector<Operation*> ops;
  SmallVector<Value> homes(target.numSites());
  SmallVector<Value> buses(routes.buses.size());
  size_t afterLastCZ = 0;
  for (auto& op : llvm::make_early_inc_range(block)) {
    if (isa<qc::StaticOp>(op) || op.hasTrait<OpTrait::ConstantLike>()) {
      continue;
    }
    if (auto rotation = dyn_cast<qc::ROp>(op)) {
      if (afterLastCZ == 0) {
        continue;
      }
      if (auto site = rotation.getQubitIn().getDefiningOp<qc::StaticOp>()) {
        const auto id = static_cast<SiteId>(site.getIndex());
        if (auto a = target.vertexForSite(id);
            a && !routes.busIndex.contains(id)) {
          // Keep rotations before this home's first CZ in place.
          if (!homes[*a]) {
            continue;
          }
          gates.push_back({*a, std::nullopt, {}});
          ops.push_back(&op);
          continue;
        }
      }
    }
    auto ctrl = dyn_cast<qc::CtrlOp>(op);
    if (auto sites = staticCZ(ctrl, /*allowSupport=*/false)) {
      auto [a, b] = *sites;
      const auto leftSite = static_cast<SiteId>(a.getIndex());
      const auto rightSite = static_cast<SiteId>(b.getIndex());
      auto eligible = routes.commonBuses(target, leftSite, rightSite);
      if (!eligible.empty() ||
          (!routes.busIndex.contains(leftSite) &&
           !routes.busIndex.contains(rightSite) &&
           reverseNativeCZ(target, leftSite, rightSite).has_value())) {
        const auto left = *target.vertexForSite(leftSite);
        const auto right = *target.vertexForSite(rightSite);
        homes[left] = a;
        homes[right] = b;
        gates.push_back({left, right, eligible});
        ops.push_back(&op);
        afterLastCZ = gates.size();
        continue;
      }
    }
    if (afterLastCZ != 0) {
      auto loc = ops.front()->getLoc();
      auto* boundary = &op;
      if (afterLastCZ < gates.size()) {
        // Restoring all residents here leaves the final rotations at home.
        boundary = ops[afterLastCZ];
        gates.truncate(afterLastCZ);
      }
      rewriter.setInsertionPoint(boundary);
      const auto busValue = [&](size_t r) -> Value {
        if (!buses[r]) {
          buses[r] = qc::StaticOp::create(
              rewriter, loc, static_cast<uint64_t>(routes.buses[r]));
        }
        return buses[r];
      };

      resonator::schedulePlacedGates(
          gates, homes.size(), routes.buses.size(),
          [&](size_t home, size_t r) {
            emitMove(loc, homes[home], busValue(r));
          },
          [&](size_t i, size_t home, size_t r) {
            auto cz = cast<qc::CtrlOp>(ops[i]);
            Value bus = busValue(r);
            Value peer = homes[home];
            const bool first = routes.busFirst.at({home, routes.buses[r]});
            setCZOperands(rewriter, cz, first ? bus : peer, first ? peer : bus);
            rewriter.moveOpBefore(cz, boundary);
          },
          [&](size_t i) {
            if (gates[i].b) {
              lowerCZ(cast<qc::CtrlOp>(ops[i]));
            }
            rewriter.moveOpBefore(ops[i], boundary);
          });
      std::ranges::fill(homes, Value{});
      gates.clear();
      ops.clear();
      afterLastCZ = 0;
    }
    if (ctrl) {
      lowerCZ(ctrl);
    }
  }
}

static void insertResonatorMoves(ModuleOp moduleOp,
                                 const CompilerTarget& target,
                                 ResonatorAnalysis& routes) {
  func::FuncOp move;
  IRRewriter rewriter(moduleOp.getContext());
  const auto emitMove = [&](Location loc, Value qubit, Value bus) {
    if (!move) {
      const Type qubitType = qc::QubitType::get(moduleOp.getContext());
      move = func::FuncOp::create(
          moduleOp.getLoc(), "move",
          rewriter.getFunctionType({qubitType, qubitType}, {}));
      move.setPrivate();
      move->setAttr(mqt::MQTDialect::SourceNameAttrHelper::getNameStr(),
                    rewriter.getStringAttr("move"));
      SymbolTable(moduleOp).insert(move);
    }
    func::CallOp::create(rewriter, loc, move, ValueRange{qubit, bus});
  };
  const auto lowerCZ = [&](qc::CtrlOp ctrl) {
    auto sites = staticCZ(ctrl, /*allowSupport=*/true);
    if (!sites) {
      return;
    }
    auto [a, b] = *sites;
    const auto left = static_cast<SiteId>(a.getIndex());
    const auto right = static_cast<SiteId>(b.getIndex());
    if (auto reverse = reverseNativeCZ(target, left, right)) {
      if (*reverse) {
        setCZOperands(rewriter, ctrl, b.getResult(), a.getResult());
      }
      return;
    }
    const auto it = routes.pairs.find(std::minmax(left, right));
    if (it == routes.pairs.end()) {
      return;
    }
    const auto [resonator, moveLower] = it->second.closedRoute();
    if (moveLower != (left < right)) {
      std::swap(a, b);
    }
    const bool first = routes.busFirst.at(
        {*target.vertexForSite(static_cast<SiteId>(b.getIndex())), resonator});
    rewriter.setInsertionPoint(ctrl);
    Value r = qc::StaticOp::create(rewriter, ctrl.getLoc(),
                                   static_cast<uint64_t>(resonator));
    emitMove(ctrl.getLoc(), a.getResult(), r);
    setCZOperands(rewriter, ctrl, first ? r : b.getResult(),
                  first ? b.getResult() : r);
    rewriter.setInsertionPointAfter(ctrl);
    emitMove(ctrl.getLoc(), a.getResult(), r);
  };
  moduleOp.walk([&](Block* block) {
    if (!routes.buses.empty() && isa<func::FuncOp>(block->getParentOp())) {
      schedulePlacedBlock(*block, target, routes, rewriter, emitMove, lowerCZ);
      return;
    }
    for (auto ctrl : llvm::make_early_inc_range(block->getOps<qc::CtrlOp>())) {
      lowerCZ(ctrl);
    }
  });
  if (!routes.pairs.empty()) {
    scheduleTerminalReadout(moduleOp);
  }
}

namespace {

class LowerResonatorCZPass final
    : public PassWrapper<LowerResonatorCZPass, OperationPass<ModuleOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(LowerResonatorCZPass)

  [[nodiscard]] StringRef getArgument() const override {
    return "mqt-lower-resonator-cz";
  }

  [[nodiscard]] StringRef getDescription() const override {
    return "Schedule native MOVEs and CZs for virtual QC CZ gates";
  }

  void getDependentDialects(DialectRegistry& registry) const override {
    registry.insert<func::FuncDialect, mqt::MQTDialect, qc::QCDialect>();
  }

protected:
  void runOnOperation() override {
    auto moduleOp = getOperation();
    if (!moduleOp->hasAttr(mqt::TargetEnvAttr::name)) {
      markAllAnalysesPreserved();
      return;
    }
    const auto& environment = getAnalysis<TargetEnvironmentAnalysis>();
    if (!environment) {
      moduleOp.emitError(environment.error());
      signalPassFailure();
      return;
    }
    const auto& target = environment.environment().target();
    if (llvm::none_of(target.operations(), [](const auto& operation) {
          return operation.canonicalName() == "move";
        })) {
      markAllAnalysesPreserved();
      return;
    }
    insertResonatorMoves(moduleOp, target, getAnalysis<ResonatorAnalysis>());
    markAnalysesPreserved<TargetEnvironmentAnalysis, ResonatorAnalysis>();
  }
};

} // namespace

std::unique_ptr<Pass> createLowerResonatorCZPass() {
  return std::make_unique<LowerResonatorCZPass>();
}

} // namespace mlir
