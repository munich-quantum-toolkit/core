/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "mqt/Compiler/TargetEnvironment.h"
#include "mqt/Dialect/CBit/IR/CBitOps.h"
#include "mqt/Dialect/MQT/IR/MQTDialect.h"
#include "mqt/Dialect/MQT/IR/QubitLayout.h"
#include "mqt/Dialect/QC/IR/QCDialect.h"
#include "mqt/Dialect/QC/IR/QCOps.h"
#include "mqt/Dialect/QCO/IR/QCODialect.h"
#include "mqt/Dialect/QCO/IR/QCOOps.h"
#include "mqt/Dialect/QCO/Utils/Layout.h"
#include "mqt/Dialect/QTensor/IR/QTensorOps.h"

#include "ResonatorPlacement.h"
#include "ResonatorRouting.h"
#include "ResonatorScheduler.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/TypeUtilities.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallBitVector.h"
#include "llvm/ADT/SmallVector.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

namespace mlir {

static bool isQubitStorage(Type type) {
  if (auto memref = dyn_cast<MemRefType>(type)) {
    return isa<qc::QubitType>(memref.getElementType());
  }
  return isa<qc::QubitType>(type);
}

static bool isQubitAllocation(Operation& op) {
  return isa<qc::AllocOp>(op) || (isa<memref::AllocOp>(op) &&
                                  isQubitStorage(op.getResult(0).getType()));
}

namespace {
using HomeId = CompilerTarget::SiteId;

// SSA values identify scalar wires and constant-index loads of the same
// register slot. Validate the entire stream before changing any operands.
struct LogicalCircuit {
  size_t width = 0;
  SmallVector<resonator::Gate> gates;
  SmallVector<Operation*> ops;
  SmallVector<std::pair<qc::MeasureOp, size_t>> readout;
  SmallVector<Operation*> storage;

  LogicalResult collect(Block& block, size_t capacity) {
    DenseMap<Value, size_t> wires;
    llvm::SmallBitVector released(capacity);
    const auto wire = [&](Value qubit) -> std::optional<size_t> {
      auto it = wires.find(qubit);
      if (it == wires.end() || released[it->second]) {
        return std::nullopt;
      }
      return it->second;
    };
    for (auto& op : block) {
      if (isQubitAllocation(op)) {
        auto alloc = op.getResult(0);
        size_t count = 1;
        if (auto type = dyn_cast<MemRefType>(alloc.getType())) {
          if (type.getRank() != 1 || !type.hasStaticShape() ||
              !type.getLayout().isIdentity()) {
            return op.emitError(
                "expected a fixed one-dimensional qubit register");
          }
          count = static_cast<size_t>(type.getDimSize(0));
        }
        if (count > capacity - width) {
          return op.emitError("more program qubits than calibrated homes");
        }
        wires.try_emplace(alloc, width);
        width += count;
      } else if (auto load = dyn_cast<memref::LoadOp>(op);
                 load && isa<qc::QubitType>(load.getType())) {
        const auto reg = wires.find(load.getMemRef());
        auto indices = load.getIndices();
        const auto index = indices.size() == 1 ? getConstantIntValue(indices[0])
                                               : std::nullopt;
        if (reg == wires.end() || !index || *index < 0 ||
            *index >= load.getMemRefType().getDimSize(0)) {
          return op.emitError(
              "expected a constant slot of a local qubit register");
        }
        wires.try_emplace(load, reg->second + static_cast<size_t>(*index));
      } else if (auto dealloc = dyn_cast<memref::DeallocOp>(op);
                 dealloc && isQubitStorage(dealloc.getMemref().getType())) {
        auto reg = wires.find(dealloc.getMemref());
        if (reg == wires.end()) {
          return op.emitError("expected a local qubit register");
        }
        const auto size =
            cast<MemRefType>(dealloc.getMemref().getType()).getDimSize(0);
        released.set(reg->second, reg->second + size);
      } else if (isa<qc::DeallocOp, qc::MeasureOp>(op)) {
        auto measurement = dyn_cast<qc::MeasureOp>(op);
        const auto q = wire(measurement ? measurement.getQubit()
                                        : cast<qc::DeallocOp>(op).getQubit());
        if (!q) {
          return op.emitError("expected a live allocated wire");
        }
        if (measurement) {
          readout.emplace_back(measurement, *q);
          continue;
        }
        released.set(*q);
      } else {
        std::optional<size_t> a, b;
        if (auto r = dyn_cast<qc::ROp>(op)) {
          a = wire(r.getQubitIn());
        } else if (auto cz = dyn_cast<qc::CtrlOp>(op)) {
          if (!isResonatorCZ(cz)) {
            return op.emitError(
                "resonator mapping requires a single controlled Z");
          }
          a = wire(cz.getControl(0));
          b = wire(cz.getTarget(0));
          if (!b || a == b) {
            return op.emitError("expected two distinct live allocated wires");
          }
        } else if (llvm::none_of(op.getOperandTypes(), isQubitStorage) &&
                   llvm::none_of(op.getResultTypes(), isQubitStorage) &&
                   op.getNumRegions() == 0 &&
                   (isa<func::ReturnOp, cbit::AllocOp, cbit::LoadOp,
                        cbit::StoreOp>(op) ||
                    isMemoryEffectFree(&op))) {
          continue;
        } else {
          return op.emitError(
              "expected allocated QC wires, R, CZ and terminal readout");
        }
        if (!a || !readout.empty()) {
          return op.emitError("expected a gate on live allocated wires before "
                              "terminal readout");
        }
        gates.push_back({*a, b});
        ops.push_back(&op);
        continue;
      }
      storage.push_back(&op);
    }
    return success();
  }
};

} // namespace

static void applyResonatorPlacement(ModuleOp moduleOp, Block& block,
                                    const LogicalCircuit& circuit,
                                    ArrayRef<HomeId> homes,
                                    const resonator::Placement& plan,
                                    const mqt::QubitLayout& input) {
  auto initial = plan.sitePermutation(homes.size());
  auto layout = qco::Layout<size_t>::fromMapping(initial);
  IRRewriter rewriter(moduleOp.getContext());
  SmallVector<Value> handles(homes.size());
  const auto handle = [&](size_t home) -> Value {
    if (!handles[home]) {
      OpBuilder::InsertionGuard guard(rewriter);
      rewriter.setInsertionPointToStart(&block);
      handles[home] =
          qc::StaticOp::create(rewriter, block.getParentOp()->getLoc(),
                               static_cast<uint64_t>(homes[home]));
    }
    return handles[home];
  };
  auto swaps = ArrayRef(plan.swaps);
  // Materialize the chosen visit order in QC itself. All parameter values
  // dominate the end of the gate stream. Readout stays after the last gate.
  auto* boundary =
      plan.order.empty() ? nullptr : circuit.ops.back()->getNextNode();
  for (size_t i = 0; i < circuit.ops.size(); ++i) {
    const auto index = plan.gateIndex(i);
    auto* op = circuit.ops[index];
    if (boundary != nullptr) {
      rewriter.moveOpBefore(op, boundary);
    }
    rewriter.setInsertionPoint(op);
    while (!swaps.empty() && swaps.front().gate == i) {
      const auto [gate, a, b] = swaps.front();
      auto loc = op->getLoc();
      resonator::forEachSwapGate(
          a, b,
          [&](size_t q, double angle, double phase) {
            qc::ROp::create(rewriter, loc, handle(q), angle, phase);
          },
          [&](size_t control, size_t target) {
            qc::CtrlOp::create(
                rewriter, loc, handle(control), handle(target),
                [&](Value t) { qc::ZOp::create(rewriter, loc, t); });
          });
      layout.swap(a, b);
      swaps = swaps.drop_front();
    }
    const auto [a, b] = circuit.gates[index];
    auto left = handle(layout.getHardwareIndex(a));
    if (b) {
      auto cz = cast<qc::CtrlOp>(op);
      auto right = handle(layout.getHardwareIndex(*b));
      setCZOperands(rewriter, cz, left, right);
    } else {
      auto r = cast<qc::ROp>(op);
      rewriter.modifyOpInPlace(r, [&] { r.getQubitInMutable().set(left); });
    }
  }
  for (auto [measurement, wire] : circuit.readout) {
    auto q = handle(layout.getHardwareIndex(wire));
    rewriter.modifyOpInPlace(measurement,
                             [&] { measurement.getQubitMutable().set(q); });
  }
  for (auto* op : llvm::reverse(circuit.storage)) {
    rewriter.eraseOp(op);
  }

  mqt::QubitLayout output{
      .initial = {initial.begin(), initial.end()},
      .inputCount = input.inputCount,
      .sites = std::vector<int64_t>(homes.begin(), homes.end()),
  };
  for (const auto [i, wire] : llvm::enumerate(input.initial)) {
    output.initial[i] = static_cast<int64_t>(initial[wire]);
  }
  if (input.routing || !plan.swaps.empty()) {
    auto& routing = output.routing.emplace(homes.size());
    for (const auto [wire, site] : llvm::enumerate(initial)) {
      const auto dest = input.routing && wire < input.routing->size()
                            ? static_cast<size_t>((*input.routing)[wire])
                            : wire;
      routing[site] = static_cast<int64_t>(layout.getHardwareIndex(dest));
    }
  }
  rewriter.modifyOpInPlace(moduleOp, [&] {
    moduleOp->setAttr(mqt::kLayoutAttr, output.toAttr(moduleOp.getContext()));
  });
}

namespace {
class MapResonatorQubitsPass final
    : public PassWrapper<MapResonatorQubitsPass, OperationPass<ModuleOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(MapResonatorQubitsPass)
  [[nodiscard]] StringRef getArgument() const override {
    return "mqt-map-resonator-qubits";
  }
  [[nodiscard]] StringRef getDescription() const override {
    return "Place program qubits using direct and resonator-mediated CZs";
  }
  void getDependentDialects(DialectRegistry& registry) const override {
    registry.insert<arith::ArithDialect, qc::QCDialect, mqt::MQTDialect>();
  }

protected:
  void runOnOperation() override {
    auto moduleOp = getOperation();
    auto entry = mqt::getEntryPoint(moduleOp);
    if (!entry) {
      moduleOp.emitError("resonator mapping requires a program entry point");
      return signalPassFailure();
    }
    if (failed(mqt::verifyEntryBlockQuantumAllocations(moduleOp))) {
      return signalPassFailure();
    }
    if (llvm::any_of(entry.getArgumentTypes(), [](Type type) {
          return isa<qc::QubitType, qco::QubitType>(getElementTypeOrSelf(type));
        })) {
      entry.emitError(
          "resonator mapping requires locally allocated program qubits");
      return signalPassFailure();
    }
    auto& block = entry.getBody().front();
    bool allocated = false;
    for (auto& op : block) {
      if (isa<qco::AllocOp, qtensor::AllocOp>(op)) {
        op.emitError("convert to QC before resonator mapping");
        return signalPassFailure();
      }
      allocated |= isQubitAllocation(op);
    }
    if (!allocated) {
      markAllAnalysesPreserved();
      return;
    }
    if (!entry.getBody().hasOneBlock() ||
        moduleOp->hasAttr(mqt::kSourceQubitCountAttr)) {
      moduleOp.emitError("resonator mapping requires a single-block QC "
                         "program before target placement");
      return signalPassFailure();
    }
    const auto& env = getAnalysis<TargetEnvironmentAnalysis>();
    if (!env) {
      moduleOp.emitError(env.error());
      return signalPassFailure();
    }
    const auto& target = env.environment().target();
    auto& routes = getAnalysis<ResonatorAnalysis>();
    if (routes.buses.empty()) {
      entry.emitError("resonator mapping requires a target with a virtual CZ");
      return signalPassFailure();
    }
    SmallVector<HomeId> homes;
    DenseMap<HomeId, size_t> indices;
    const bool readout = !block.getOps<qc::MeasureOp>().empty();
    for (const auto id : routes.computational) {
      if (target.supportsOperation("r", 1, 2, std::array{id}) &&
          (!readout ||
           target.supportsOperation("measure", 1, 0, std::array{id}))) {
        indices.try_emplace(id, homes.size());
        homes.push_back(id);
      }
    }
    LogicalCircuit circuit;
    if (failed(circuit.collect(block, homes.size()))) {
      return signalPassFailure();
    }
    auto input =
        mqt::getCircuitLayout(moduleOp, static_cast<int64_t>(circuit.width));
    if (failed(input)) {
      return signalPassFailure();
    }
    // Enumerate calibrated edges once, without probing every pair of homes.
    SmallVector<resonator::PlacementEdge> edges;
    edges.reserve(routes.pairs.size());
    for (const auto& route : routes.pairs) {
      const auto [x, y] = route.first;
      auto a = indices.find(x);
      auto b = indices.find(y);
      if (a == indices.end() || b == indices.end()) {
        continue;
      }
      if (auto buses = routes.commonBuses(target, x, y); !buses.empty()) {
        edges.push_back({a->second, b->second, buses});
      } else if (!reverseNativeCZ(target, x, y)) {
        // A one-way route still supports a closed MOVE/CZ/MOVE sequence.
        const auto [bus, moveLower] = route.second.closedRoute();
        edges.push_back({
            moveLower ? a->second : b->second,
            moveLower ? b->second : a->second,
            ArrayRef<size_t>(routes.busIndex.at(bus)),
            true,
        });
      }
    }
    for (const auto [a, x] : llvm::enumerate(homes)) {
      target.forEachNeighbour(*target.vertexForSite(x), [&](size_t vertex) {
        const auto y = target.siteForVertex(vertex);
        auto b = indices.find(y);
        if (b != indices.end() && a < b->second &&
            reverseNativeCZ(target, x, y).has_value()) {
          edges.push_back({a, b->second, {}});
        }
      });
    }
    const auto placed = resonator::placeGates(
        circuit.gates, circuit.width, homes.size(), routes.buses.size(), edges);
    if (!placed) {
      entry.emitError("no placement found on calibrated resonator stars");
      return signalPassFailure();
    }
    applyResonatorPlacement(moduleOp, block, circuit, homes, *placed, *input);
    markAnalysesPreserved<TargetEnvironmentAnalysis, ResonatorAnalysis>();
  }
};
} // namespace
std::unique_ptr<Pass> createMapResonatorQubitsPass() {
  return std::make_unique<MapResonatorQubitsPass>();
}
} // namespace mlir
