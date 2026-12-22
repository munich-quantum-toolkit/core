/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "mqt/Dialect/MQT/Transforms/UnrollModifiers.h"

#include "mqt/Dialect/MQT/Transforms/GlobalPhaseNormalization.h"
#include "mqt/Dialect/MQT/Transforms/Passes.h"
#include "mqt/Dialect/MQT/Utils/GatePowering.h"
#include "mqt/Dialect/MQT/Utils/Modifiers.h"
#include "mqt/Dialect/QC/IR/QCInterfaces.h"
#include "mqt/Dialect/QC/IR/QCOps.h"
#include "mqt/Dialect/QCO/IR/QCOInterfaces.h"
#include "mqt/Dialect/QCO/IR/QCOOps.h"

#include "mlir/Dialect/Func/Extensions/InlinerExtension.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/Transforms/InlinerInterfaceImpl.h"
#include "mlir/IR/Block.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "mlir/Transforms/Inliner.h"

#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/SmallVectorExtras.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/Debug.h"

#include <cstddef>
#include <type_traits>
#include <utility>

#define DEBUG_TYPE "unroll-modifiers"

namespace mlir::mqt {

#define GEN_PASS_DEF_UNROLLMODIFIERS
#include "mqt/Dialect/MQT/Transforms/Passes.h.inc"

/// Hoist eager classical computation from a verified modifier in source order.
template <typename UnitaryInterface>
static void hoistClassicalOps(Block& body, Operation* modifier,
                              RewriterBase& rewriter) {
  for (auto& op : llvm::make_early_inc_range(body.without_terminator())) {
    if (!isa<UnitaryInterface>(op)) {
      rewriter.moveOpBefore(&op, modifier);
    }
  }
}

/// Check whether the exponent of @p op is a compile-time known integer.
template <typename PowOp> static bool hasIntegerExponent(PowOp op) {
  const auto exponent = op.getExponentValue();
  return exponent && isIntegerExponent(*exponent);
}

//===----------------------------------------------------------------------===//
// QC
//===----------------------------------------------------------------------===//

/// Check that the unitary operations in @p body act on disjoint qubits.
static bool hasDisjointBodyQubits(Block& body) {
  DenseSet<Value> qubits;
  for (auto unitary : body.getOps<qc::UnitaryOpInterface>()) {
    for (auto qubit : unitary.getQubits()) {
      if (!qubits.insert(qubit).second) {
        return false;
      }
    }
  }
  return true;
}

/// Distribute a QC modifier over multiple body unitaries.
template <typename Op>
static LogicalResult unrollModifier(Op op, RewriterBase& rewriter) {
  Block& body = *op.getBody();
  auto gates = body.getOps<qc::UnitaryOpInterface>();
  if (!llvm::hasNItemsOrMore(gates, 2)) {
    return failure();
  }
  if constexpr (std::is_same_v<Op, qc::PowOp>) {
    if (!hasIntegerExponent(op) || !hasDisjointBodyQubits(body)) {
      return failure();
    }
  }
  hoistClassicalOps<qc::UnitaryOpInterface>(body, op, rewriter);

  rewriter.setInsertionPoint(op);
  const auto emit = [&](qc::UnitaryOpInterface gate) {
    const auto qubits = llvm::map_to_vector(gate.getQubits(), [&](Value q) {
      return getValueFromBlockArgument(q, op.getTargets());
    });
    const auto clone = [&](ValueRange args) {
      IRMapping mapping;
      mapping.map(gate.getQubits(), args);
      rewriter.clone(*gate.getOperation(), mapping);
    };
    if constexpr (std::is_same_v<Op, qc::CtrlOp>) {
      qc::CtrlOp::create(rewriter, op.getLoc(), op.getControls(), qubits,
                         clone);
    } else if constexpr (std::is_same_v<Op, qc::PowOp>) {
      qc::PowOp::create(rewriter, op.getLoc(), op.getExponent(), qubits, clone);
    } else {
      qc::InvOp::create(rewriter, op.getLoc(), qubits, clone);
    }
  };
  if constexpr (std::is_same_v<Op, qc::InvOp>) {
    llvm::for_each(llvm::reverse(gates), emit);
  } else {
    llvm::for_each(gates, emit);
  }
  rewriter.eraseOp(op);
  return success();
}

namespace {

struct UnrollControlForExport final : OpRewritePattern<qc::CtrlOp> {
  UnrollControlForExport(MLIRContext* context,
                         function_ref<bool(qc::CtrlOp)> keepControl)
      : OpRewritePattern(context), keepControl_(keepControl) {}

  LogicalResult matchAndRewrite(qc::CtrlOp op,
                                PatternRewriter& rewriter) const override {
    // Let MoveCtrlOutside lift the control first. Splitting it under a power
    // would leave several gates sharing the same control qubit.
    if (keepControl_(op) || op->getParentOfType<qc::PowOp>()) {
      return failure();
    }
    return unrollModifier(op, rewriter);
  }

private:
  function_ref<bool(qc::CtrlOp)> keepControl_;
};

} // namespace

LogicalResult
unrollModifiersForExport(ModuleOp moduleOp,
                         function_ref<bool(qc::CtrlOp)> keepControl) {
  RewritePatternSet patterns(moduleOp.getContext());
  qc::populateGateModifierFoldingPatterns(patterns);
  patterns.add<UnrollControlForExport>(patterns.getContext(), keepControl);
  patterns.add(+[](qc::InvOp op, PatternRewriter& rewriter) {
    return unrollModifier(op, rewriter);
  });
  patterns.add(+[](qc::PowOp op, PatternRewriter& rewriter) {
    return unrollModifier(op, rewriter);
  });

  // Each control moved outside a power can expose a new nested region on
  // the next iteration. Let the input nesting depth determine the number of
  // iterations, without canonicalizing unrelated arithmetic or control flow.
  auto config = localRewriteConfig();
  config.enableFolding(false).enableConstantCSE(false).setMaxIterations(
      GreedyRewriteConfig::kNoLimit);
  return applyPatternsGreedily(moduleOp, std::move(patterns), config);
}

//===----------------------------------------------------------------------===//
// QCO
//===----------------------------------------------------------------------===//

/// Clone @p unitary into the body of a new `qco` modifier, replacing its input
/// qubits with the block arguments @p args, and return its output qubits.
static SmallVector<Value> cloneIntoBody(qco::UnitaryOpInterface unitary,
                                        ValueRange args,
                                        RewriterBase& rewriter) {
  IRMapping mapping;
  mapping.map(unitary.getInputQubits(), args);
  auto clone = cast<qco::UnitaryOpInterface>(
      rewriter.clone(*unitary.getOperation(), mapping));
  return llvm::map_to_vector(clone.getOutputQubits(),
                             [](OpResult result) -> Value { return result; });
}

/// Check that the unitary operations in @p body act on disjoint wires.
static bool hasDisjointBodyWires(Block& body) {
  // In linear QCO, a unitary result used by another unitary reuses its wire.
  return llvm::all_of(
      body.getOps<qco::UnitaryOpInterface>(), [&](auto unitary) {
        return llvm::all_of(unitary.getInputQubits(), [&](Value qubit) {
          auto argument = dyn_cast<BlockArgument>(qubit);
          return argument && argument.getOwner() == &body;
        });
      });
}

/// Thread each gate's results through a composite control or disjoint power.
template <typename Op>
static LogicalResult unrollForward(Op op, RewriterBase& rewriter) {
  Block& body = *op.getBody();
  auto gates = body.getOps<qco::UnitaryOpInterface>();
  if (!llvm::hasNItemsOrMore(gates, 2)) {
    return failure();
  }
  if constexpr (std::is_same_v<Op, qco::PowOp>) {
    if (!hasIntegerExponent(op) || !hasDisjointBodyWires(body)) {
      return failure();
    }
  }
  hoistClassicalOps<qco::UnitaryOpInterface>(body, op, rewriter);

  IRMapping qubits;
  qubits.map(body.getArguments(), op.getInputTargets());
  SmallVector<Value> results(op.getInputControls());
  rewriter.setInsertionPoint(op);
  for (auto gate : gates) {
    const auto targets = llvm::map_to_vector(
        gate.getInputQubits(), [&](Value q) { return qubits.lookup(q); });
    const auto clone = [&](ValueRange args) {
      return cloneIntoBody(gate, args, rewriter);
    };
    if constexpr (std::is_same_v<Op, qco::CtrlOp>) {
      auto ctrl =
          qco::CtrlOp::create(rewriter, op.getLoc(), results, targets, clone);
      results.assign(ctrl.getControlsOut().begin(),
                     ctrl.getControlsOut().end());
      qubits.map(gate.getOutputQubits(), ctrl.getTargetsOut());
    } else {
      auto pow = qco::PowOp::create(rewriter, op.getLoc(), targets,
                                    op.getExponent(), clone);
      qubits.map(gate.getOutputQubits(), pow.getResults());
    }
  }
  for (auto yielded : body.getTerminator()->getOperands()) {
    results.push_back(qubits.lookup(yielded));
  }
  rewriter.replaceOp(op, results);
  return success();
}

LogicalResult unrollModifier(qco::CtrlOp op, RewriterBase& rewriter) {
  return unrollForward(op, rewriter);
}

LogicalResult unrollModifier(qco::PowOp op, RewriterBase& rewriter) {
  return unrollForward(op, rewriter);
}

/// Unroll a `qco.inv` modifier with more than one body unitary,
/// or fail if it cannot be unrolled.
LogicalResult unrollModifier(qco::InvOp op, RewriterBase& rewriter) {
  auto* body = op.getBody();
  if (!llvm::hasNItemsOrMore(body->getOps<qco::UnitaryOpInterface>(), 2)) {
    return failure();
  }
  hoistClassicalOps<qco::UnitaryOpInterface>(*body, op, rewriter);

  // Inverting the body reverses its data flow: the modifier inputs enter at the
  // yielded values and leave at the block arguments.
  IRMapping qubits;
  qubits.map(body->getTerminator()->getOperands(), op.getQubitsIn());

  rewriter.setInsertionPoint(op);
  for (auto unitary : llvm::reverse(body->getOps<qco::UnitaryOpInterface>())) {
    const auto inputs = llvm::map_to_vector(
        unitary.getOutputQubits(), [&](Value q) { return qubits.lookup(q); });
    auto invOp =
        qco::InvOp::create(rewriter, op.getLoc(), inputs,
                           [&](ValueRange args) -> SmallVector<Value> {
                             return cloneIntoBody(unitary, args, rewriter);
                           });
    qubits.map(unitary.getInputQubits(), invOp.getResults());
  }

  rewriter.replaceOp(
      op, llvm::map_to_vector(body->getArguments(),
                              [&](Value arg) { return qubits.lookup(arg); }));
  return success();
}

namespace {

struct ModifierInliner final : InlinerInterface {
  using InlinerInterface::InlinerInterface;

  SmallVector<CallOpInterface> calls;

  void processInlinedBlocks(iterator_range<Region::iterator> blocks) override {
    for (auto& block : blocks) {
      block.walk([&](CallOpInterface call) {
        if (isa<qc::CallOp, qco::CallOp>(call.getOperation())) {
          calls.push_back(call);
        }
      });
    }
  }
};

struct UnrollModifiers final : impl::UnrollModifiersBase<UnrollModifiers> {
  void getDependentDialects(DialectRegistry& registry) const override {
    UnrollModifiersBase::getDependentDialects(registry);
    func::registerInlinerExtension(registry);
    LLVM::registerInlinerInterface(registry);
  }

protected:
  void runOnOperation() override {
    SmallVector<CallOpInterface> calls;
    getOperation()->walk([&](CallOpInterface call) {
      if (!isa<qc::CallOp, qco::CallOp>(call.getOperation())) {
        return;
      }
      for (auto* parent = call->getParentOp(); parent != nullptr;
           parent = parent->getParentOp()) {
        if (isa<qc::CtrlOp, qc::InvOp, qc::PowOp, qco::CtrlOp, qco::InvOp,
                qco::PowOp>(parent)) {
          calls.push_back(call);
          return;
        }
      }
    });
    if (!calls.empty()) {
      ModifierInliner inliner(&getContext());
      inliner.calls = std::move(calls);
      const InlinerConfig config;
      SymbolTableCollection symbols;
      bool changed = false;
      while (!inliner.calls.empty()) {
        auto call = inliner.calls.pop_back_val();
        auto callee = dyn_cast_or_null<func::FuncOp>(
            call.resolveCallableInTable(&symbols));
        if (callee && succeeded(inlineCall(inliner, config.getCloneCallback(),
                                           call, callee, &callee.getBody()))) {
          call->erase();
          changed = true;
        }
      }
      if (changed) {
        normalizeGlobalPhases(getOperation());
      }
    }

    IRRewriter rewriter(&getContext());
    getOperation()->walk([&](Operation* modifier) {
      llvm::TypeSwitch<Operation*>(modifier)
          .Case<qc::CtrlOp, qc::InvOp, qc::PowOp, qco::CtrlOp, qco::InvOp,
                qco::PowOp>([&](auto op) {
            if (failed(unrollModifier(op, rewriter))) {
              LLVM_DEBUG(llvm::dbgs() << "Failed to unroll " << op->getName()
                                      << " at " << op.getLoc() << "\n");
            }
          });
    });
  }
};

} // namespace
} // namespace mlir::mqt
