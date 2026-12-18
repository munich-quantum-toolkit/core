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
#include "mlir/IR/Operation.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"
#include "mlir/Transforms/Inliner.h"

#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/SmallVectorExtras.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/Debug.h"

#include <cstddef>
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

/// Clone @p unitary into the body of a new `qc` modifier, replacing its qubits
/// with the block arguments @p args.
static void cloneIntoBody(qc::UnitaryOpInterface unitary, ValueRange args,
                          RewriterBase& rewriter) {
  IRMapping mapping;
  mapping.map(unitary.getQubits(), args);
  rewriter.clone(*unitary.getOperation(), mapping);
}

/// Unroll a `qc.ctrl` modifier with more than one body unitary,
/// or fail if it cannot be unrolled.
static LogicalResult unrollModifier(qc::CtrlOp op, RewriterBase& rewriter) {
  auto* body = op.getBody();
  if (!llvm::hasNItemsOrMore(body->getOps<qc::UnitaryOpInterface>(), 2)) {
    return success();
  }
  hoistClassicalOps<qc::UnitaryOpInterface>(*body, op, rewriter);

  rewriter.setInsertionPoint(op);
  for (auto unitary : body->getOps<qc::UnitaryOpInterface>()) {
    const auto targets = llvm::map_to_vector(unitary.getQubits(), [&](Value q) {
      return getValueFromBlockArgument(q, op.getTargets());
    });
    qc::CtrlOp::create(
        rewriter, op.getLoc(), op.getControls(), targets,
        [&](ValueRange args) { cloneIntoBody(unitary, args, rewriter); });
  }
  rewriter.eraseOp(op);
  return success();
}

/// Reverse a composite QC inverse or a power of -1.
template <typename Op>
static LogicalResult unrollInverse(Op op, RewriterBase& rewriter) {
  Block* body = op.getBody();
  if (!llvm::hasNItemsOrMore(body->getOps<qc::UnitaryOpInterface>(), 2)) {
    return success();
  }
  hoistClassicalOps<qc::UnitaryOpInterface>(*body, op, rewriter);

  rewriter.setInsertionPoint(op);
  // (a b)^-1 = b^-1 a^-1, so the operations are inverted in reverse order.
  for (auto unitary : llvm::reverse(body->getOps<qc::UnitaryOpInterface>())) {
    const auto qubits = llvm::map_to_vector(unitary.getQubits(), [&](Value q) {
      return getValueFromBlockArgument(q, op.getQubits());
    });
    qc::InvOp::create(rewriter, op.getLoc(), qubits, [&](ValueRange args) {
      cloneIntoBody(unitary, args, rewriter);
    });
  }
  rewriter.eraseOp(op);
  return success();
}

static LogicalResult unrollModifier(qc::InvOp op, RewriterBase& rewriter) {
  return unrollInverse(op, rewriter);
}

void unrollModifiersForExport(ModuleOp moduleOp,
                              function_ref<bool(qc::CtrlOp)> keepControl) {
  IRRewriter rewriter(moduleOp.getContext());
  // Splitting an inner modifier can make its parent composite.
  moduleOp.walk([&](Operation* modifier) {
    if (auto control = dyn_cast<qc::CtrlOp>(modifier)) {
      if (!keepControl(control)) {
        static_cast<void>(unrollModifier(control, rewriter));
      }
    } else if (auto inverse = dyn_cast<qc::InvOp>(modifier)) {
      static_cast<void>(unrollInverse(inverse, rewriter));
    } else if (auto power = dyn_cast<qc::PowOp>(modifier)) {
      const auto exponent = power.getExponentValue();
      if (exponent == -1.) {
        static_cast<void>(unrollInverse(power, rewriter));
      } else if (exponent == 1. &&
                 llvm::hasNItemsOrMore(
                     power.getBody()->getOps<qc::UnitaryOpInterface>(), 2)) {
        inlineModifierBody(power, *power.getBody(), power.getQubits(),
                           rewriter);
      }
    }
  });
}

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

/// Unroll a `qc.pow` modifier with more than one body unitary,
/// or fail if it cannot be unrolled.
static LogicalResult unrollModifier(qc::PowOp op, RewriterBase& rewriter) {
  auto* body = op.getBody();
  if (!llvm::hasNItemsOrMore(body->getOps<qc::UnitaryOpInterface>(), 2)) {
    return success();
  }
  if (!hasIntegerExponent(op) || !hasDisjointBodyQubits(*body)) {
    return failure();
  }
  hoistClassicalOps<qc::UnitaryOpInterface>(*body, op, rewriter);

  rewriter.setInsertionPoint(op);
  for (auto unitary : body->getOps<qc::UnitaryOpInterface>()) {
    const auto qubits = llvm::map_to_vector(unitary.getQubits(), [&](Value q) {
      return getValueFromBlockArgument(q, op.getQubits());
    });
    qc::PowOp::create(
        rewriter, op.getLoc(), op.getExponent(), qubits,
        [&](ValueRange args) { cloneIntoBody(unitary, args, rewriter); });
  }
  rewriter.eraseOp(op);
  return success();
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

/// Unroll a `qco.ctrl` modifier with more than one body unitary,
/// or fail if it cannot be unrolled.
LogicalResult unrollModifier(qco::CtrlOp op, RewriterBase& rewriter) {
  auto* body = op.getBody();
  if (!llvm::hasNItemsOrMore(body->getOps<qco::UnitaryOpInterface>(), 2)) {
    return failure();
  }
  hoistClassicalOps<qco::UnitaryOpInterface>(*body, op, rewriter);

  // Thread the body's linear qubit values through the new modifiers.
  IRMapping qubits;
  qubits.map(body->getArguments(), op.getTargetsIn());

  rewriter.setInsertionPoint(op);
  SmallVector<Value> controls(op.getControlsIn());
  for (auto unitary : body->getOps<qco::UnitaryOpInterface>()) {
    const auto targets = llvm::map_to_vector(
        unitary.getInputQubits(), [&](Value q) { return qubits.lookup(q); });
    auto ctrlOp =
        qco::CtrlOp::create(rewriter, op.getLoc(), controls, targets,
                            [&](ValueRange args) -> SmallVector<Value> {
                              return cloneIntoBody(unitary, args, rewriter);
                            });
    controls.assign(ctrlOp.getControlsOut().begin(),
                    ctrlOp.getControlsOut().end());
    qubits.map(unitary.getOutputQubits(), ctrlOp.getTargetsOut());
  }

  SmallVector<Value> results(controls);
  for (auto yielded : body->getTerminator()->getOperands()) {
    results.push_back(qubits.lookup(yielded));
  }
  rewriter.replaceOp(op, results);
  return success();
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

/// Unroll a `qco.pow` modifier with more than one body unitary,
/// or fail if it cannot be unrolled.
LogicalResult unrollModifier(qco::PowOp op, RewriterBase& rewriter) {
  auto* body = op.getBody();
  if (!llvm::hasNItemsOrMore(body->getOps<qco::UnitaryOpInterface>(), 2)) {
    return failure();
  }
  if (!hasIntegerExponent(op) || !hasDisjointBodyWires(*body)) {
    return failure();
  }
  hoistClassicalOps<qco::UnitaryOpInterface>(*body, op, rewriter);

  IRMapping qubits;
  qubits.map(body->getArguments(), op.getQubitsIn());

  rewriter.setInsertionPoint(op);
  for (auto unitary : body->getOps<qco::UnitaryOpInterface>()) {
    const auto inputs = llvm::map_to_vector(
        unitary.getInputQubits(), [&](Value q) { return qubits.lookup(q); });
    auto powOp =
        qco::PowOp::create(rewriter, op.getLoc(), inputs, op.getExponent(),
                           [&](ValueRange args) -> SmallVector<Value> {
                             return cloneIntoBody(unitary, args, rewriter);
                           });
    qubits.map(unitary.getOutputQubits(), powOp.getResults());
  }

  rewriter.replaceOp(op,
                     llvm::map_to_vector(body->getTerminator()->getOperands(),
                                         [&](Value yielded) {
                                           return qubits.lookup(yielded);
                                         }));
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
      if (changed && failed(normalizeGlobalPhases(getOperation()))) {
        signalPassFailure();
        return;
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
