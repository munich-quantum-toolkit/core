/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "mqt/Dialect/QC/Builder/QCProgramBuilder.h"

#include "mqt/Dialect/MQT/IR/MQTDialect.h"
#include "mqt/Dialect/MQT/IR/ProgramBuilder.h"
#include "mqt/Dialect/MQT/Utils/Parameters.h"
#include "mqt/Dialect/QC/IR/QCDialect.h"
#include "mqt/Dialect/QC/IR/QCOps.h"

#include "mlir/Conversion/ControlFlowToSCF/ControlFlowToSCF.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Dominance.h"
#include "mlir/IR/Location.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/Region.h"
#include "mlir/IR/TypeUtilities.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Transforms/CFGToSCF.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "mlir/Transforms/RegionUtils.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/SaveAndRestore.h"

#include <cstddef>
#include <cstdint>
#include <tuple>
#include <utility>
#include <variant>

using namespace mlir::mqt;

namespace mlir::qc {

QCProgramBuilder::LoopBuilder::LoopBuilder(QCProgramBuilder& builder)
    : builder_(builder), location_(builder.getLoc()) {}

QCProgramBuilder::LoopBuilder::LoopBuilder(QCProgramBuilder& builder,
                                           ValueRange initialState, Value step)
    : LoopBuilder(builder) {
  step_ = step;
  regionOp_ = scf::ExecuteRegionOp::create(builder_, location_,
                                           initialState.getTypes());
  auto& region = regionOp_.getRegion();
  auto* entry = builder_.createBlock(&region);
  SmallVector<Location> locations(initialState.size(), location_);
  header_ =
      builder_.createBlock(&region, {}, initialState.getTypes(), locations);
  SmallVector<Type> decisionTypes{builder_.getI1Type()};
  llvm::append_range(decisionTypes, initialState.getTypes());
  decision_ = builder_.createBlock(
      &region, {}, decisionTypes,
      SmallVector<Location>(decisionTypes.size(), location_));
  exit_ = builder_.createBlock(&region, {}, initialState.getTypes(), locations);
  builder_.setInsertionPointToEnd(entry);
  cf::BranchOp::create(builder_, location_, header_, initialState);
  builder_.setInsertionPointToEnd(header_);
}

QCProgramBuilder::LoopBuilder
QCProgramBuilder::LoopBuilder::forBody(QCProgramBuilder& builder,
                                       TypeRange stateTypes) {
  LoopBuilder body(builder);
  SmallVector<Type> types{builder.getI1Type()};
  llvm::append_range(types, stateTypes);
  body.regionOp_ = scf::ExecuteRegionOp::create(builder, types);
  auto& region = body.regionOp_.getRegion();
  body.header_ = builder.createBlock(&region);
  body.decision_ = builder.createBlock(
      &region, {}, types, SmallVector<Location>(types.size(), body.location_));
  body.exit_ = body.decision_;
  builder.setInsertionPointToEnd(body.header_);
  return body;
}

ValueRange QCProgramBuilder::LoopBuilder::arguments() {
  return header_->getArguments();
}

void QCProgramBuilder::LoopBuilder::enterBody(Value condition,
                                              ValueRange state) {
  auto* current = builder_.getInsertionBlock();
  auto* body = builder_.createBlock(&regionOp_.getRegion());
  builder_.setInsertionPointToEnd(current);
  if (matchPattern(condition, m_One())) {
    cf::BranchOp::create(builder_, location_, body);
  } else {
    SmallVector<Value> exitValues{
        arith::ConstantIntOp::create(builder_, location_, 0, 1),
    };
    llvm::append_range(exitValues, state);
    cf::CondBranchOp::create(builder_, location_, condition, body, ValueRange{},
                             decision_, exitValues);
  }
  builder_.setInsertionPointToEnd(body);
}

void QCProgramBuilder::LoopBuilder::branch(bool continuing, ValueRange state) {
  // Keep forwarding blocks free of constants so cf can bypass them.
  auto entry = OpBuilder::atBlockBegin(&regionOp_.getRegion().front());
  SmallVector<Value> values{
      arith::ConstantIntOp::create(entry, location_, continuing ? 1 : 0, 1),
  };
  llvm::append_range(values, state);
  cf::BranchOp::create(builder_, location_, decision_, values);
}

FailureOr<SmallVector<Value>> QCProgramBuilder::LoopBuilder::finish() {
  if (decision_ != exit_) {
    builder_.setInsertionPointToEnd(decision_);
    auto continuing = decision_->getArgument(0);
    SmallVector<Value> state(decision_->getArguments().drop_front());
    if (step_) {
      auto next =
          arith::AddIOp::create(builder_, location_, state.front(), step_);
      state.front() = arith::SelectOp::create(builder_, location_, continuing,
                                              next, state.front());
    }
    cf::CondBranchOp::create(builder_, location_, continuing, header_, state,
                             exit_, state);
  }
  builder_.setInsertionPointToEnd(exit_);
  scf::YieldOp::create(builder_, location_, exit_->getArguments());

  // Bypass empty branches before lifting turns their joins into switches.
  auto* context = builder_.getContext();
  RewritePatternSet patterns(context);
  cf::BranchOp::getCanonicalizationPatterns(patterns, context);
  cf::CondBranchOp::getCanonicalizationPatterns(patterns, context);
  auto terminators =
      llvm::map_to_vector(regionOp_.getRegion(),
                          [](Block& block) { return block.getTerminator(); });
  if (failed(applyOpPatternsGreedily(terminators, std::move(patterns)))) {
    return regionOp_.emitError("cannot canonicalize loop branches");
  }
  return liftControlFlow(builder_, regionOp_);
}

FailureOr<SmallVector<Value>>
QCProgramBuilder::liftControlFlow(OpBuilder& builder,
                                  scf::ExecuteRegionOp regionOp) {
  IRRewriter rewriter(builder.getContext());
  // Straight-line code needs no structuring.
  if (!regionOp.getRegion().hasOneBlock()) {
    std::ignore = eraseUnreachableBlocks(rewriter, regionOp->getRegions());
    DominanceInfo dominance;
    struct QCControlFlow final : ControlFlowToSCFTransformation {
      explicit QCControlFlow(Operation* op) : before(op) {}

      Value getUndefValue(Location loc, OpBuilder&, Type type) override {
        // Keep generated placeholders outside the region being rewritten.
        auto value =
            ControlFlowToSCFTransformation::getUndefValue(loc, before, type);
        placeholders.push_back(value);
        return value;
      }

      OpBuilder before;
      SmallVector<Value> placeholders;
    };
    QCControlFlow transformation(regionOp);
    if (failed(transformCFGToSCF(regionOp.getRegion(), transformation,
                                 dominance))) {
      return regionOp.emitError("cannot structure control flow");
    }
    RewritePatternSet patterns(builder.getContext());
    scf::WhileOp::getCanonicalizationPatterns(patterns, builder.getContext());
    scf::IfOp::getCanonicalizationPatterns(patterns, builder.getContext());
    arith::SelectOp::getCanonicalizationPatterns(patterns,
                                                 builder.getContext());
    arith::TruncIOp::getCanonicalizationPatterns(patterns,
                                                 builder.getContext());
    SmallVector<Operation*> operations;
    // The greedy worklist is LIFO: simplify children before their parents.
    regionOp.getRegion().walk<WalkOrder::PreOrder>(
        [&](Operation* op) { operations.push_back(op); });
    if (failed(applyOpPatternsGreedily(operations, std::move(patterns)))) {
      return regionOp.emitError("cannot canonicalize control flow");
    }
    std::ignore = runRegionDCE(rewriter, regionOp->getRegions());
    // Let SCF fold redundant loop state before filling inactive slots.
    for (Value value : transformation.placeholders) {
      auto* op = value.getDefiningOp();
      if (value.use_empty()) {
        rewriter.eraseOp(op);
      } else if (value.getType().isSignlessIntOrIndexOrFloat()) {
        rewriter.setInsertionPoint(op);
        rewriter.replaceOpWithNewOp<arith::ConstantOp>(
            op, builder.getZeroAttr(value.getType()));
      }
    }
  }
  auto& block = regionOp.getRegion().front();
  auto terminator = cast<scf::YieldOp>(block.getTerminator());
  SmallVector<Value> results(terminator.getResults());
  rewriter.inlineBlockBefore(&block, regionOp);
  rewriter.eraseOp(terminator);
  builder.setInsertionPointAfter(regionOp);
  rewriter.eraseOp(regionOp);
  return results;
}

QCProgramBuilder::QCProgramBuilder(MLIRContext* context)
    : ProgramBuilder(context, "<qc-program-builder>") {
  context->loadDialect<QCDialect>();
  allocations.entryBlock = getInsertionBlock();
}

func::FuncOp QCProgramBuilder::createFunction(
    const StringRef name, const TypeRange argumentTypes,
    const function_ref<SmallVector<Value>(ValueRange)> body) {
  const InsertionGuard insertionGuard(*this);
  const llvm::SaveAndRestore guard(allocations, FunctionAllocations{});
  auto function = beginFunction(name, argumentTypes);
  auto* block = getInsertionBlock();
  allocations.entryBlock = block;

  SmallVector<Value> results = body(block->getArguments());
  if (block->mightHaveTerminator()) {
    llvm::reportFatalUsageError(
        "Function callback must not create a terminator");
  }

  const auto isQuantum = [](Value result) {
    return isa<QubitType>(getElementTypeOrSelf(result.getType()));
  };
  if (llvm::any_of(results, [&](Value result) {
        return isa<BlockArgument>(result) && isQuantum(result);
      })) {
    llvm::reportFatalUsageError("QC functions must not return borrowed qubits");
  }

  releaseFunctionAllocations();
  function.setType(
      getFunctionType(argumentTypes, ValueRange(results).getTypes()));
  func::ReturnOp::create(*this, results);
  if (llvm::any_of(results, isQuantum) &&
      failed(verifyQuantumReleaseOrder(function))) {
    llvm::reportFatalUsageError("QC functions must not return released qubits");
  }
  return function;
}

func::FuncOp QCProgramBuilder::createUnitaryFunction(
    const StringRef name, const TypeRange argumentTypes,
    const function_ref<void(ValueRange)> body) {
  auto function =
      createFunction(name, argumentTypes, [&](ValueRange arguments) {
        body(arguments);
        return SmallVector<Value>{};
      });
  mqt::setUnitaryFunction(function);
  return function;
}

SmallVector<Value> QCProgramBuilder::call(func::FuncOp callee,
                                          ValueRange operands) {
  checkCall(callee, operands);
  if (mqt::isUnitaryFunction(callee)) {
    CallOp::create(*this,
                   FlatSymbolRefAttr::get(getContext(), callee.getName()),
                   operands);
    return {};
  }
  auto callOp = func::CallOp::create(*this, callee, operands);
  return SmallVector<Value>(callOp.getResults());
}

Value QCProgramBuilder::indexConstant(const int64_t value) {
  checkFinalized();
  return arith::ConstantIndexOp::create(*this, value).getResult();
}

Value QCProgramBuilder::QubitRegister::operator[](const size_t index) const {
  if (index >= qubits.size()) {
    llvm::reportFatalUsageError("Qubit index out of bounds");
  }
  return qubits[index];
}

Value QCProgramBuilder::allocQubit() {
  checkFinalized();
  ensureAllocationMode(AllocationMode::Dynamic);

  auto qubit = AllocOp::create(*this).getResult();
  allocations.liveQubits.try_emplace(qubit, allocations.qubits.size());
  allocations.qubits.push_back(qubit);
  return qubit;
}

Value QCProgramBuilder::staticQubit(const uint64_t index) {
  checkFinalized();
  ensureAllocationMode(AllocationMode::Static);

  if (const auto it = allocations.staticQubits.find(index);
      it != allocations.staticQubits.end()) {
    return it->second;
  }

  // The insertion block can belong to a region that is still under
  // construction and has no parent operation.
  OpBuilder::InsertionGuard guard(*this);
  setInsertionPointToStart(allocations.entryBlock);
  auto qubit = StaticOp::create(*this, index).getQubit();
  allocations.staticQubits.try_emplace(index, qubit);
  return qubit;
}

QCProgramBuilder::QubitRegister
QCProgramBuilder::allocQubitRegister(const int64_t size, const StringRef name) {
  auto memref = allocQubitRegisterStorage(size, name);

  SmallVector<Value> qubits;
  qubits.reserve(size);
  for (int64_t i = 0; i < size; ++i) {
    auto index = arith::ConstantIndexOp::create(*this, i);
    qubits.emplace_back(loadQubit(memref, index));
  }

  return {.value = memref, .qubits = std::move(qubits)};
}

Value QCProgramBuilder::allocQubitRegisterStorage(const int64_t size,
                                                  const StringRef name) {
  checkFinalized();
  ensureAllocationMode(AllocationMode::Dynamic);

  if (size <= 0) {
    llvm::reportFatalUsageError("Size must be positive");
  }
  auto memrefType = MemRefType::get({size}, QubitType::get(getContext()));
  auto alloc = memref::AllocOp::create(*this, memrefType);
  if (!name.empty()) {
    getContext()
        ->getLoadedDialect<mqt::MQTDialect>()
        ->getRegisterNameAttrHelper()
        .setAttr(alloc, getStringAttr(name));
  }
  auto memref = alloc.getResult();
  allocations.registers.push_back(memref);
  return memref;
}

Value QCProgramBuilder::loadQubit(Value memref, Value index) {
  checkFinalized();
  return memref::LoadOp::create(*this, memref, index).getResult();
}

//===----------------------------------------------------------------------===//
// Measurement and Reset
//===----------------------------------------------------------------------===//

Value QCProgramBuilder::measure(Value qubit) {
  checkFinalized();
  auto measureOp = MeasureOp::create(*this, qubit);
  return measureOp.getResult();
}

Value QCProgramBuilder::measure(Value qubit, Value reg,
                                const std::variant<int64_t, Value>& index) {
  checkFinalized();
  auto measureOp = MeasureOp::create(*this, qubit);
  auto result = measureOp.getResult();
  storeClassicalBit(result, reg, index);
  return result;
}

QCProgramBuilder& QCProgramBuilder::measureQubitRegister(Value qubits,
                                                         Value bits,
                                                         const int64_t size) {
  return scfFor(0, size, 1, [&](Value index) {
    measure(loadQubit(qubits, index), bits, index);
  });
}

QCProgramBuilder& QCProgramBuilder::reset(Value qubit) {
  checkFinalized();
  ResetOp::create(*this, qubit);
  return *this;
}

//===----------------------------------------------------------------------===//
// Unitary Operations
//===----------------------------------------------------------------------===//

QCProgramBuilder& QCProgramBuilder::gphase(const mqt::FloatParameter& theta) {
  checkFinalized();
  GPhaseOp::create(*this, theta);
  return *this;
}

QCProgramBuilder& QCProgramBuilder::cgphase(const mqt::FloatParameter& theta,
                                            Value control) {
  return mcgphase(theta, {control});
}

QCProgramBuilder& QCProgramBuilder::mcgphase(const mqt::FloatParameter& theta,
                                             ValueRange controls) {
  auto param = variantToValue(*this, getLoc(), theta);
  ctrl(controls, ValueRange{},
       [&](ValueRange /*targets*/) { GPhaseOp::create(*this, param); });
  return *this;
}

#define MQT_BUILDER_GATE_1(OP, NAME, DECL, ARGS, OPERANDS, VALUES, EACH, ...)  \
  QCProgramBuilder& QCProgramBuilder::NAME(DECL Value qubit) {                 \
    checkFinalized();                                                          \
    OP::create(*this, qubit OPERANDS);                                         \
    return *this;                                                              \
  }                                                                            \
  QCProgramBuilder& QCProgramBuilder::c##NAME(DECL Value control,              \
                                              Value target) {                  \
    return mc##NAME(ARGS control, target);                                     \
  }                                                                            \
  QCProgramBuilder& QCProgramBuilder::mc##NAME(DECL ValueRange controls,       \
                                               Value target) {                 \
    checkFinalized();                                                          \
    EACH(MQT_GATE_MATERIALIZE, __VA_ARGS__)                                    \
    return ctrl(controls, target,                                              \
                [&](Value targetArg) { NAME(VALUES targetArg); });             \
  }

#define MQT_BUILDER_GATE_2(OP, NAME, DECL, ARGS, OPERANDS, VALUES, EACH, ...)  \
  QCProgramBuilder& QCProgramBuilder::NAME(DECL Value qubit0, Value qubit1) {  \
    checkFinalized();                                                          \
    OP::create(*this, qubit0, qubit1 OPERANDS);                                \
    return *this;                                                              \
  }                                                                            \
  QCProgramBuilder& QCProgramBuilder::c##NAME(DECL Value control,              \
                                              Value qubit0, Value qubit1) {    \
    return mc##NAME(ARGS control, qubit0, qubit1);                             \
  }                                                                            \
  QCProgramBuilder& QCProgramBuilder::mc##NAME(DECL ValueRange controls,       \
                                               Value qubit0, Value qubit1) {   \
    checkFinalized();                                                          \
    EACH(MQT_GATE_MATERIALIZE, __VA_ARGS__)                                    \
    return ctrl(                                                               \
        controls, ValueRange{qubit0, qubit1},                                  \
        [&](ValueRange targets) { NAME(VALUES targets[0], targets[1]); });     \
  }

#define MQT_BUILDER_GATE_3(OP, NAME, DECL, ARGS, OPERANDS, VALUES, EACH, ...)  \
  QCProgramBuilder& QCProgramBuilder::NAME(DECL Value qubit0, Value qubit1,    \
                                           Value qubit2) {                     \
    checkFinalized();                                                          \
    OP::create(*this, qubit0, qubit1, qubit2 OPERANDS);                        \
    return *this;                                                              \
  }                                                                            \
  QCProgramBuilder& QCProgramBuilder::c##NAME(                                 \
      DECL Value control, Value qubit0, Value qubit1, Value qubit2) {          \
    return mc##NAME(ARGS control, qubit0, qubit1, qubit2);                     \
  }                                                                            \
  QCProgramBuilder& QCProgramBuilder::mc##NAME(                                \
      DECL ValueRange controls, Value qubit0, Value qubit1, Value qubit2) {    \
    checkFinalized();                                                          \
    EACH(MQT_GATE_MATERIALIZE, __VA_ARGS__)                                    \
    return ctrl(controls, ValueRange{qubit0, qubit1, qubit2},                  \
                [&](ValueRange targets) {                                      \
                  NAME(VALUES targets[0], targets[1], targets[2]);             \
                });                                                            \
  }

#include "mqt/Dialect/MQT/Utils/ProgramGates.def"

// BarrierOp

QCProgramBuilder& QCProgramBuilder::barrier(ValueRange qubits) {
  checkFinalized();
  BarrierOp::create(*this, qubits);
  return *this;
}

QCProgramBuilder& QCProgramBuilder::unitary(ValueRange qubits,
                                            DenseElementsAttr matrix) {
  checkFinalized();
  UnitaryOp::create(*this, matrix, qubits);
  return *this;
}

//===----------------------------------------------------------------------===//
// Modifiers
//===----------------------------------------------------------------------===//

void emitGateWithModifiers(OpBuilder& builder, Location loc,
                           ValueRange controls, ValueRange targets,
                           ValueRange openControls, bool adjoint,
                           function_ref<void(ValueRange)> body) {
  const auto emit = [&](ValueRange qubits) {
    if (adjoint) {
      InvOp::create(builder, loc, qubits, body);
    } else {
      body(qubits);
    }
  };
  for (auto qubit : openControls) {
    XOp::create(builder, loc, qubit);
  }
  if (controls.empty()) {
    emit(targets);
  } else {
    CtrlOp::create(builder, loc, controls, targets, emit);
  }
  for (auto qubit : openControls) {
    XOp::create(builder, loc, qubit);
  }
}

void QCProgramBuilder::withGateModifiers(ValueRange controls,
                                         ValueRange targets,
                                         ValueRange openControls, bool adjoint,
                                         function_ref<void(ValueRange)> body) {
  checkFinalized();
  emitGateWithModifiers(*this, getLoc(), controls, targets, openControls,
                        adjoint, body);
}

QCProgramBuilder&
QCProgramBuilder::ctrl(ValueRange controls, ValueRange targets,
                       const function_ref<void(ValueRange)>& body) {
  checkFinalized();
  CtrlOp::create(*this, controls, targets, body);
  return *this;
}

QCProgramBuilder&
QCProgramBuilder::ctrl(ValueRange controls, Value target,
                       const function_ref<void(Value)>& body) {
  checkFinalized();
  CtrlOp::create(*this, controls, target, body);
  return *this;
}

QCProgramBuilder&
QCProgramBuilder::inv(ValueRange qubits,
                      const function_ref<void(ValueRange)>& body) {
  checkFinalized();
  InvOp::create(*this, qubits, body);
  return *this;
}

QCProgramBuilder&
QCProgramBuilder::pow(const mqt::FloatParameter& exponent, ValueRange qubits,
                      const function_ref<void(ValueRange)>& body) {
  checkFinalized();
  PowOp::create(*this, exponent, qubits, body);
  return *this;
}

QCProgramBuilder& QCProgramBuilder::pow(const mqt::FloatParameter& exponent,
                                        Value qubit,
                                        const function_ref<void(Value)>& body) {
  checkFinalized();
  PowOp::create(*this, exponent, qubit, body);
  return *this;
}

QCProgramBuilder& QCProgramBuilder::inv(Value qubit,
                                        const function_ref<void(Value)>& body) {
  checkFinalized();
  InvOp::create(*this, qubit, body);
  return *this;
}

//===----------------------------------------------------------------------===//
// SCF operations
//===----------------------------------------------------------------------===//

QCProgramBuilder&
QCProgramBuilder::scfFor(const std::variant<int64_t, Value>& lowerbound,
                         const std::variant<int64_t, Value>& upperbound,
                         const std::variant<int64_t, Value>& step,
                         const function_ref<void(Value)>& body) {
  scfFor(lowerbound, upperbound, step, {}, [&](Value i, ValueRange) {
    body(i);
    return SmallVector<Value>{};
  });
  return *this;
}

ValueRange QCProgramBuilder::scfFor(
    const std::variant<int64_t, Value>& lowerbound,
    const std::variant<int64_t, Value>& upperbound,
    const std::variant<int64_t, Value>& step, ValueRange initial,
    function_ref<SmallVector<Value>(Value, ValueRange)> body) {
  checkFinalized();

  auto loc = getLoc();
  auto lb = variantToValue(*this, loc, lowerbound);
  auto ub = variantToValue(*this, loc, upperbound);
  auto stepSize = variantToValue(*this, loc, step);

  auto loop = scf::ForOp::create(
      *this, lb, ub, stepSize, initial,
      [&](OpBuilder& b, Location l, Value iv, ValueRange args) {
        auto results = body(iv, args);
        if (!llvm::equal(args.getTypes(), ValueRange(results).getTypes())) {
          llvm::reportFatalUsageError(
              "scf.for body must preserve the number and types of loop-carried "
              "values");
        }
        scf::YieldOp::create(b, l, results);
      });
  return loop.getResults();
}

QCProgramBuilder&
QCProgramBuilder::scfWhile(const function_ref<void()>& beforeBody,
                           const function_ref<void()>& afterBody) {
  checkFinalized();

  scf::WhileOp::create(
      *this, TypeRange{}, ValueRange{},
      [&](OpBuilder& b, Location, ValueRange) {
        auto* insertionBlock = b.getInsertionBlock();
        beforeBody();
        if (!isa_and_nonnull<scf::ConditionOp>(
                insertionBlock->getTerminator())) {
          llvm::reportFatalUsageError(
              "scf.while beforeBody must terminate with scf.condition");
        }
      },
      [&](OpBuilder& b, Location loc, ValueRange) {
        afterBody();
        scf::YieldOp::create(b, loc);
      });

  return *this;
}

QCProgramBuilder&
QCProgramBuilder::scfIf(const std::variant<bool, Value>& cond,
                        const function_ref<void()>& thenBody,
                        const function_ref<void()>& elseBody) {
  checkFinalized();

  auto condition = variantToValue(*this, getLoc(), cond);

  auto buildRegion = [&](const function_ref<void()>& body) {
    return [&, body](OpBuilder& b, Location loc) {
      body();
      scf::YieldOp::create(b, loc);
    };
  };

  if (!elseBody) {
    scf::IfOp::create(*this, condition, buildRegion(thenBody));
  } else {
    scf::IfOp::create(*this, condition, buildRegion(thenBody),
                      buildRegion(elseBody));
  }
  return *this;
}

QCProgramBuilder&
QCProgramBuilder::scfIf(Value reg, const std::variant<int64_t, Value>& index,
                        const function_ref<void()>& thenBody,
                        const function_ref<void()>& elseBody) {
  checkFinalized();
  auto condition = loadClassicalBit(reg, index);
  return scfIf(condition, thenBody, elseBody);
}

QCProgramBuilder&
QCProgramBuilder::scfIndexSwitch(const std::variant<int64_t, Value>& arg,
                                 ArrayRef<int64_t> cases,
                                 ArrayRef<function_ref<void()>> caseBodies,
                                 const function_ref<void()>& defaultBody) {
  checkFinalized();

  if (cases.size() != caseBodies.size()) {
    const char* msg = "Each case must have a corresponding case body function";
    llvm::reportFatalUsageError(msg);
    llvm_unreachable(msg);
  }

  auto argValue = variantToValue(*this, getLoc(), arg);
  auto switchOp =
      scf::IndexSwitchOp::create(*this, {}, argValue, cases, cases.size());

  const InsertionGuard guard(*this);
  const auto buildRegion = [&](Region& region, const function_ref<void()>& f) {
    createBlock(&region); // Implicitly sets the insertion point.
    f();
    scf::YieldOp::create(*this, getLoc());
  };

  for (auto [region, f] :
       llvm::zip_equal(switchOp.getCaseRegions(), caseBodies)) {
    buildRegion(region, f);
  }

  buildRegion(switchOp.getDefaultRegion(), defaultBody);

  return *this;
}

QCProgramBuilder& QCProgramBuilder::scfCondition(Value condition) {
  checkFinalized();
  scf::ConditionOp::create(*this, condition, ValueRange{});
  return *this;
}

QCProgramBuilder&
QCProgramBuilder::scfCondition(Value reg,
                               const std::variant<int64_t, Value>& index) {
  checkFinalized();
  auto condition = loadClassicalBit(reg, index);
  return scfCondition(condition);
}

//===----------------------------------------------------------------------===//
// Deallocation
//===----------------------------------------------------------------------===//

QCProgramBuilder& QCProgramBuilder::dealloc(Value qubit) {
  checkFinalized();

  if (isa_and_nonnull<memref::LoadOp>(qubit.getDefiningOp())) {
    llvm::reportFatalUsageError(
        "Register-backed qubits cannot be deallocated manually");
  }

  const auto allocation = allocations.liveQubits.find(qubit);
  if (allocation == allocations.liveQubits.end()) {
    llvm::reportFatalUsageError("Invalid qubit deallocation");
  }
  allocations.qubits[allocation->second] = {};
  allocations.liveQubits.erase(allocation);

  // Create the DeallocOp
  DeallocOp::create(*this, qubit);

  return *this;
}

//===----------------------------------------------------------------------===//
// Finalization
//===----------------------------------------------------------------------===//

void QCProgramBuilder::releaseFunctionAllocations() {
  for (auto qubit : allocations.qubits) {
    if (qubit) {
      DeallocOp::create(*this, qubit);
    }
  }

  for (auto memref : allocations.registers) {
    memref::DeallocOp::create(*this, memref);
  }
  allocations = {};
}

OwningOpRef<ModuleOp> QCProgramBuilder::finalize(ValueRange returnValues) {
  return finishProgram(returnValues, [this] { releaseFunctionAllocations(); });
}

OwningOpRef<ModuleOp> QCProgramBuilder::build(
    MLIRContext* context,
    const function_ref<SmallVector<Value>(QCProgramBuilder&)>& buildFunc) {
  QCProgramBuilder builder(context);
  auto result = buildFunc(builder);
  return builder.finalize(result);
}

OwningOpRef<ModuleOp> QCProgramBuilder::build(
    MLIRContext* context,
    const function_ref<Value(QCProgramBuilder&)>& buildFunc) {
  QCProgramBuilder builder(context);
  auto result = buildFunc(builder);
  return builder.finalize(result);
}

} // namespace mlir::qc
