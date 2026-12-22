/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "mqt/Dialect/MQT/Transforms/LegalizePayloadControlFlow.h"

#include "mqt/Compiler/TargetEnvironment.h"
#include "mqt/Dialect/MQT/IR/MQTDialect.h"
#include "mqt/Dialect/MQT/IR/PayloadVersion.h"
#include "mqt/Dialect/MQT/Transforms/Passes.h"
#include "mqt/Dialect/QCO/IR/QCODialect.h"
#include "mqt/Dialect/QCO/IR/QCOOps.h"
#include "mqt/Dialect/QCO/QCOUtils.h"
#include "mqt/Dialect/QCO/Transforms/Passes.h"
#include "mqt/Dialect/QTensor/IR/QTensorDialect.h"
#include "mqt/Dialect/QTensor/IR/QTensorOps.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/SCF/Transforms/Transforms.h"
#include "mlir/Dialect/SCF/Utils/Utils.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/Visitors.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"
#include "mlir/Support/WalkResult.h"
#include "mlir/Transforms/DialectConversion.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

#include "llvm/ADT/APInt.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/MathExtras.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <utility>

namespace mlir::qco {

#define GEN_PASS_DEF_LEGALIZECONTROLFLOW
#define GEN_PASS_DEF_QUANTUMLOOPUNROLL
#define GEN_PASS_DEF_UNROLLLOOPSFORPAYLOAD
#include "mqt/Dialect/QCO/Transforms/Passes.h.inc"

/// Expand a statically bounded loop within the cumulative cloning budget.
static LogicalResult unrollStaticLoop(IRRewriter& rewriter, scf::ForOp loop,
                                      const llvm::APInt& tripCount,
                                      uint64_t maxOperations,
                                      uint64_t& clonedOperations,
                                      int64_t factor = -1) {
  if (tripCount.ule(1)) {
    if (failed(loop.promoteIfSingleIteration(rewriter))) {
      return loop.emitError(
          "failed to simplify a zero- or single-iteration loop");
    }
    return success();
  }

  auto* body = loop.getBody();
  auto* terminator = body->getTerminator();
  const bool emptyBody = llvm::hasSingleElement(*body);
  if (emptyBody) {
    auto yielded = loop.getYieldedValues();
    if (llvm::equal(yielded, loop.getRegionIterArgs())) {
      rewriter.replaceOp(loop, loop.getInitArgs());
      return success();
    }
    if (llvm::all_of(yielded, [&](Value value) {
          return loop.isDefinedOutsideOfLoop(value);
        })) {
      rewriter.replaceOp(loop, yielded);
      return success();
    }
  }

  uint64_t bodyOperations = 0;
  loop.getRegion().walk(
      [&](Operation* operation) { bodyOperations += operation != terminator; });
  bodyOperations = std::max(bodyOperations, uint64_t{1});
  const bool partial =
      factor > 1 && tripCount.ugt(static_cast<uint64_t>(factor));
  auto copies = tripCount - 1;
  if (partial) {
    // The epilogue needs one extra copy for a nonzero remainder.
    copies = tripCount.urem(factor) == 0 ? factor - 1 : factor;
  }
  if (copies.ugt((maxOperations - clonedOperations) / bodyOperations)) {
    return loop.emitError() << "unrolling would clone more than "
                            << maxOperations << " loop-body operations";
  }
  clonedOperations += bodyOperations * copies.getZExtValue();
  // A static trip count above one requires a constant step.
  const auto step = getConstantAPIntValue(loop.getStep())->first;
  if (partial) {
    // MLIR computes the split point and compares bounds as signed int64_t.
    if (step.getBitWidth() > (loop.getUnsignedCmp() ? 63U : 64U) ||
        (!loop.getUnsignedCmp() && (step * factor).isNegative()) ||
        failed(loopUnrollByFactor(loop, factor))) {
      return loop.emitError() << "cannot unroll with factor " << factor;
    }
    return success();
  }

  // MLIR numbers the cloned iterations with an unsigned index.
  if (tripCount.ugt(std::numeric_limits<unsigned>::max())) {
    return loop.emitError("too many iterations for MLIR loop unrolling");
  }
  if (emptyBody) {
    // generateUnrolledLoop expects an operation before the terminator.
    rewriter.setInsertionPointToStart(body);
    arith::ConstantIndexOp::create(rewriter, loop.getLoc(), 0);
  }

  // Materialize the original induction values without narrowing the bounds
  // to int64_t or requiring a representable step for the entire loop.
  generateUnrolledLoop(
      body, loop.getInductionVar(), tripCount.getZExtValue(),
      [&](unsigned i, Value iv, OpBuilder builder) {
        auto offset = arith::ConstantOp::create(
            builder, loop.getLoc(),
            builder.getIntegerAttr(iv.getType(), step * i));
        return builder.createOrFold<arith::AddIOp>(
            loop.getLoc(), loop.getLowerBound(), offset);
      },
      nullptr, loop.getRegionIterArgs(), loop.getYieldedValues());
  SmallVector<Value> args{loop.getLowerBound()};
  llvm::append_range(args, loop.getInitArgs());
  rewriter.inlineBlockBefore(body, loop, args);
  rewriter.replaceOp(loop, terminator->getOperands());
  rewriter.eraseOp(terminator);
  return success();
}

using mqt::getExactConstantTripCount;
using mqt::PayloadControlFeature;
using mqt::PayloadControlSupport;

[[nodiscard]] static bool hasLinearBranchState(Operation* operation) {
  return llvm::any_of(operation->getResultTypes(), isLinearQubitType) ||
         hasLinearQubitCapture(operation);
}

// Exactly one SSA use does not exclude captures in repeated regions.
static WalkResult verifyLoopCarriedState(Operation* operation) {
  if (isa<scf::ForOp, scf::WhileOp>(operation) &&
      hasLinearQubitCapture(operation)) {
    operation->emitOpError(
        "captures QCO linear values; pass them as iteration arguments");
    return WalkResult::interrupt();
  }
  return WalkResult::advance();
}

static WalkResult verifyControlFlowState(Operation* operation) {
  if (verifyLoopCarriedState(operation).wasInterrupted()) {
    return WalkResult::interrupt();
  }
  if (isa<scf::IfOp, scf::IndexSwitchOp>(operation) &&
      hasLinearBranchState(operation)) {
    operation->emitOpError("SCF control flow cannot carry QCO linear values");
    return WalkResult::interrupt();
  }
  return WalkResult::advance();
}

static LogicalResult foldStaticBranches(ModuleOp moduleOp) {
  mqt::simplifyClassicalControl(moduleOp);
  // Fold branches without transforming loops before the capture and unroll
  // safety checks below.
  RewritePatternSet patterns(moduleOp.getContext());
  populateFoldStaticIfPatterns(patterns);
  IndexSwitchOp::getCanonicalizationPatterns(patterns, moduleOp.getContext());
  scf::IfOp::getCanonicalizationPatterns(patterns, moduleOp.getContext());
  scf::IndexSwitchOp::getCanonicalizationPatterns(patterns,
                                                  moduleOp.getContext());
  // Structured IR has no unreachable blocks or block arguments to prune, and
  // the driver already erases dead operations; region DCE would only add a
  // module walk per iteration.
  return applyPatternsGreedily(
      moduleOp, std::move(patterns),
      mqt::localRewriteConfig().setUseTopDownTraversal().setMaxIterations(
          GreedyRewriteConfig::kNoLimit));
}

/// Recover the mapping from integer labels to quantum bodies. OpenQASM
/// represents shared labels by a constant-valued SCF switch before the QCO
/// switch. Only fold a table with no other effects or users.
using RegisterCases = llvm::SmallMapVector<int64_t, Region*, 4>;

static LogicalResult resolveCaseTable(scf::IndexSwitchOp table,
                                      RegisterCases& cases, Region*& fallback) {
  RegisterCases resolved;
  Region* other = nullptr;
  for (auto [index, region] : llvm::enumerate(table->getRegions())) {
    Block& block = region.front();
    if (!llvm::all_of(block.without_terminator(), [](Operation& nested) {
          return isa<arith::ConstantOp>(nested);
        })) {
      return failure();
    }
    const auto key = getConstantAPIntValue(
        getAsOpFoldResult(block.getTerminator()->getOperand(0)));
    if (!key || !key->first.isIntN(32)) {
      return failure();
    }
    auto* body = cases.lookup(static_cast<int64_t>(key->first.getZExtValue()));
    if (body == nullptr) {
      body = fallback;
    }
    if (index == 0) {
      other = body;
    } else {
      resolved.try_emplace(table.getCases()[index - 1], body);
    }
  }
  fallback = other;
  cases = std::move(resolved);
  return success();
}

/// Equality tests of distinct labels are mutually exclusive. Thread the
/// qubits through sibling branches instead of nesting one per label.
static void lowerRegisterSwitch(IndexSwitchOp op,
                                const PayloadControlSupport& support,
                                uint64_t& remaining) {
  auto cast = op.getArg().getDefiningOp<arith::IndexCastUIOp>();
  if (!cast || op.getNumCases() == 0 ||
      support.coversMultiwayBranching(op, op.getNumCases()) ||
      !op.getClassicalResults().empty() ||
      !support.coversDepth(PayloadControlFeature::ForwardBranching, op)) {
    return;
  }
  RegisterCases cases;
  for (auto [key, region] :
       llvm::zip_equal(op.getCases(), op.getCaseRegions())) {
    cases.try_emplace(key, &region);
  }
  Region* fallback = &op.getDefaultRegion();
  auto table = cast.getIn().getDefiningOp<scf::IndexSwitchOp>();
  Value selector = cast.getIn();
  if (table) {
    auto input = table.getArg().getDefiningOp<arith::IndexCastUIOp>();
    if (!input || table.getNumResults() != 1 || !table->hasOneUse() ||
        !cast->hasOneUse() || table->getBlock() != op->getBlock() ||
        failed(resolveCaseTable(table, cases, fallback))) {
      return;
    }
    selector = input.getIn();
  }

  while (auto extension = selector.getDefiningOp<arith::ExtUIOp>()) {
    selector = extension.getIn();
  }
  // The cast to index must preserve the tested value even on 32-bit hosts.
  auto type = dyn_cast<IntegerType>(selector.getType());
  if (!type || type.getWidth() > 32 ||
      llvm::any_of(cases.keys(), [&](int64_t key) {
        return !llvm::isUIntN(type.getWidth(), static_cast<uint64_t>(key));
      })) {
    return;
  }
  // An empty default needs no test. Never enumerate a large complement.
  const uint64_t domain = uint64_t{1} << type.getWidth();
  Block& block = fallback->front();
  if (cases.size() < domain &&
      (!llvm::hasSingleElement(block) ||
       !llvm::equal(block.getArguments(),
                    block.getTerminator()->getOperands()))) {
    if (cases.size() + 1 != domain) {
      return;
    }
    int64_t key = 0;
    while (cases.contains(key)) {
      ++key;
    }
    cases.try_emplace(key, fallback);
  }

  // Move each body once. Charge only additional uses of a shared arm.
  DenseMap<Region*, uint64_t> uses;
  for (auto* body : cases.values()) {
    ++uses[body];
  }
  auto budget = remaining;
  for (auto [body, count] : uses) {
    if (count > 1) {
      uint64_t size = 0;
      body->walk([&](Operation*) { ++size; });
      if (size > budget / (count - 1)) {
        return;
      }
      budget -= size * (count - 1);
    }
  }

  remaining = budget;
  IRRewriter rewriter(op);
  ValueRange targets = op.getTargets();
  const auto loc = op.getLoc();
  for (auto [key, body] : cases) {
    rewriter.setInsertionPoint(op);
    auto constant = arith::ConstantIntOp::create(rewriter, loc, type, key);
    auto eq = arith::CmpIOp::create(rewriter, loc, arith::CmpIPredicate::eq,
                                    selector, constant);
    auto branch = IfOp::create(rewriter, loc, TypeRange{},
                               op.getLinearResults().getTypes(), eq, targets);
    if (--uses[body] != 0) {
      IRMapping mapping;
      body->cloneInto(&branch.getThenRegion(), mapping);
    } else {
      rewriter.inlineRegionBefore(*body, branch.getThenRegion(),
                                  branch.getThenRegion().end());
    }
    auto& pass = branch.getElseRegion().emplaceBlock();
    pass.addArguments(targets.getTypes(), SmallVector(targets.size(), loc));
    rewriter.setInsertionPointToEnd(&pass);
    YieldOp::create(rewriter, loc, pass.getArguments());
    targets = branch.getLinearResults();
  }
  rewriter.replaceOp(op, targets);
  if (cast->use_empty()) {
    rewriter.eraseOp(cast);
  }
  if (table) {
    rewriter.eraseOp(table);
  }
}

/// Guard the body before static placement unrolls the indexed loop.
static LogicalResult guardIndexedLoop(scf::WhileOp loop,
                                      const mqt::CountedWhile& range,
                                      PatternRewriter& rewriter) {
  if (!range.canElideInduction || !loop.isDefinedOutsideOfLoop(range.step)) {
    return failure();
  }
  const auto flag = range.active.getArgNumber();
  TypeRange types = loop.getResultTypes();
  if (llvm::any_of(types.take_front(flag), isLinearQubitType) ||
      !llvm::all_of(types.drop_front(flag), isLinearQubitType) ||
      !llvm::any_of(types.drop_front(flag), llvm::IsaPred<RankedTensorType>)) {
    return failure();
  }
  auto loc = loop.getLoc();
  auto counted =
      scf::ForOp::create(rewriter, loc, loop.getInits().front(), range.upper,
                         range.step, loop.getInits().drop_front());
  ValueRange args = counted.getBody()->getArguments();
  auto wires = args.drop_front(flag + 1);
  rewriter.setInsertionPointToStart(counted.getBody());
  auto branch = IfOp::create(rewriter, loc, args.slice(1, flag).getTypes(),
                             wires.getTypes(), args[flag], wires);
  scf::YieldOp::create(rewriter, loc, branch.getResults());

  // Both arms thread the same wires. Only the active arm updates the state.
  const auto addArm = [&](Region& region, ValueRange state) {
    auto* block = rewriter.createBlock(&region, {}, wires.getTypes(),
                                       SmallVector(wires.size(), loc));
    SmallVector<Value> values(state);
    llvm::append_range(values, block->getArguments());
    return values;
  };
  auto yield = loop.getYieldOp();
  auto inputs = addArm(branch.getThenRegion(), args.take_front(flag));
  rewriter.mergeBlocks(loop.getAfterBody(), branch.thenBlock(), inputs);
  rewriter.replaceOpWithNewOp<YieldOp>(yield, yield.getResults().drop_front());
  auto forwarded = addArm(branch.getElseRegion(), args.slice(1, flag));
  YieldOp::create(rewriter, loc, forwarded);

  SmallVector<Value> results{loop.getInits().front()};
  llvm::append_range(results, counted.getResults());
  results.erase(results.begin() + flag);
  rewriter.replaceOp(loop, results);
  return success();
}

// A comparison on a single bit needs no classical computation. Keep the
// register as the branch operand so placement sees the original measurement.
static void normalizeBitTest(IfOp branch) {
  auto* test = branch.getCondition().getDefiningOp();
  bool equality = false;
  if (auto cmp = dyn_cast_if_present<arith::CmpIOp>(test)) {
    equality = cmp.getPredicate() == arith::CmpIPredicate::eq;
    if (!equality && cmp.getPredicate() != arith::CmpIPredicate::ne) {
      return;
    }
  } else if (!isa_and_present<arith::XOrIOp>(test)) {
    return;
  }
  if (!test->getOperand(0).getType().isInteger(1)) {
    return;
  }
  for (const unsigned i : {0U, 1U}) {
    const auto literal = getConstantIntValue(test->getOperand(1 - i));
    if (!literal) {
      continue;
    }
    // XOR with one and equality with zero both invert the bit.
    if (equality ? *literal == 0 : *literal != 0) {
      Region tmp;
      tmp.takeBody(branch.getThenRegion());
      branch.getThenRegion().takeBody(branch.getElseRegion());
      branch.getElseRegion().takeBody(tmp);
    }
    branch.getConditionMutable().set(test->getOperand(i));
    if (test->use_empty()) {
      test->erase();
    }
    break;
  }
}

static LogicalResult legalizeControlFlow(ModuleOp moduleOp,
                                         const PayloadControlSupport& support,
                                         uint64_t maxOperations) {
  if (moduleOp.walk(verifyControlFlowState).wasInterrupted()) {
    return failure();
  }
  if (support.requiresRegisterEquality()) {
    moduleOp.walk(normalizeBitTest);
    moduleOp.walk([&](IndexSwitchOp op) {
      lowerRegisterSwitch(op, support, maxOperations);
    });
  }
  ConversionTarget target(*moduleOp.getContext());
  RewritePatternSet patterns(moduleOp.getContext());
  mqt::populatePayloadControlFlowPatternsAndLegality(target, patterns, support,
                                                     /*includeQCO=*/true);
  return applyPartialConversion(moduleOp, target, std::move(patterns));
}

LogicalResult lowerIndexSwitches(ModuleOp moduleOp) {
  return legalizeControlFlow(moduleOp,
                             PayloadControlSupport::branchesAndLoops(),
                             /*maxOperations=*/0);
}

namespace {

struct QuantumLoopUnroll final
    : impl::QuantumLoopUnrollBase<QuantumLoopUnroll> {
  using Base::Base;

protected:
  void runOnOperation() override {
    if (unrollFactor < -1) {
      getOperation()->emitError() << "invalid unroll factor " << unrollFactor;
      return signalPassFailure();
    }
    if (unrollFactor == 0 || unrollFactor == 1) {
      return markAllAnalysesPreserved();
    }

    IRRewriter rewriter(&getContext());
    const auto budget = UnrollLoopsForPayloadOptions{}.maxOperations;
    uint64_t cloned = 0;
    do {
      SmallVector<scf::ForOp> loops;
      getOperation().walk([&](scf::ForOp loop) {
        if (llvm::any_of(loop.getInitArgs().getTypes(), isQubitOrTensor)) {
          loops.push_back(loop);
        }
      });
      if (loops.empty()) {
        return;
      }

      bool changed = false;
      for (auto loop : loops) {
        const auto trips = unrollFactor == -1 ? loop.getStaticTripCount()
                                              : getExactConstantTripCount(loop);
        if (!trips) {
          if (unrollFactor == -1) {
            continue;
          }
          loop.emitError(
              "partial unrolling requires literal loop bounds and step");
          return signalPassFailure();
        }
        if (failed(unrollStaticLoop(rewriter, loop, *trips, budget, cloned,
                                    unrollFactor))) {
          return signalPassFailure();
        }
        changed = true;
      }
      if (!changed) {
        loops.front().emitError("failed to fully unroll");
        return signalPassFailure();
      }
      // Folding the outer induction values can expose more literal bounds.
      if (unrollFactor == -1 &&
          failed(applyPatternsGreedily(getOperation(),
                                       RewritePatternSet(&getContext()),
                                       mqt::localRewriteConfig()))) {
        return signalPassFailure();
      }
    } while (unrollFactor == -1);
  }
};

class UpliftStaticWhile final : public OpRewritePattern<scf::WhileOp> {
public:
  UpliftStaticWhile(MLIRContext* context, const PayloadControlSupport& support)
      : OpRewritePattern(context), support_(&support) {}

  LogicalResult matchAndRewrite(scf::WhileOp loop,
                                PatternRewriter& rewriter) const override {
    const bool placement = !support_->supportsIndexedQubits() &&
                           loop.getInits().size() == loop.getNumResults() + 1;
    if (!placement &&
        support_->coversIteration(PayloadControlFeature::ConditionalLoop, loop,
                                  loop.getStaticTripCount())) {
      return failure();
    }
    auto range = mqt::matchCountedWhile(loop);
    if (!range) {
      return failure();
    }
    const auto index = range->induction;
    APInt lower, upper, stride;
    if (!matchPattern(loop.getInits()[index], m_ConstantInt(&lower)) ||
        !matchPattern(range->upper, m_ConstantInt(&upper)) ||
        !matchPattern(range->step, m_ConstantInt(&stride))) {
      return failure();
    }
    if (range->active) {
      return placement ? guardIndexedLoop(loop, *range, rewriter) : failure();
    }

    // A wrapping while counter is not a finite counted loop. Use wider
    // arithmetic to prove that even its final increment stays representable.
    const auto width = lower.getBitWidth();
    const auto start = lower.sext(width + 2);
    const auto end = upper.sext(width + 2);
    const auto incrementValue = stride.sext(width + 2);
    const auto iterations =
        start.slt(end) ? (end - start + incrementValue - 1).sdiv(incrementValue)
                       : llvm::APInt(width + 2, 0);
    const auto exitValue = start + iterations * incrementValue;
    if (!exitValue.isSignedIntN(width)) {
      return failure();
    }

    auto exitUses = llvm::to_vector(
        llvm::make_pointer_range(loop.getResult(index).getUses()));
    auto counted = scf::upliftWhileToForLoop(rewriter, loop);
    if (failed(counted)) {
      return failure();
    }
    if (!exitUses.empty()) {
      // LLVM 23 reconstructs the last body index, not the exit value. Use the
      // proven constant until all supported LLVM versions preserve this result.
      rewriter.setInsertionPointAfter(*counted);
      auto constant = arith::ConstantOp::create(
          rewriter, counted->getLoc(),
          rewriter.getIntegerAttr(counted->getInductionVar().getType(),
                                  exitValue.trunc(width)));
      for (OpOperand* use : exitUses) {
        rewriter.modifyOpInPlace(use->getOwner(), [&] { use->set(constant); });
      }
    }
    return success();
  }

private:
  const PayloadControlSupport* support_;
};

struct UnrollLoopsForPayload final
    : impl::UnrollLoopsForPayloadBase<UnrollLoopsForPayload> {
  using UnrollLoopsForPayloadBase::UnrollLoopsForPayloadBase;

  void getDependentDialects(DialectRegistry& registry) const override {
    UnrollLoopsForPayloadBase::getDependentDialects(registry);
    mqt::createPromoteClassicalMemory()->getDependentDialects(registry);
  }

  static bool carriesQTensor(scf::ForOp loop) {
    return llvm::any_of(loop.getInitArgs(), [](Value value) {
      return isQubitTensor(value.getType());
    });
  }

  /// Specialize a nested sweep before expanding its enclosing repetition.
  static std::pair<scf::ForOp, llvm::APInt>
  selectTensorLoop(scf::ForOp loop, const llvm::APInt& tripCount) {
    if (tripCount.ugt(1)) {
      // Do not cross branches: an outer induction value may make them dead.
      for (auto nested : loop.getBody()->getOps<scf::ForOp>()) {
        if (const auto nestedCount = getExactConstantTripCount(nested);
            nestedCount && carriesQTensor(nested)) {
          return selectTensorLoop(nested, *nestedCount);
        }
      }
    }
    return {loop, tripCount};
  }

protected:
  void runOnOperation() override {
    const auto support = PayloadControlSupport::read(
        getOperation(), getAnalysis<TargetEnvironmentAnalysis>(), payloadSpec);
    if (!support) {
      signalPassFailure();
      return;
    }

    if (failed(foldStaticBranches(getOperation())) ||
        getOperation().walk(verifyLoopCarriedState).wasInterrupted()) {
      signalPassFailure();
      return;
    }

    uint64_t clonedOperations = 0U;
    OpPassManager cleanup(ModuleOp::getOperationName());
    cleanup.addPass(mqt::createPromoteClassicalMemory());
    IRRewriter rewriter(&getContext());
    while (true) {
      if (failed(runPipeline(cleanup, getOperation())) ||
          failed(foldStaticBranches(getOperation()))) {
        signalPassFailure();
        return;
      }
      const auto whileLoop = getOperation().walk(
          [](scf::WhileOp) { return WalkResult::interrupt(); });
      if (whileLoop.wasInterrupted()) {
        RewritePatternSet patterns(&getContext());
        patterns.add<UpliftStaticWhile>(&getContext(), *support);
        if (failed(applyPatternsGreedily(getOperation(), std::move(patterns),
                                         mqt::localRewriteConfig()))) {
          signalPassFailure();
          return;
        }
      }
      SmallVector<std::pair<scf::ForOp, llvm::APInt>> loops;
      SmallVector<scf::ForOp> repetitions;
      getOperation().walk<WalkOrder::PreOrder>([&](scf::ForOp loop) {
        const auto tripCount = getExactConstantTripCount(loop);
        const bool tensor = carriesQTensor(loop);
        if ((!tensor || support->supportsIndexedQubits()) &&
            support->coversIteration(PayloadControlFeature::CountedIteration,
                                     loop, tripCount)) {
          return WalkResult::advance();
        }
        if (!tripCount) {
          return WalkResult::skip();
        }
        auto selected = tensor && !support->supportsIndexedQubits()
                            ? selectTensorLoop(loop, *tripCount)
                            : std::pair{loop, *tripCount};
        if (selected.first != loop) {
          for (auto parent = selected.first->getParentOfType<scf::ForOp>();;
               parent = parent->getParentOfType<scf::ForOp>()) {
            repetitions.push_back(parent);
            if (parent == loop) {
              break;
            }
          }
        }
        loops.push_back(selected);
        return WalkResult::skip();
      });
      if (loops.empty()) {
        return;
      }

      for (size_t index = 0; index < loops.size(); ++index) {
        auto [loop, tripCount] = loops[index];
        SmallVector<scf::ForOp> nestedLoops;
        if (tripCount == 1) {
          loop.getRegion().walk<WalkOrder::PreOrder>([&](scf::ForOp nested) {
            nestedLoops.push_back(nested);
            return WalkResult::skip();
          });
        }
        if (failed(unrollStaticLoop(rewriter, loop, tripCount, maxOperations,
                                    clonedOperations))) {
          return signalPassFailure();
        }
        // Promotion preserves child operations and can make their bounds
        // literal. Defer larger loops until static branches have folded.
        for (auto nested : nestedLoops) {
          const auto nestedTripCount = getExactConstantTripCount(nested);
          if (nestedTripCount && *nestedTripCount == 1 &&
              !support->coversIteration(PayloadControlFeature::CountedIteration,
                                        nested, nestedTripCount)) {
            loops.emplace_back(nested, *nestedTripCount);
          }
        }
      }

      if (!repetitions.empty()) {
        RewritePatternSet patterns(&getContext());
        getContext()
            .getLoadedDialect<qtensor::QTensorDialect>()
            ->getCanonicalizationPatterns(patterns);
        qtensor::ExtractOp::getCanonicalizationPatterns(patterns,
                                                        &getContext());
        qtensor::InsertOp::getCanonicalizationPatterns(patterns, &getContext());
        SmallVector<Operation*> operations;
        for (auto repetition : repetitions) {
          operations.push_back(repetition);
          for (Operation& operation : repetition.getBody()->getOperations()) {
            if (operation.getNumRegions() == 0) {
              operations.push_back(&operation);
            }
          }
        }
        // Canonicalize the enclosing loop chain without visiting unrelated
        // regions. General folding below may erase these saved roots.
        if (failed(applyOpPatternsGreedily(
                operations, std::move(patterns),
                GreedyRewriteConfig{}.setStrictness(
                    GreedyRewriteStrictness::ExistingAndNewOps)))) {
          signalPassFailure();
          return;
        }
      }
    }
  }
};

struct LegalizeControlFlow final
    : impl::LegalizeControlFlowBase<LegalizeControlFlow> {
  using LegalizeControlFlowBase::LegalizeControlFlowBase;

protected:
  void runOnOperation() override {
    const auto& analysis = getAnalysis<TargetEnvironmentAnalysis>();
    const auto support =
        PayloadControlSupport::read(getOperation(), analysis, payloadSpec);
    if (analysis &&
        analysis.environment().payloadSpecification().format().id ==
            mqt::IQM_JSON_FORMAT_ID &&
        !analysis.environment().target().feedbackRoutes()) {
      if (auto entry = mqt::getEntryPoint(getOperation());
          entry && !entry.getOps<IfOp>().empty() &&
          entry.getOps<StaticOp>().empty()) {
        entry.emitError("automatic placement requires known feedback routes");
        return signalPassFailure();
      }
    }
    if (!support ||
        failed(legalizeControlFlow(getOperation(), *support, maxOperations))) {
      signalPassFailure();
    }
  }
};

} // namespace
} // namespace mlir::qco
