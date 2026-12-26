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
#include "mqt/Dialect/CBit/IR/CBitOps.h"
#include "mqt/Dialect/MQT/IR/MQTAttributes.h"
#include "mqt/Dialect/MQT/IR/MQTDialect.h"
#include "mqt/Dialect/MQT/Transforms/Passes.h"
#include "mqt/Dialect/QC/IR/QCOps.h"
#include "mqt/Dialect/QCO/IR/QCOOps.h"

#include "mlir/AsmParser/AsmParser.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Arith/Utils/Utils.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/Visitors.h"
#include "mlir/Interfaces/ControlFlowInterfaces.h"
#include "mlir/Support/WalkResult.h"
#include "mlir/Transforms/DialectConversion.h"

#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringSwitch.h"
#include "llvm/Support/Error.h"

#include <algorithm>
#include <concepts>
#include <utility>

namespace mlir::mqt {

#define GEN_PASS_DEF_LEGALIZECONTROLFLOW
#include "mqt/Dialect/MQT/Transforms/Passes.h.inc"

// Bound generated nesting to keep recursive IR processing manageable.
constexpr uint64_t MAX_SWITCH_EXPANSION_DEPTH = 256U;

std::optional<PayloadControlSupport>
PayloadControlSupport::read(ModuleOp moduleOp,
                            const TargetEnvironmentAnalysis& analysis,
                            StringRef specification) {
  std::optional<PayloadSpecification> explicitPayload;
  if (!specification.empty()) {
    auto attribute = dyn_cast_or_null<mqt::PayloadSpecAttr>(
        parseAttribute(specification, moduleOp.getContext()));
    auto payload = PayloadSpecification::create(attribute);
    if (!payload) {
      moduleOp.emitError() << "invalid payload-spec: "
                           << llvm::toString(payload.takeError());
      return std::nullopt;
    }
    explicitPayload = std::move(*payload);
  } else if (!analysis) {
    moduleOp.emitError()
        << "payload control-flow legalization requires a valid "
           "mqt.target_env: "
        << analysis.error();
    return std::nullopt;
  }

  auto support = forPayload(
      explicitPayload ? *explicitPayload
                      : analysis.environment().payloadSpecification());
  support.indexedQubits_ =
      !explicitPayload && analysis.environment().supportsIndexedQubits();
  return support;
}

PayloadControlSupport
PayloadControlSupport::forPayload(const PayloadSpecification& payload) {
  PayloadControlSupport support;
  for (const ProgramCapability& capability : payload.capabilities()) {
    const auto feature =
        llvm::StringSwitch<std::optional<PayloadControlFeature>>(capability.id)
            .Case(ProgramCapability::FORWARD_BRANCHING,
                  PayloadControlFeature::ForwardBranching)
            .Case(ProgramCapability::COUNTED_ITERATION,
                  PayloadControlFeature::CountedIteration)
            .Case(ProgramCapability::CONDITIONAL_LOOP,
                  PayloadControlFeature::ConditionalLoop)
            .Case(ProgramCapability::MULTIWAY_BRANCHING,
                  PayloadControlFeature::MultiwayBranching)
            .Default(std::nullopt);
    if (!feature) {
      continue;
    }

    CapabilityGroup& group = support.get(*feature);
    if (capability.value != 0U) {
      continue;
    }

    group = CapabilityGroup{.usable = true};
    for (const ProgramConstraint& constraint : capability.constraints) {
      applyConstraint(group, *feature, constraint.id, constraint.value);
    }
  }
  return support;
}

const PayloadControlSupport::CapabilityGroup&
PayloadControlSupport::get(PayloadControlFeature feature) const {
  return groups_[static_cast<size_t>(feature)];
}

static bool isRegisterRead(Value value) {
  return value.getDefiningOp<cbit::ReadOp>() ||
         value.getDefiningOp<cbit::LoadOp>() ||
         value.getDefiningOp<qc::MeasureOp>() ||
         value.getDefiningOp<qco::MeasureOp>();
}

static bool isRegisterEquality(Value condition) {
  if (isRegisterRead(condition) && condition.getType().isInteger(1)) {
    return true;
  }
  if (auto compare = condition.getDefiningOp<arith::CmpIOp>()) {
    if (compare.getPredicate() != arith::CmpIPredicate::eq) {
      return false;
    }
    return (isRegisterRead(compare.getLhs()) &&
            matchPattern(compare.getRhs(), m_Constant())) ||
           (isRegisterRead(compare.getRhs()) &&
            matchPattern(compare.getLhs(), m_Constant()));
  }
  if (auto negate = condition.getDefiningOp<arith::XOrIOp>();
      negate && condition.getType().isInteger(1)) {
    return (isRegisterRead(negate.getLhs()) &&
            matchPattern(negate.getRhs(), m_One())) ||
           (isRegisterRead(negate.getRhs()) &&
            matchPattern(negate.getLhs(), m_One()));
  }
  return false;
}

bool PayloadControlSupport::coversBranch(Operation* operation,
                                         Value condition) const {
  return coversBranch(operation, condition, controlDepth(operation));
}

bool PayloadControlSupport::coversBranch(Operation* operation, Value condition,
                                         uint64_t depth) const {
  return coversBranch(condition, depth, [&] {
    return !operation
                ->walk([](Operation* nested) {
                  return isa<qc::MeasureOp, qc::ResetOp, qco::MeasureOp,
                             qco::ResetOp, cbit::StoreOp, cbit::WriteOp>(nested)
                             ? WalkResult::interrupt()
                             : WalkResult::advance();
                })
                .wasInterrupted();
  });
}

bool PayloadControlSupport::coversBranch(
    Value condition, uint64_t depth,
    function_ref<bool()> unitaryBranches) const {
  if (!coversDepth(PayloadControlFeature::ForwardBranching, depth)) {
    return false;
  }
  const auto& group = get(PayloadControlFeature::ForwardBranching);
  if (group.requiresRegisterEquality &&
      (!condition || !isRegisterEquality(condition))) {
    return false;
  }
  if (condition && group.maxConditionWidth) {
    SmallVector<Value> pending{condition};
    llvm::DenseSet<Value> visited;
    while (!pending.empty()) {
      const auto value = pending.pop_back_val();
      if (!visited.insert(value).second) {
        continue;
      }
      if (auto integer = dyn_cast<IntegerType>(value.getType());
          integer && integer.getWidth() > *group.maxConditionWidth) {
        return false;
      }
      if (auto* producer = value.getDefiningOp();
          producer != nullptr && !isRegisterRead(value)) {
        llvm::append_range(pending, producer->getOperands());
      }
    }
  }
  return !group.unitaryOnlyBranches || unitaryBranches();
}

bool PayloadControlSupport::coversDepth(PayloadControlFeature feature,
                                        Operation* operation) const {
  return coversDepth(feature, controlDepth(operation));
}

bool PayloadControlSupport::coversDepth(PayloadControlFeature feature,
                                        uint64_t depth) const {
  const CapabilityGroup& group = get(feature);
  return group.usable &&
         (!group.maxNestingDepth || depth <= *group.maxNestingDepth);
}

bool PayloadControlSupport::coversIteration(
    PayloadControlFeature feature, Operation* operation,
    const std::optional<llvm::APInt>& tripCount) const {
  return coversIteration(feature, controlDepth(operation), tripCount);
}

bool PayloadControlSupport::coversIteration(
    PayloadControlFeature feature, uint64_t depth,
    const std::optional<llvm::APInt>& tripCount) const {
  if (!coversDepth(feature, depth)) {
    return false;
  }
  const CapabilityGroup& group = get(feature);
  if (!group.maxIterationCount) {
    return true;
  }
  return tripCount && tripCount->ule(*group.maxIterationCount);
}

bool PayloadControlSupport::coversMultiwayBranching(Operation* operation,
                                                    uint64_t caseCount) const {
  return coversMultiwayBranching(controlDepth(operation), caseCount);
}

bool PayloadControlSupport::coversMultiwayBranching(uint64_t depth,
                                                    uint64_t caseCount) const {
  if (!coversDepth(PayloadControlFeature::MultiwayBranching, depth)) {
    return false;
  }
  const CapabilityGroup& group = get(PayloadControlFeature::MultiwayBranching);
  return !group.maxCaseCount || caseCount <= *group.maxCaseCount;
}

bool PayloadControlSupport::canLowerSwitch(Operation* operation,
                                           uint64_t caseCount) const {
  const auto& group = get(PayloadControlFeature::ForwardBranching);
  const auto depth = controlDepth(operation);
  const auto maximum =
      std::min(MAX_SWITCH_EXPANSION_DEPTH,
               group.maxNestingDepth.value_or(MAX_SWITCH_EXPANSION_DEPTH));
  if (!group.usable || depth > maximum || caseCount > maximum - depth + 1U) {
    return false;
  }
  // Region zero is the default; explicit case i gains i enclosing branches.
  for (auto [index, region] : llvm::enumerate(operation->getRegions())) {
    const auto extraDepth = index == 0 ? caseCount - 1U : index - 1U;
    if (region
            .walk<WalkOrder::PreOrder>([&](Operation* nested) {
              return isStructuredControl(nested) &&
                             controlDepth(nested) >
                                 MAX_SWITCH_EXPANSION_DEPTH - extraDepth
                         ? WalkResult::interrupt()
                         : WalkResult::advance();
            })
            .wasInterrupted()) {
      return false;
    }
  }
  return true;
}

uint64_t PayloadControlSupport::controlDepth(Operation* operation) {
  uint64_t depth = 1U;
  for (Operation* parent = operation->getParentOp(); parent != nullptr;
       parent = parent->getParentOp()) {
    if (isStructuredControl(parent)) {
      ++depth;
    }
  }
  return depth;
}

bool PayloadControlSupport::isStructuredControl(Operation* operation) {
  return isa<qco::IfOp, qco::IndexSwitchOp, scf::IfOp, scf::IndexSwitchOp,
             scf::ForOp, scf::WhileOp>(operation);
}

PayloadControlSupport::CapabilityGroup&
PayloadControlSupport::get(PayloadControlFeature feature) {
  return groups_[static_cast<size_t>(feature)];
}

void PayloadControlSupport::applyConstraint(CapabilityGroup& group,
                                            PayloadControlFeature feature,
                                            StringRef id, uint64_t value) {
  if (!group.usable) {
    return;
  }
  if (value == 0U) {
    group.usable = false;
    return;
  }
  if (feature == PayloadControlFeature::ForwardBranching) {
    if (id == ProgramConstraint::MAX_CONDITION_WIDTH) {
      group.maxConditionWidth = value;
      return;
    }
    if (id == ProgramConstraint::REQUIRES_REGISTER_EQUALITY && value == 1U) {
      group.requiresRegisterEquality = true;
      return;
    }
    if (id == ProgramConstraint::UNITARY_ONLY_BRANCHES && value == 1U) {
      group.unitaryOnlyBranches = true;
      return;
    }
  }
  if (id == ProgramConstraint::MAX_NESTING_DEPTH) {
    group.maxNestingDepth = value;
    return;
  }
  if (id == ProgramConstraint::MAX_ITERATION_COUNT &&
      (feature == PayloadControlFeature::CountedIteration ||
       feature == PayloadControlFeature::ConditionalLoop)) {
    group.maxIterationCount = value;
    return;
  }
  if (id == ProgramConstraint::MAX_CASE_COUNT &&
      feature == PayloadControlFeature::MultiwayBranching) {
    group.maxCaseCount = value;
    return;
  }
  group.usable = false;
}

std::optional<CountedWhile> matchCountedWhile(scf::WhileOp loop) {
  auto before = loop.getBeforeArguments();
  auto after = loop.getAfterArguments();
  auto condition = loop.getConditionOp();
  Value test = condition.getCondition();
  BlockArgument active;
  if (auto both = test.getDefiningOp<arith::AndIOp>()) {
    auto flag = both.getRhs();
    test = both.getLhs();
    if (isa<BlockArgument>(test)) {
      std::swap(test, flag);
    }
    active = dyn_cast<BlockArgument>(flag);
    if (!active || active.getOwner() != loop.getBeforeBody() ||
        active.getArgNumber() == 0 ||
        !matchPattern(loop.getInits()[active.getArgNumber()], m_One())) {
      return std::nullopt;
    }
  }
  if (!llvm::equal(condition.getArgs(),
                   llvm::make_filter_range(
                       before, [&](Value arg) { return arg != active; }))) {
    return std::nullopt;
  }
  auto compare = test.getDefiningOp<arith::CmpIOp>();
  if (!compare || !llvm::hasNItems(*loop.getBeforeBody(), active ? 3U : 2U)) {
    return std::nullopt;
  }
  Value counter = compare.getLhs();
  Value upper = compare.getRhs();
  if (compare.getPredicate() == arith::CmpIPredicate::sgt) {
    std::swap(counter, upper);
  } else if (compare.getPredicate() != arith::CmpIPredicate::slt) {
    return std::nullopt;
  }
  auto iv = dyn_cast<BlockArgument>(counter);
  if (!iv || iv.getOwner() != loop.getBeforeBody() ||
      (active && iv != before.front()) || !loop.isDefinedOutsideOfLoop(upper)) {
    return std::nullopt;
  }
  const auto index = iv.getArgNumber();
  auto next =
      loop.getYieldOp().getOperand(index).getDefiningOp<arith::AddIOp>();
  if (!next || !llvm::is_contained(next.getOperands(), after[index])) {
    return std::nullopt;
  }
  auto step = next.getLhs() == after[index] ? next.getRhs() : next.getLhs();
  APInt stride;
  if (!matchPattern(step, m_ConstantInt(&stride)) ||
      !stride.isStrictlyPositive()) {
    return std::nullopt;
  }
  const bool implicit =
      index == 0 && next.hasNoSignedWrap() &&
      (iv.getType().isIndex() || iv.getType().isInteger(64)) &&
      loop.getResult(0).use_empty();
  return CountedWhile{index, upper, step, active, implicit};
}

std::optional<llvm::APInt> getExactConstantTripCount(scf::ForOp loop) {
  if (!getConstantAPIntValue(getAsOpFoldResult(loop.getLowerBound())) ||
      !getConstantAPIntValue(getAsOpFoldResult(loop.getUpperBound())) ||
      !getConstantAPIntValue(getAsOpFoldResult(loop.getStep()))) {
    return std::nullopt;
  }
  return loop.getStaticTripCount();
}

namespace {

template <typename SwitchOp, typename IfOp, typename YieldOp>
class LowerIndexSwitch final : public OpConversionPattern<SwitchOp> {
public:
  LowerIndexSwitch(MLIRContext* context, const PayloadControlSupport& support)
      : OpConversionPattern<SwitchOp>(context), support_(support) {}

  LogicalResult
  matchAndRewrite(SwitchOp op, SwitchOp::Adaptor adaptor,
                  ConversionPatternRewriter& rewriter) const override {
    auto cases = op.getCaseRegions();
    ValueRange targets;
    if constexpr (std::same_as<SwitchOp, qco::IndexSwitchOp>) {
      targets = adaptor.getTargets();
    }
    if (cases.empty()) {
      Block& block = op.getDefaultRegion().front();
      Operation* terminator = block.getTerminator();
      rewriter.inlineBlockBefore(&block, op, targets);
      rewriter.replaceOp(op, terminator->getOperands());
      rewriter.eraseOp(terminator);
      return success();
    }
    if (!support_.canLowerSwitch(op, cases.size())) {
      return rewriter.notifyMatchFailure(
          op, "switch requires unsupported or excessive branching depth");
    }

    const auto loc = op.getLoc();
    // Compare integer selectors at the width of the case labels. A payload
    // can use narrower indices for addressing, as jeff does with i32.
    Value selector = adaptor.getArg();
    if (auto* producer = selector.getDefiningOp();
        isa_and_nonnull<arith::IndexCastOp, arith::IndexCastUIOp>(producer)) {
      selector = convertScalarToDtype(rewriter, loc, producer->getOperand(0),
                                      rewriter.getI64Type(),
                                      isa<arith::IndexCastUIOp>(producer));
    }
    IfOp replacement;
    for (auto [index, region] : llvm::enumerate(cases)) {
      auto constant = arith::ConstantOp::create(
          rewriter, loc,
          rewriter.getIntegerAttr(selector.getType(), op.getCases()[index]));
      auto condition =
          arith::CmpIOp::create(rewriter, loc, arith::CmpIPredicate::eq,
                                selector, constant.getResult());
      IfOp branch;
      if constexpr (std::same_as<SwitchOp, qco::IndexSwitchOp>) {
        branch =
            IfOp::create(rewriter, loc, op.getClassicalResults().getTypes(),
                         op.getLinearResults().getTypes(), condition, targets);
      } else {
        branch = IfOp::create(rewriter, loc, op.getResultTypes(), condition,
                              /*addThenBlock=*/false, /*addElseBlock=*/false);
      }
      if (!replacement) {
        replacement = branch;
      } else {
        YieldOp::create(rewriter, loc, branch.getResults());
      }
      auto& thenRegion = branch.getThenRegion();
      auto& elseRegion = branch.getElseRegion();
      rewriter.inlineRegionBefore(region, thenRegion, thenRegion.end());
      if (index + 1U == cases.size()) {
        rewriter.inlineRegionBefore(op.getDefaultRegion(),
                                    branch.getElseRegion(), elseRegion.end());
        break;
      }
      // Only QCO branches thread linear values into the next test.
      auto* block = rewriter.createBlock(&elseRegion, elseRegion.end(),
                                         targets.getTypes(),
                                         SmallVector(targets.size(), loc));
      targets = block->getArguments();
    }
    rewriter.replaceOp(op, replacement.getResults());
    return success();
  }

private:
  const PayloadControlSupport& support_;
};

} // namespace

template <typename SwitchOp, typename IfOp, typename YieldOp>
static void addBranches(ConversionTarget& target, RewritePatternSet& patterns,
                        const PayloadControlSupport& support) {
  target.addDynamicallyLegalOp<IfOp>(
      [&](IfOp op) { return support.coversBranch(op, op.getCondition()); });
  target.addDynamicallyLegalOp<SwitchOp>([&](SwitchOp op) {
    return op.getNumCases() > 0 &&
           support.coversMultiwayBranching(op, op.getNumCases());
  });
  patterns.add<LowerIndexSwitch<SwitchOp, IfOp, YieldOp>>(patterns.getContext(),
                                                          support);
}

void populatePayloadControlFlowPatternsAndLegality(
    ConversionTarget& target, RewritePatternSet& patterns,
    const PayloadControlSupport& support, const bool includeQCO) {
  addBranches<scf::IndexSwitchOp, scf::IfOp, scf::YieldOp>(target, patterns,
                                                           support);
  if (includeQCO) {
    addBranches<qco::IndexSwitchOp, qco::IfOp, qco::YieldOp>(target, patterns,
                                                             support);
  }
  target.addDynamicallyLegalOp<scf::ForOp>([&](scf::ForOp op) {
    return support.coversIteration(PayloadControlFeature::CountedIteration, op,
                                   getExactConstantTripCount(op));
  });
  target.addDynamicallyLegalOp<scf::WhileOp>([&](scf::WhileOp op) {
    return support.coversIteration(PayloadControlFeature::ConditionalLoop, op,
                                   op.getStaticTripCount());
  });
  target.markUnknownOpDynamicallyLegal([](Operation* operation) {
    if (isa<scf::ExecuteRegionOp>(operation)) {
      return true;
    }
    return !isa<BranchOpInterface, RegionBranchOpInterface>(operation);
  });
}

namespace {

struct LegalizeControlFlow final
    : impl::LegalizeControlFlowBase<LegalizeControlFlow> {
  using LegalizeControlFlowBase::LegalizeControlFlowBase;

protected:
  void runOnOperation() override {
    const auto support = PayloadControlSupport::read(
        getOperation(), getAnalysis<TargetEnvironmentAnalysis>(), payloadSpec);
    if (!support) {
      signalPassFailure();
      return;
    }
    ConversionTarget target(getContext());
    RewritePatternSet patterns(&getContext());
    populatePayloadControlFlowPatternsAndLegality(target, patterns, *support);
    if (failed(applyPartialConversion(getOperation(), target,
                                      std::move(patterns)))) {
      signalPassFailure();
    }
  }
};

} // namespace

} // namespace mlir::mqt
