/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

/// @file test_qtensor_ir.cpp
/// Dedicated unit-test suite for the QTensor MLIR dialect.

#include "mqt/Dialect/QCO/Builder/QCOProgramBuilder.h"
#include "mqt/Dialect/QCO/IR/QCODialect.h"
#include "mqt/Dialect/QCO/IR/QCOOps.h"
#include "mqt/Dialect/QCO/QCOUtils.h"
#include "mqt/Dialect/QCO/Utils/LinearityUtils.h"
#include "mqt/Dialect/QTensor/IR/QTensorDialect.h"
#include "mqt/Dialect/QTensor/IR/QTensorOps.h"
#include "mqt/Support/Passes.h"

#include "Support/IRVerification.h"
#include "TestCaseUtils.h"
#include "qco_programs.h"

#include "gtest/gtest.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinTypeInterfaces.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/Location.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/IR/Types.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Transforms/Passes.h"

#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/raw_ostream.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <tuple>
#include <utility>

using namespace mlir;
using namespace mlir::qtensor;
using namespace mlir::qco;

namespace {

class QTensorTest : public ::testing::Test {
protected:
  std::unique_ptr<MLIRContext> context;

  QTensorTest() {
    DialectRegistry registry;
    registry.insert<QCODialect, arith::ArithDialect, func::FuncDialect,
                    memref::MemRefDialect, QTensorDialect>();
    context = std::make_unique<MLIRContext>();
    context->appendDialectRegistry(registry);
    context->loadAllAvailableDialects();
  }

  /// Build a module using the QCOProgramBuilder and run the cleanup pipeline.
  template <typename BuildFn>
  [[nodiscard]] OwningOpRef<ModuleOp> buildAndCleanup(BuildFn&& buildFn) const {
    auto module =
        QCOProgramBuilder::build(context.get(), std::forward<BuildFn>(buildFn));
    if (!module) {
      return {};
    }
    if (runQCOCleanupPipeline(module.get()).failed()) {
      return {};
    }
    return module;
  }

  /// Count occurrences of a specific op kind inside a module.
  template <typename OpT>
  [[nodiscard]] static std::size_t countOps(ModuleOp module) {
    std::size_t count = 0;
    module.walk([&](OpT) { ++count; });
    return count;
  }
};

TEST_F(QTensorTest, PrintsReadableTensorAndQubitNames) {
  auto loc = UnknownLoc::get(context.get());
  auto moduleOp = ModuleOp::create(loc);
  ImplicitLocOpBuilder builder(loc, context.get());
  builder.setInsertionPointToStart(moduleOp.getBody());
  auto tensorType =
      RankedTensorType::get({1}, qco::QubitType::get(context.get()));
  auto zero = arith::ConstantIndexOp::create(builder, 0);
  auto one = arith::ConstantIndexOp::create(builder, 1);
  auto tensor = qtensor::AllocOp::create(builder, tensorType, one.getResult());
  auto extracted =
      qtensor::ExtractOp::create(builder, tensor, zero.getResult());
  auto restored =
      qtensor::InsertOp::create(builder, extracted.getResult(),
                                extracted.getOutTensor(), zero.getResult());
  qtensor::DeallocOp::create(builder, restored.getResult());

  std::string text;
  llvm::raw_string_ostream stream(text);
  moduleOp.print(stream);
  stream.flush();
  EXPECT_NE(text.find("%qs = qtensor.alloc"), std::string::npos) << text;
  EXPECT_NE(text.find(", %q = qtensor.extract"), std::string::npos) << text;
  auto reparsed = parseSourceString<ModuleOp>(text, context.get());
  ASSERT_TRUE(reparsed);
  EXPECT_TRUE(succeeded(verify(*reparsed)));
}

TEST_F(QTensorTest, PrintsSourceRegisterNames) {
  auto moduleOp = parseSourceString<ModuleOp>(R"mlir(
    module {
      func.func @main() {
        %size = arith.constant 2 : index
        %alloc = qtensor.alloc(%size) {mqt.register_name = "qubits"} : tensor<2x!qco.qubit>
        %q = qco.alloc : !qco.qubit
        %elements = qtensor.from_elements %q {mqt.register_name = "ancilla pair"} : tensor<1x!qco.qubit>
        return
      }
    }
  )mlir",
                                              context.get());
  ASSERT_TRUE(moduleOp);

  std::string printed;
  llvm::raw_string_ostream stream(printed);
  moduleOp->print(stream);
  EXPECT_NE(printed.find("%qubits = qtensor.alloc"), std::string::npos)
      << printed;
  EXPECT_NE(printed.find("%ancilla_pair = qtensor.from_elements"),
            std::string::npos)
      << printed;
  auto reparsed = parseSourceString<ModuleOp>(printed, context.get());
  EXPECT_TRUE(reparsed);
}

// ============================================================================
// AllocOp
// ============================================================================

// AllocOp with a constant size ≤ 0 must fail verification.
TEST_F(QTensorTest, AllocOpZeroSizeFailsVerification) {
  auto loc = UnknownLoc::get(context.get());
  auto module = ModuleOp::create(loc);
  ImplicitLocOpBuilder b(loc, context.get());
  b.setInsertionPointToStart(module.getBody());

  auto qubitType = qco::QubitType::get(context.get());
  auto tensorType = RankedTensorType::get({ShapedType::kDynamic}, qubitType);
  auto c0 = arith::ConstantIndexOp::create(b, 0);
  qtensor::AllocOp::create(b, tensorType, c0.getResult());

  EXPECT_TRUE(verify(module).failed());
}

// AllocOp where static result type dim ≠ constant size must fail.
TEST_F(QTensorTest, AllocOpStaticTypeMismatchFailsVerification) {
  auto loc = UnknownLoc::get(context.get());
  auto module = ModuleOp::create(loc);
  ImplicitLocOpBuilder b(loc, context.get());
  b.setInsertionPointToStart(module.getBody());

  auto qubitType = qco::QubitType::get(context.get());
  auto tensorType = RankedTensorType::get({3}, qubitType);
  auto c2 = arith::ConstantIndexOp::create(b, 2);
  qtensor::AllocOp::create(b, tensorType, c2.getResult());

  EXPECT_TRUE(verify(module).failed());
}

// AllocOp with a dynamic result type but a constant size operand is valid.
TEST_F(QTensorTest, AllocOpDynamicTypeWithConstantSizeVerifies) {
  auto loc = UnknownLoc::get(context.get());
  auto module = ModuleOp::create(loc);
  ImplicitLocOpBuilder b(loc, context.get());
  b.setInsertionPointToStart(module.getBody());

  auto qubitType = qco::QubitType::get(context.get());
  auto tensorType = RankedTensorType::get({ShapedType::kDynamic}, qubitType);
  auto c3 = arith::ConstantIndexOp::create(b, 3);
  qtensor::AllocOp::create(b, tensorType, c3.getResult());

  EXPECT_TRUE(verify(module).succeeded());
}

// AllocOp with a static result type but a dynamic size fails verification.
TEST_F(QTensorTest, AllocOpStaticTypeWithDynamicSizeOperandFailsVerification) {
  auto loc = UnknownLoc::get(context.get());
  auto module = ModuleOp::create(loc);
  ImplicitLocOpBuilder b(loc, context.get());
  b.setInsertionPointToStart(module.getBody());

  // We need a block argument to act as a non-constant size
  // Create a func.func to hold the block argument
  auto funcType =
      FunctionType::get(context.get(), {IndexType::get(context.get())}, {});
  auto func = func::FuncOp::create(b, "test", funcType);
  auto* block = func.addEntryBlock();
  b.setInsertionPointToStart(block);

  auto qubitType = qco::QubitType::get(context.get());
  auto tensorType = RankedTensorType::get({3}, qubitType);
  auto size = block->getArgument(0);
  qtensor::AllocOp::create(b, tensorType, size);
  func::ReturnOp::create(b);

  EXPECT_TRUE(verify(module).failed());
}

// ============================================================================
// DeallocOp
// ============================================================================

// Explicit cleanup removes an unused allocation and its release.
TEST_F(QTensorTest, DeallocOpAllocDeallocPairIsRemoved) {
  auto canonicalized = buildAndCleanup([](QCOProgramBuilder& b) {
    b.qtensorAlloc(3);
    return SmallVector<Value>{};
  });
  ASSERT_TRUE(canonicalized);
  EXPECT_TRUE(verify(*canonicalized).succeeded());
  // Both AllocOp and DeallocOp should have been erased.
  EXPECT_EQ(countOps<qtensor::AllocOp>(*canonicalized), 0U);
  EXPECT_EQ(countOps<qtensor::DeallocOp>(*canonicalized), 0U);
}

// ============================================================================
// ExtractOp
// ============================================================================

// An extract at a negative constant index fails verification.
TEST_F(QTensorTest, ExtractOpNegativeIndexFailsVerification) {
  QCOProgramBuilder builder(context.get());
  builder.initialize();
  auto tensor = builder.qtensorAlloc(3);
  auto index = arith::ConstantIndexOp::create(builder, -1);
  ExtractOp::create(builder, tensor, index.getResult());
  auto module = builder.finalize();

  ASSERT_TRUE(module);
  EXPECT_TRUE(verify(*module).failed());
}

// An extract at an index equal to the tensor dimension fails verification.
TEST_F(QTensorTest, ExtractOpIndexAtDimFailsVerification) {
  QCOProgramBuilder builder(context.get());
  builder.initialize();
  auto tensor = builder.qtensorAlloc(3);
  auto index = arith::ConstantIndexOp::create(builder, 3);
  ExtractOp::create(builder, tensor, index.getResult());
  auto module = builder.finalize();

  ASSERT_TRUE(module);
  EXPECT_TRUE(verify(*module).failed());
}

// ============================================================================
// InsertOp
// ============================================================================

// An insert at a negative constant index fails verification.
TEST_F(QTensorTest, InsertOpNegativeIndexFailsVerification) {
  QCOProgramBuilder builder(context.get());
  builder.initialize();
  auto tensor0 = builder.qtensorAlloc(3);
  auto [tensor1, q0] = builder.qtensorExtract(tensor0, 0);
  auto index = arith::ConstantIndexOp::create(builder, -1);
  InsertOp::create(builder, q0, tensor1, index.getResult());
  auto module = builder.finalize();

  ASSERT_TRUE(module);
  EXPECT_TRUE(verify(*module).failed());
}

// An insert at an index equal to the destination dimension fails verification.
TEST_F(QTensorTest, InsertOpIndexAtDimFailsVerification) {
  QCOProgramBuilder builder(context.get());
  builder.initialize();
  auto tensor0 = builder.qtensorAlloc(3);
  auto [tensor1, q0] = builder.qtensorExtract(tensor0, 0);
  auto index = arith::ConstantIndexOp::create(builder, 3);
  InsertOp::create(builder, q0, tensor1, index.getResult());
  auto module = builder.finalize();

  ASSERT_TRUE(module);
  EXPECT_TRUE(verify(*module).failed());
}

TEST_F(QTensorTest, NestedRegisterAccessInsideModifierFailsVerification) {
  QCOProgramBuilder builder(context.get());
  builder.initialize();
  const auto tensor = builder.qtensorAlloc(1);
  const auto target = builder.allocQubit();
  const auto condition = builder.boolConstant(true);
  auto index = arith::ConstantIndexOp::create(builder, 0);

  auto inverse = qco::InvOp::create(builder, target, [&](Value argument) {
    return qco::IfOp::create(
               builder, condition, argument,
               [&](Value nestedArgument) {
                 auto extract =
                     ExtractOp::create(builder, tensor, index.getResult());
                 InsertOp::create(builder, extract.getResult(),
                                  extract.getOutTensor(), index.getResult());
                 return nestedArgument;
               })
        .getResult(0);
  });

  EXPECT_TRUE(verify(inverse).failed());
}

} // namespace

// ============================================================================
// Canonicalization
// ============================================================================

namespace {
enum class AdjacentIndexKind : std::uint8_t {
  EqualConstants,
  DifferentConstants,
  IdenticalDynamicValue,
  PotentiallyAliasingDynamicValues,
};
} // namespace

static OwningOpRef<ModuleOp>
buildAdjacentInsertExtractProgram(MLIRContext* context,
                                  const AdjacentIndexKind indexKind) {
  const auto loc = UnknownLoc::get(context);
  auto moduleOp = ModuleOp::create(loc);
  ImplicitLocOpBuilder b(loc, context);
  b.setInsertionPointToStart(moduleOp.getBody());

  const auto indexType = b.getIndexType();
  const auto functionType =
      b.getFunctionType({indexType, indexType}, TypeRange{});
  auto function = func::FuncOp::create(b, "test", functionType);
  auto* block = function.addEntryBlock();
  b.setInsertionPointToStart(block);

  Value insertIndex;
  Value extractIndex;
  if (indexKind == AdjacentIndexKind::EqualConstants ||
      indexKind == AdjacentIndexKind::DifferentConstants) {
    insertIndex = arith::ConstantIndexOp::create(b, 0);
    extractIndex = arith::ConstantIndexOp::create(
        b, indexKind == AdjacentIndexKind::EqualConstants ? 0 : 1);
  } else {
    insertIndex = block->getArgument(0);
    extractIndex = indexKind == AdjacentIndexKind::IdenticalDynamicValue
                       ? insertIndex
                       : block->getArgument(1);
  }

  auto size = arith::ConstantIndexOp::create(b, 2);
  const auto tensorType =
      RankedTensorType::get({2}, qco::QubitType::get(context));
  auto tensor = qtensor::AllocOp::create(b, tensorType, size.getResult());
  auto firstExtract = ExtractOp::create(b, tensor, insertIndex);
  auto h = qco::HOp::create(b, firstExtract.getResult());
  auto insert = InsertOp::create(b, h.getResult(), firstExtract.getOutTensor(),
                                 insertIndex);
  auto secondExtract = ExtractOp::create(b, insert, extractIndex);
  auto x = qco::XOp::create(b, secondExtract.getResult());
  auto finalTensor = InsertOp::create(
      b, x.getResult(), secondExtract.getOutTensor(), extractIndex);
  qtensor::DeallocOp::create(b, finalTensor);
  func::ReturnOp::create(b);

  return moduleOp;
}

static LogicalResult canonicalize(ModuleOp moduleOp) {
  PassManager manager(moduleOp.getContext());
  manager.addPass(createCanonicalizerPass());
  return manager.run(moduleOp);
}

static OwningOpRef<ModuleOp>
buildTwoQubitInsertChainProgram(MLIRContext* context,
                                const bool reverseInsertOrder) {
  QCOProgramBuilder builder(context);
  builder.initialize();

  Value q0 = nullptr;
  Value q1 = nullptr;

  auto tensor = builder.qtensorAlloc(2);
  std::tie(tensor, q0) = builder.qtensorExtract(tensor, 0);
  std::tie(tensor, q1) = builder.qtensorExtract(tensor, 1);

  if (reverseInsertOrder) {
    tensor = builder.qtensorInsert(q1, tensor, 1);
    tensor = builder.qtensorInsert(q0, tensor, 0);
  } else {
    tensor = builder.qtensorInsert(q0, tensor, 0);
    tensor = builder.qtensorInsert(q1, tensor, 1);
  }

  return builder.finalize();
}

static OwningOpRef<ModuleOp>
buildResetWithCommutingInsertProgram(MLIRContext* context,
                                     const bool withReset) {
  QCOProgramBuilder builder(context);
  builder.initialize();

  Value q0 = nullptr;
  Value q1 = nullptr;

  auto tensor = builder.qtensorAlloc(2);
  std::tie(tensor, q0) = builder.qtensorExtract(tensor, 0);
  tensor = builder.qtensorInsert(q0, tensor, 0);
  std::tie(tensor, q1) = builder.qtensorExtract(tensor, 1);
  if (withReset) {
    q1 = builder.reset(q1);
  }
  tensor = builder.qtensorInsert(q1, tensor, 1);

  return builder.finalize();
}

static OwningOpRef<ModuleOp>
buildResetWithSameIndexInsertProgram(MLIRContext* context,
                                     const bool withReset) {
  QCOProgramBuilder builder(context);
  builder.initialize();

  Value q0 = nullptr;
  Value q10 = nullptr;
  Value q11 = nullptr;

  auto tensor = builder.qtensorAlloc(2);
  std::tie(tensor, q0) = builder.qtensorExtract(tensor, 0);
  std::tie(tensor, q10) = builder.qtensorExtract(tensor, 1);
  q10 = builder.h(q10);
  tensor = builder.qtensorInsert(q10, tensor, 1);
  std::tie(tensor, q11) = builder.qtensorExtract(tensor, 1);
  if (withReset) {
    q11 = builder.reset(q11);
  }
  tensor = builder.qtensorInsert(q11, tensor, 1);
  tensor = builder.qtensorInsert(q0, tensor, 0);

  return builder.finalize();
}

namespace {

TEST_F(QTensorTest, AdjacentInsertExtractFoldsOnlyEqualIndices) {
  for (const auto& [name, indexKind, expectedCount] : {
           std::tuple{"equal constants", AdjacentIndexKind::EqualConstants, 1U},
           std::tuple{"different constants",
                      AdjacentIndexKind::DifferentConstants, 2U},
           std::tuple{"same dynamic value",
                      AdjacentIndexKind::IdenticalDynamicValue, 1U},
           std::tuple{"potential dynamic alias",
                      AdjacentIndexKind::PotentiallyAliasingDynamicValues, 2U},
       }) {
    SCOPED_TRACE(name);
    auto moduleOp = buildAdjacentInsertExtractProgram(context.get(), indexKind);
    ASSERT_TRUE(moduleOp);
    ASSERT_TRUE(succeeded(verify(*moduleOp)));
    ASSERT_TRUE(succeeded(qco::verifyLinearity(*moduleOp)));
    ASSERT_TRUE(succeeded(canonicalize(*moduleOp)));
    ASSERT_TRUE(succeeded(verify(*moduleOp)));
    EXPECT_TRUE(succeeded(qco::verifyLinearity(*moduleOp)));
    EXPECT_EQ(countOps<ExtractOp>(*moduleOp), expectedCount);
    EXPECT_EQ(countOps<InsertOp>(*moduleOp), expectedCount);
  }
}

TEST_F(QTensorTest, InsertChainCanonicalizationRemainsLocal) {
  auto program = buildTwoQubitInsertChainProgram(context.get(), false);
  ASSERT_TRUE(program);
  ASSERT_TRUE(verify(*program).succeeded());
  ASSERT_TRUE(succeeded(qco::verifyLinearity(*program)));
  EXPECT_TRUE(runQCOCleanupPipeline(program.get()).succeeded());
  ASSERT_TRUE(verify(*program).succeeded());
  ASSERT_TRUE(succeeded(qco::verifyLinearity(*program)));

  auto reference = buildTwoQubitInsertChainProgram(context.get(), true);
  ASSERT_TRUE(reference);
  ASSERT_TRUE(verify(*reference).succeeded());
  ASSERT_TRUE(succeeded(qco::verifyLinearity(*reference)));
  EXPECT_TRUE(runQCOCleanupPipeline(reference.get()).succeeded());
  ASSERT_TRUE(verify(*reference).succeeded());
  ASSERT_TRUE(succeeded(qco::verifyLinearity(*reference)));

  EXPECT_EQ(countOps<InsertOp>(*program), 2U);
  EXPECT_EQ(countOps<InsertOp>(*reference), 0U);
}

TEST_F(QTensorTest, ResetAfterExtractThroughCommutingInsertIsEliminated) {
  auto program = buildResetWithCommutingInsertProgram(context.get(), true);
  ASSERT_TRUE(program);
  EXPECT_TRUE(verify(*program).succeeded());
  EXPECT_TRUE(runQCOCleanupPipeline(program.get()).succeeded());
  EXPECT_TRUE(verify(*program).succeeded());

  auto reference = buildResetWithCommutingInsertProgram(context.get(), false);
  ASSERT_TRUE(reference);
  EXPECT_TRUE(verify(*reference).succeeded());
  EXPECT_TRUE(runQCOCleanupPipeline(reference.get()).succeeded());
  EXPECT_TRUE(verify(*reference).succeeded());

  EXPECT_TRUE(
      areModulesEquivalentWithPermutations(program.get(), reference.get()));
}

TEST_F(QTensorTest, ResetsOnFreshSlotsAreRemovedAcrossAWideTensor) {
  QCOProgramBuilder builder(context.get());
  builder.initialize();
  auto tensor = builder.qtensorAlloc(1024);
  for (int64_t index = 0; index < 1024; ++index) {
    Value qubit;
    std::tie(tensor, qubit) = builder.qtensorExtract(tensor, index);
    qubit = builder.reset(qubit);
    qubit = builder.h(qubit);
    tensor = builder.qtensorInsert(qubit, tensor, index);
  }
  auto program = builder.finalize();
  ASSERT_TRUE(program);
  ASSERT_TRUE(succeeded(verify(*program)));
  ASSERT_TRUE(succeeded(qco::verifyLinearity(*program)));
  ASSERT_TRUE(succeeded(canonicalize(*program)));
  EXPECT_EQ(countOps<qco::ResetOp>(*program), 0U);
  EXPECT_EQ(countOps<qco::HOp>(*program), 1024U);
  EXPECT_TRUE(succeeded(verify(*program)));
  EXPECT_TRUE(succeeded(qco::verifyLinearity(*program)));
}

TEST_F(QTensorTest, ResetsOnUsedSlotsSurviveAcrossAWideTensor) {
  QCOProgramBuilder builder(context.get());
  builder.initialize();
  auto tensor = builder.qtensorAlloc(128);
  for (int phase = 0; phase < 2; ++phase) {
    for (int64_t index = 0; index < 128; ++index) {
      Value qubit;
      std::tie(tensor, qubit) = builder.qtensorExtract(tensor, index);
      if (phase == 1) {
        qubit = builder.reset(qubit);
      }
      qubit = builder.h(qubit);
      tensor = builder.qtensorInsert(qubit, tensor, index);
    }
  }
  auto program = builder.finalize();
  ASSERT_TRUE(succeeded(verify(*program)));
  ASSERT_TRUE(succeeded(qco::verifyLinearity(*program)));
  ASSERT_TRUE(succeeded(canonicalize(*program)));
  EXPECT_EQ(countOps<qco::ResetOp>(*program), 128U);
  EXPECT_EQ(countOps<qco::HOp>(*program), 256U);
  EXPECT_TRUE(succeeded(verify(*program)));
  EXPECT_TRUE(succeeded(qco::verifyLinearity(*program)));
}

TEST_F(QTensorTest, SplitJoinRejectsInvalidLengthsAndCuts) {
  ImplicitLocOpBuilder b(UnknownLoc::get(context.get()), context.get());
  OwningOpRef<ModuleOp> module = ModuleOp::create(b.getLoc());
  b.setInsertionPointToStart(module->getBody());
  auto two = arith::ConstantIndexOp::create(b, 2);
  auto three = arith::ConstantIndexOp::create(b, 3);
  auto pair = RankedTensorType::get({2}, qco::QubitType::get(context.get()));
  auto reg = qtensor::AllocOp::create(b, pair, two.getResult());
  EXPECT_TRUE(failed(SplitOp::create(b, reg, three).verify()));
  EXPECT_TRUE(failed(SplitOp::create(b, pair, pair, reg, two).verify()));
  EXPECT_TRUE(failed(JoinOp::create(b, pair, reg, reg).verify()));
}

TEST_F(QTensorTest, SplitJoinPreservesBorrowedRegisterWithDynamicCut) {
  QCOProgramBuilder builder(context.get());
  builder.initialize();
  auto type = RankedTensorType::get({4}, qco::QubitType::get(context.get()));
  auto helper = builder.createFunction(
      "mark", TypeRange{builder.getIndexType(), type}, [&](ValueRange args) {
        auto [left, right] = builder.qtensorSplit(args[1], args[0]);
        auto [rest, q] = builder.qtensorExtract(right, 0);
        auto updated = builder.qtensorInsert(builder.x(q), rest, 0);
        return SmallVector<Value>{builder.qtensorJoin(left, updated)};
      });
  auto program = builder.finalize();
  ASSERT_TRUE(program);
  EXPECT_EQ(helper.getResultTypes().front(), type);
  ASSERT_TRUE(succeeded(qco::verifyLinearity(*program)));
  ASSERT_TRUE(succeeded(canonicalize(*program)));
  EXPECT_EQ(countOps<SplitOp>(*program), 0U);
  EXPECT_EQ(countOps<JoinOp>(*program), 0U);
}

TEST_F(QTensorTest, ChecksLifetimeAcrossManyFlatSplits) {
  QCOProgramBuilder builder(context.get());
  builder.initialize();
  constexpr int64_t width = 96;
  auto root = builder.qtensorAlloc(width);
  auto suffix = root;
  for (int64_t slot = 1; slot < width; ++slot) {
    auto [head, tail] = builder.qtensorSplit(suffix, 1);
    builder.qtensorDealloc(head);
    suffix = tail;
  }
  builder.qtensorDealloc(suffix);
  auto program = builder.finalize();
  ASSERT_TRUE(program);
  ASSERT_TRUE(succeeded(verify(*program)));
  ASSERT_TRUE(succeeded(qco::verifyLinearity(*program)));
  qco::TensorLifetimeAnalysis lifetimes;
  EXPECT_TRUE(lifetimes.isComplete(root));
}

TEST_F(QTensorTest, RejoinsUpdatedSlicesWithoutMovingWires) {
  QCOProgramBuilder builder(context.get());
  builder.initialize();
  auto [left, right] = builder.qtensorSplit(builder.qtensorAlloc(5), 2);
  EXPECT_EQ(cast<RankedTensorType>(left.getType()).getDimSize(0), 2);
  EXPECT_EQ(cast<RankedTensorType>(right.getType()).getDimSize(0), 3);
  auto [suffix, target] = builder.qtensorExtract(right, 1);
  auto [prefix, control] = builder.qtensorExtract(left, 0);
  auto [c, t] = builder.cx(control, target);
  auto front = builder.qtensorInsert(c, prefix, 0);
  auto back = builder.qtensorInsert(t, suffix, 1);
  builder.qtensorDealloc(builder.qtensorJoin(front, back));
  auto program = builder.finalize();
  ASSERT_TRUE(program);
  ASSERT_TRUE(succeeded(canonicalize(*program)));
  ASSERT_TRUE(succeeded(qco::verifyLinearity(*program)));
  EXPECT_EQ(countOps<SplitOp>(*program), 0U);
  EXPECT_EQ(countOps<JoinOp>(*program), 0U);
  SmallVector<int64_t> slots;
  program->walk([&](ExtractOp op) {
    slots.push_back(
        cast<arith::ConstantIndexOp>(op.getIndex().getDefiningOp()).value());
  });
  EXPECT_EQ(slots, (SmallVector<int64_t>{3, 0}));
}

TEST_F(QTensorTest, FreshSlotResetFoldingStopsAtUnknownIndices) {
  constexpr auto source = R"mlir(module {
    func.func @test(%index: index) {
      %size = arith.constant 4 : index
      %zero = arith.constant 0 : index
      %two = arith.constant 2 : index
      %tensor = qtensor.alloc(%size) : tensor<4x!qco.qubit>
      %t0, %q0 = qtensor.extract %tensor[%zero] : tensor<4x!qco.qubit>
      %r0 = qco.reset %q0 : !qco.qubit
      %h0 = qco.h %r0 : !qco.qubit
      %t1 = qtensor.insert %h0 into %t0[%zero] : tensor<4x!qco.qubit>
      %t2, %q1 = qtensor.extract %t1[%index] : tensor<4x!qco.qubit>
      %h1 = qco.h %q1 : !qco.qubit
      %t3 = qtensor.insert %h1 into %t2[%index] : tensor<4x!qco.qubit>
      %t4, %q2 = qtensor.extract %t3[%two] : tensor<4x!qco.qubit>
      %r2 = qco.reset %q2 : !qco.qubit
      %t5 = qtensor.insert %r2 into %t4[%two] : tensor<4x!qco.qubit>
      qtensor.dealloc %t5 : tensor<4x!qco.qubit>
      return
    }
  })mlir";
  auto program = parseSourceString<ModuleOp>(source, context.get());
  ASSERT_TRUE(program);
  ASSERT_TRUE(succeeded(verify(*program)));
  ASSERT_TRUE(succeeded(qco::verifyLinearity(*program)));
  ASSERT_TRUE(succeeded(canonicalize(*program)));
  EXPECT_EQ(countOps<qco::ResetOp>(*program), 1U);
  EXPECT_TRUE(succeeded(verify(*program)));
  EXPECT_TRUE(succeeded(qco::verifyLinearity(*program)));
}

TEST_F(QTensorTest, ResetAfterExtractThroughSameIndexInsertIsNotEliminated) {
  auto program = buildResetWithSameIndexInsertProgram(context.get(), true);
  ASSERT_TRUE(program);
  EXPECT_TRUE(verify(*program).succeeded());
  EXPECT_TRUE(runQCOCleanupPipeline(program.get()).succeeded());
  EXPECT_TRUE(verify(*program).succeeded());

  auto reference = buildResetWithSameIndexInsertProgram(context.get(), false);
  ASSERT_TRUE(reference);
  EXPECT_TRUE(verify(*reference).succeeded());
  EXPECT_TRUE(runQCOCleanupPipeline(reference.get()).succeeded());
  EXPECT_TRUE(verify(*reference).succeeded());

  EXPECT_FALSE(
      areModulesEquivalentWithPermutations(program.get(), reference.get()));
}

// Qubit tensors that do not descend from an allocation are compared
// through the regular SSA mapping.
//
// A tensor arriving as a function argument has no equivalence group, and the
// threaded tensor an extraction hands back is only covered once it is mapped
// explicitly. Both used to abort inside the comparison instead of reporting a
// result.
//
// The two equivalent programs are written differently and converge under the
// cleanup pipeline, so the comparison is reached from distinct sources. Note
// that it cannot be reached from distinct *results*: the permutation matching
// is keyed off the equivalence groups seeded by `qtensor.alloc`, which a
// function argument never joins, so on this path the comparison is structural.
// The negative cases below pin down how little it takes to break it.
TEST_F(QTensorTest, ComparesQubitTensorsThatDoNotDescendFromAnAllocation) {
  const auto parse = [&](const char* body) {
    const std::string source = std::string(R"mlir(
func.func @f(%t: tensor<2x!qco.qubit>) -> tensor<2x!qco.qubit> {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
)mlir") + body + R"mlir(
}
)mlir";
    auto module = parseSourceString<ModuleOp>(source, context.get());
    if (module && runQCOCleanupPipeline(module.get()).failed()) {
      return OwningOpRef<ModuleOp>{};
    }
    return module;
  };

  // Takes element 0 out, applies a gate, and puts it back.
  auto program = parse(R"mlir(
  %out, %q = qtensor.extract %t[%c0] : tensor<2x!qco.qubit>
  %g = qco.h %q : !qco.qubit
  %r = qtensor.insert %g into %out[%c0] : tensor<2x!qco.qubit>
  return %r : tensor<2x!qco.qubit>)mlir");

  // The same, preceded by a round-trip on element 1 that folds away.
  auto reference = parse(R"mlir(
  %spare, %idle = qtensor.extract %t[%c1] : tensor<2x!qco.qubit>
  %restored = qtensor.insert %idle into %spare[%c1] : tensor<2x!qco.qubit>
  %out, %q = qtensor.extract %restored[%c0] : tensor<2x!qco.qubit>
  %g = qco.h %q : !qco.qubit
  %r = qtensor.insert %g into %out[%c0] : tensor<2x!qco.qubit>
  return %r : tensor<2x!qco.qubit>)mlir");

  // A different gate on the same element.
  auto otherGate = parse(R"mlir(
  %out, %q = qtensor.extract %t[%c0] : tensor<2x!qco.qubit>
  %g = qco.x %q : !qco.qubit
  %r = qtensor.insert %g into %out[%c0] : tensor<2x!qco.qubit>
  return %r : tensor<2x!qco.qubit>)mlir");

  // The same gate on the other element.
  auto otherElement = parse(R"mlir(
  %out, %q = qtensor.extract %t[%c1] : tensor<2x!qco.qubit>
  %g = qco.h %q : !qco.qubit
  %r = qtensor.insert %g into %out[%c1] : tensor<2x!qco.qubit>
  return %r : tensor<2x!qco.qubit>)mlir");

  ASSERT_TRUE(program);
  ASSERT_TRUE(reference);
  ASSERT_TRUE(otherGate);
  ASSERT_TRUE(otherElement);

  EXPECT_TRUE(
      areModulesEquivalentWithPermutations(program.get(), reference.get()));
  EXPECT_FALSE(
      areModulesEquivalentWithPermutations(program.get(), otherGate.get()));
  EXPECT_FALSE(
      areModulesEquivalentWithPermutations(program.get(), otherElement.get()));
}

// A tracked tensor is never matched against an untracked one.
//
// Only tensors descending from a `qtensor.alloc` join an equivalence group.
// The `rhs` guard is what stops a tracked left-hand tensor from being compared
// against a right-hand one that has no group, which would look the group up on
// a missing key. It is only reachable once the left-hand side is tracked, so
// it needs a case where the two sides disagree about that.
TEST_F(QTensorTest, DoesNotMatchATrackedTensorAgainstAnUntrackedOne) {
  const auto parse = [&](const char* worked, const char* released) {
    const std::string source = std::string(R"mlir(
func.func @f(%arg: tensor<2x!qco.qubit>) -> tensor<2x!qco.qubit> {
  %c0 = arith.constant 0 : index
  %c2 = arith.constant 2 : index
  %own = qtensor.alloc(%c2) : tensor<2x!qco.qubit>
  %out, %q = qtensor.extract %)mlir") +
                               worked + R"mlir([%c0] : tensor<2x!qco.qubit>
  %g = qco.h %q : !qco.qubit
  %back = qtensor.insert %g into %out[%c0] : tensor<2x!qco.qubit>
  qtensor.dealloc %)mlir" + released +
                               R"mlir( : tensor<2x!qco.qubit>
  return %back : tensor<2x!qco.qubit>
}
)mlir";
    return parseSourceString<ModuleOp>(source, context.get());
  };

  // The same shape either way, with the two tensors swapping roles. The one
  // that is worked on descends from the allocation in the first module and is
  // the function argument in the second, so it is tracked in one and not in
  // the other.
  auto allocated = parse("own", "arg");
  auto argument = parse("arg", "own");
  ASSERT_TRUE(allocated);
  ASSERT_TRUE(argument);

  EXPECT_FALSE(
      areModulesEquivalentWithPermutations(allocated.get(), argument.get()));
  EXPECT_FALSE(
      areModulesEquivalentWithPermutations(argument.get(), allocated.get()));
}

// ============================================================================
// Integration
// ============================================================================

struct QTensorIntegrationTestCase {
  std::string name;
  ::mqt::test::NamedMLIRBuilder<QCOProgramBuilder> programBuilder;
  ::mqt::test::NamedMLIRBuilder<QCOProgramBuilder> referenceBuilder;
};

class QTensorIntegrationTest
    : public testing::TestWithParam<QTensorIntegrationTestCase> {
protected:
  std::unique_ptr<MLIRContext> context;

  QTensorIntegrationTest() {
    DialectRegistry registry;
    registry.insert<QCODialect, arith::ArithDialect, func::FuncDialect,
                    memref::MemRefDialect, QTensorDialect>();
    context = std::make_unique<MLIRContext>();
    context->appendDialectRegistry(registry);
    context->loadAllAvailableDialects();
  }
};

TEST_P(QTensorIntegrationTest, ProgramEquivalence) {
  SCOPED_TRACE(GetParam().name);
  const auto& [_, programBuilder, referenceBuilder] = GetParam();
  const auto name = " (" + GetParam().name + ")";
  ::mqt::test::DeferredPrinter printer;

  auto program = ::mqt::test::buildMLIRProgram(context.get(), programBuilder);
  ASSERT_TRUE(program);
  printer.record(program.get(), "Original QTensor IR" + name);
  EXPECT_TRUE(verify(*program).succeeded());

  EXPECT_TRUE(runQCOCleanupPipeline(program.get()).succeeded());
  printer.record(program.get(), "Canonicalized QTensor IR" + name);
  EXPECT_TRUE(verify(*program).succeeded());

  auto reference =
      ::mqt::test::buildMLIRProgram(context.get(), referenceBuilder);
  ASSERT_TRUE(reference);
  printer.record(reference.get(), "Reference QTensor IR" + name);
  EXPECT_TRUE(verify(*reference).succeeded());

  EXPECT_TRUE(runQCOCleanupPipeline(reference.get()).succeeded());
  printer.record(reference.get(), "Canonicalized Reference QTensor IR" + name);
  EXPECT_TRUE(verify(*reference).succeeded());

  EXPECT_TRUE(
      areModulesEquivalentWithPermutations(program.get(), reference.get()));
}

/// @name QTensor/QTensor.cpp (relocated from QCO test suite)
/// @{
INSTANTIATE_TEST_SUITE_P(
    QTensorOpsTest, QTensorIntegrationTest,
    testing::Values(
        QTensorIntegrationTestCase{"QTensorAllocDealloc",
                                   MQT_NAMED_BUILDER(qtensorDealloc),
                                   MQT_NAMED_BUILDER(qtensorAlloc)},
        QTensorIntegrationTestCase{
            "QTensorExtractInsertSameIndex",
            MQT_NAMED_BUILDER(qtensorExtractInsertSameIndex),
            MQT_NAMED_BUILDER(qtensorAlloc)},
        QTensorIntegrationTestCase{
            "QTensorInsertExtractSameIndex",
            MQT_NAMED_BUILDER(qtensorInsertExtractSameIndex),
            MQT_NAMED_BUILDER(qtensorInsert)},
        QTensorIntegrationTestCase{"QTensorAlternativeInsertChain",
                                   MQT_NAMED_BUILDER(qtensorAlternativeChain),
                                   MQT_NAMED_BUILDER(qtensorChain)}));
/// @}

} // namespace
