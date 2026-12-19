/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "mqt/Dialect/QCO/Builder/QCOProgramBuilder.h"
#include "mqt/Dialect/QCO/IR/QCODialect.h"
#include "mqt/Dialect/QCO/IR/QCOInterfaces.h"
#include "mqt/Dialect/QCO/IR/QCOOps.h"
#include "mqt/Dialect/QCO/Utils/LinearityUtils.h"
#include "mqt/Dialect/QCO/Utils/WireIterator.h"

#include "gtest/gtest.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/IR/Value.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Support/LLVM.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"

#include <cstddef>
#include <cstdint>
#include <iterator>
#include <memory>
#include <tuple>
#include <utility>

using namespace mlir;
using namespace mlir::qco;

namespace {
class WireIteratorFixture : public testing::Test {
protected:
  void SetUp() override {
    DialectRegistry registry;
    registry.insert<qco::QCODialect, scf::SCFDialect, arith::ArithDialect,
                    func::FuncDialect>();

    context = std::make_unique<MLIRContext>();
    context->appendDialectRegistry(registry);
    context->loadAllAvailableDialects();
  }

  std::unique_ptr<MLIRContext> context;

  [[nodiscard]] OwningOpRef<ModuleOp> parseModule(StringRef source) const {
    return parseSourceString<ModuleOp>(source, context.get());
  }

  template <typename OpT> [[nodiscard]] static OpT findOp(Operation* root) {
    OpT found;
    root->walk([&](OpT op) {
      if (!found) {
        found = op;
      }
    });
    return found;
  }
};

struct Chain {
  SmallVector<Value> values;
  SmallVector<Operation*> ops;
};
} // namespace

static Chain getChain(Value q, std::ptrdiff_t n = 1) {
  Chain chain;
  for (WireIterator it(q); it != std::default_sentinel; std::advance(it, n)) {
    chain.values.emplace_back(it.qubit());
    chain.ops.emplace_back(it.operation());
  }
  return chain;
}

TEST_F(WireIteratorFixture, TraversalRespectsStraightLineSemantics) {
  QCOProgramBuilder builder(context.get());
  builder.initialize();

  const auto q00 = builder.allocQubit();
  const auto q10 = builder.allocQubit();
  const auto q01 = builder.h(q00);
  const auto [q02, q11] = builder.cx(q01, q10);
  const auto [q03, c0] = builder.measure(q02);
  const auto [q12, c1] = builder.measure(q11);
  builder.sink(q03);
  builder.sink(q12);
  [[maybe_unused]] auto moduleOp = builder.finalize(c0);

  const auto fwChain0 = getChain(q00);
  const auto fwChain1 = getChain(q10);

  ASSERT_EQ(fwChain0.values, (SmallVector<Value>{q00, q01, q02, q03, q03}));
  ASSERT_EQ(fwChain0.ops, (SmallVector{q00.getDefiningOp(), q01.getDefiningOp(),
                                       q02.getDefiningOp(), q03.getDefiningOp(),
                                       *(q03.user_begin())}));

  ASSERT_EQ(fwChain1.values, (SmallVector<Value>{q10, q11, q12, q12}));
  ASSERT_EQ(fwChain1.ops,
            (SmallVector{q10.getDefiningOp(), q11.getDefiningOp(),
                         q12.getDefiningOp(), *(q12.user_begin())}));

  const auto bwChain0 = getChain(q03, -1);
  const auto bwChain1 = getChain(q12, -1);

  ASSERT_EQ(bwChain0.values, (SmallVector<Value>{q03, q02, q01, q00}));
  ASSERT_EQ(bwChain0.ops,
            (SmallVector{q03.getDefiningOp(), q02.getDefiningOp(),
                         q01.getDefiningOp(), q00.getDefiningOp()}));

  ASSERT_EQ(bwChain1.values, (SmallVector<Value>{q12, q11, q10}));
  ASSERT_EQ(bwChain1.ops, (SmallVector{q12.getDefiningOp(), q11.getDefiningOp(),
                                       q10.getDefiningOp()}));
}

TEST_F(WireIteratorFixture, TraversalVisitsSourcesAndSinks) {
  QCOProgramBuilder builder(context.get());
  builder.initialize();

  const auto q0 = builder.staticQubit(0);
  builder.sink(q0);
  [[maybe_unused]] auto moduleOp = builder.finalize();

  WireIterator it(q0);
  ASSERT_EQ(it.qubit(), q0);
  ASSERT_EQ(it.operation(), q0.getDefiningOp());
  ASSERT_TRUE(isa<StaticOp>(it.operation()));
  ++it;
  ASSERT_EQ(it.qubit(), q0);
  ASSERT_EQ(it.operation(), *(q0.value.user_begin()));
  ASSERT_TRUE(isa<SinkOp>(it.operation()));
  ++it;
  ASSERT_EQ(it, std::default_sentinel);
  --it;
  ASSERT_EQ(it.qubit(), q0);
  ASSERT_EQ(it.operation(), *(q0.value.user_begin()));
  ASSERT_TRUE(isa<SinkOp>(it.operation()));
  --it;
  ASSERT_EQ(it.qubit(), q0);
  ASSERT_EQ(it.operation(), q0.getDefiningOp());
  ASSERT_TRUE(isa<StaticOp>(it.operation()));
  --it;
  ASSERT_EQ(it, std::default_sentinel);
}

TEST_F(WireIteratorFixture, TraversalRespectsNestedBoundaries) {
  QCOProgramBuilder builder(context.get());
  builder.initialize();

  Value inLoop = nullptr;

  const auto q0 = builder.allocQubit();
  const auto q1 = builder.scfFor(1, 4, 1, {q0}, [&](Value, ValueRange args) {
    inLoop = builder.x(args[0]);
    return SmallVector<Value>{inLoop};
  })[0];
  builder.sink(q1);

  [[maybe_unused]] auto moduleOp = builder.finalize();

  WireIterator it(inLoop);
  ASSERT_EQ(it.qubit(), inLoop);
  ASSERT_EQ(it.operation(), inLoop.getDefiningOp());
  ++it;
  ASSERT_EQ(it.qubit(), inLoop);
  ASSERT_EQ(it.operation(), *(inLoop.user_begin()));
  ASSERT_TRUE(isa<scf::YieldOp>(it.operation()));
  ++it;
  ASSERT_EQ(it, std::default_sentinel);
  --it;
  ASSERT_EQ(it.qubit(), inLoop);
  ASSERT_EQ(it.operation(), *(inLoop.user_begin()));
  ASSERT_TRUE(isa<scf::YieldOp>(it.operation()));
  --it;
  ASSERT_EQ(it.qubit(), inLoop);
  ASSERT_EQ(it.operation(), inLoop.getDefiningOp());
  --it;
  ASSERT_TRUE(isa<BlockArgument>(it.qubit()));
  ASSERT_EQ(it.operation(), nullptr);
  --it;
  ASSERT_EQ(it, std::default_sentinel);
}

TEST_F(WireIteratorFixture, FailOnSentinelAccess) {
  QCOProgramBuilder builder(context.get());
  builder.initialize();

  const auto q0 = builder.staticQubit(0);
  builder.sink(q0);
  [[maybe_unused]] auto moduleOp = builder.finalize();

  WireIterator it(q0);
  --it;
  ASSERT_EQ(it, std::default_sentinel);
  ASSERT_DEATH(std::ignore = it.qubit(), "Trying to access qubit of sentinel!");
  ASSERT_DEATH(std::ignore = it.operation(),
               "Trying to access operation of sentinel!");
}

TEST_F(WireIteratorFixture, TraversalRespectsStructuredSemantics) {
  QCOProgramBuilder builder(context.get());
  builder.initialize();

  constexpr auto identity = [](ValueRange args) {
    return SmallVector<Value>(args);
  };

  const auto [tensor0, qubits] = builder.allocQubitRegister(2);
  const auto q00 = qubits[0];
  const auto q10 = qubits[1];
  const auto q01 = builder.h(q00);

  const auto forOut =
      builder.scfFor(1, 4, 1, {q01, q10},
                     [&](Value, ValueRange args) { return identity(args); });
  const auto q02 = forOut[0];
  const auto q11 = forOut[1];

  const auto ifOut = builder.qcoIf(true, {q02, q11}, identity, identity);
  const auto q03 = ifOut[0];
  const auto q12 = ifOut[1];

  const auto whileOut = builder.scfWhile(
      {q03, q12},
      [&](ValueRange args) {
        const auto b = builder.boolConstant(true);
        builder.scfCondition(b, args);
        return SmallVector<Value>(args);
      },
      identity);
  const auto q04 = whileOut[0];
  const auto q13 = whileOut[1];

  const auto switchOut = builder.qcoIndexSwitch(
      0, {q04, q13}, SmallVector<int64_t>{0}, {identity}, identity);
  const auto q05 = switchOut[0];
  const auto q14 = switchOut[1];

  const auto q15 = builder.x(q14);
  const auto tensor1 = builder.qtensorInsert(q05, tensor0, 0);
  const auto tensor2 = builder.qtensorInsert(q15, tensor1, 1);
  builder.qtensorDealloc(tensor2);

  [[maybe_unused]] auto moduleOp = builder.finalize();

  const auto fwChain0 = getChain(q00);
  const auto fwChain1 = getChain(q10);

  ASSERT_EQ(fwChain0.values,
            (SmallVector<Value>{q00, q01, q02, q03, q04, q05, q05}));
  ASSERT_EQ(fwChain0.ops, (SmallVector{q00.getDefiningOp(), q01.getDefiningOp(),
                                       q02.getDefiningOp(), q03.getDefiningOp(),
                                       q04.getDefiningOp(), q05.getDefiningOp(),
                                       *(q05.user_begin())}));

  ASSERT_EQ(fwChain1.values,
            (SmallVector<Value>{q10, q11, q12, q13, q14, q15, q15}));
  ASSERT_EQ(fwChain1.ops, (SmallVector{q10.getDefiningOp(), q11.getDefiningOp(),
                                       q12.getDefiningOp(), q13.getDefiningOp(),
                                       q14.getDefiningOp(), q15.getDefiningOp(),
                                       *(q15.user_begin())}));

  const auto bwChain0 = getChain(q05, -1);
  const auto bwChain1 = getChain(q15, -1);

  ASSERT_EQ(bwChain0.values,
            (SmallVector<Value>{q05, q04, q03, q02, q01, q00}));
  ASSERT_EQ(bwChain0.ops,
            (SmallVector{q05.getDefiningOp(), q04.getDefiningOp(),
                         q03.getDefiningOp(), q02.getDefiningOp(),
                         q01.getDefiningOp(), q00.getDefiningOp()}));

  ASSERT_EQ(bwChain1.values,
            (SmallVector<Value>{q15, q14, q13, q12, q11, q10}));
  ASSERT_EQ(bwChain1.ops,
            (SmallVector{q15.getDefiningOp(), q14.getDefiningOp(),
                         q13.getDefiningOp(), q12.getDefiningOp(),
                         q11.getDefiningOp(), q10.getDefiningOp()}));
}

TEST_F(WireIteratorFixture, PreservesUnitaryAndNonunitaryWireCorrespondence) {
  auto moduleOp = parseModule(R"mlir(
    module {
      func.func @test(%condition: i1, %index: index,
                      %q0: !qco.qubit, %q1: !qco.qubit,
                      %register: tensor<2x!qco.qubit>)
          -> (i1, !qco.qubit, !qco.qubit, tensor<2x!qco.qubit>) {
        %a, %b = qco.swap %q0, %q1 : !qco.qubit, !qco.qubit
        %c, %bit = qco.measure %a : !qco.qubit
        %d = qco.reset %c : !qco.qubit
        %selected:4 = qco.if %condition
            args(%x = %d, %y = %b, %r = %register)
            -> (i1, !qco.qubit, !qco.qubit, tensor<2x!qco.qubit>) {
          qco.yield %bit, %x, %y, %r
              : i1, !qco.qubit, !qco.qubit, tensor<2x!qco.qubit>
        } else args(%x = %d, %y = %b, %r = %register) {
          qco.yield %condition, %x, %y, %r
              : i1, !qco.qubit, !qco.qubit, tensor<2x!qco.qubit>
        }
        %out:4 = qco.index_switch %index
            -> (i1, !qco.qubit, !qco.qubit, tensor<2x!qco.qubit>)
        case 0 args(%x = %selected#1, %y = %selected#2, %r = %selected#3) {
          qco.yield %selected#0, %x, %y, %r
              : i1, !qco.qubit, !qco.qubit, tensor<2x!qco.qubit>
        }
        default args(%x = %selected#1, %y = %selected#2, %r = %selected#3) {
          qco.yield %condition, %x, %y, %r
              : i1, !qco.qubit, !qco.qubit, tensor<2x!qco.qubit>
        }
        return %out#0, %out#1, %out#2, %out#3
            : i1, !qco.qubit, !qco.qubit, tensor<2x!qco.qubit>
      }
    }
  )mlir");
  ASSERT_TRUE(moduleOp);
  ASSERT_TRUE(succeeded(qco::verifyLinearity(*moduleOp)));

  auto function = moduleOp->lookupSymbol<func::FuncOp>("test");
  for (auto& operation : function.getBody().front().without_terminator()) {
    auto wires = dyn_cast<qco::WireOpInterface>(&operation);
    ASSERT_TRUE(wires);
    ASSERT_EQ(wires.getInputQubits().size(), wires.getOutputQubits().size());
    for (auto [index, input] : llvm::enumerate(wires.getInputQubits())) {
      auto output = wires.getOutputQubit(index);
      EXPECT_EQ(wires.getInputQubit(index), input);
      EXPECT_EQ(wires.getOutputForInput(input), output);
      EXPECT_EQ(wires.getInputForOutput(output), input);
    }
    for (auto value : operation.getOperands()) {
      if (value.getType().isIntOrIndex()) {
        EXPECT_FALSE(wires.getOutputForInput(value));
      }
    }
    for (auto value : operation.getResults()) {
      if (value.getType().isIntOrIndex()) {
        EXPECT_FALSE(wires.getInputForOutput(value));
      }
    }
    EXPECT_EQ(isa<qco::UnitaryOpInterface>(&operation),
              isa<qco::SWAPOp>(&operation));
  }

  auto swap = *function.getOps<qco::SWAPOp>().begin();
  auto unitary = cast<qco::UnitaryOpInterface>(swap.getOperation());
  EXPECT_EQ(unitary.getInputQubit(0), function.getArgument(2));
  EXPECT_EQ(unitary.getInputForOutput(unitary.getOutputQubit(1)),
            function.getArgument(3));

  auto measure = *function.getOps<qco::MeasureOp>().begin();
  auto conditional = *function.getOps<qco::IfOp>().begin();

  auto reset = *function.getOps<qco::ResetOp>().begin();
  auto indexSwitch = *function.getOps<qco::IndexSwitchOp>().begin();
  for (auto chain : {
           SmallVector<Value>{
               function.getArgument(2),
               swap.getOutputQubit(0),
               measure.getQubitOut(),
               reset.getQubitOut(),
               conditional.getOutputQubit(0),
               indexSwitch.getOutputQubit(0),
           },
           SmallVector<Value>{
               function.getArgument(3),
               swap.getOutputQubit(1),
               conditional.getOutputQubit(1),
               indexSwitch.getOutputQubit(1),
           },
       }) {
    EXPECT_EQ(getChain(chain.back(), -1).values,
              llvm::to_vector(llvm::reverse(chain)));
    chain.push_back(chain.back());
    EXPECT_EQ(getChain(chain.front()).values, chain);
  }
}

TEST_F(WireIteratorFixture, TraversalTerminatesAtFunctionReturn) {
  auto moduleOp = parseModule(R"mlir(module {
    func.func @helper(%qubit: !qco.qubit) -> !qco.qubit {
      %source = qco.x %qubit : !qco.qubit
      %output = qco.h %source : !qco.qubit
      return %output : !qco.qubit
    }
  })mlir");
  ASSERT_TRUE(moduleOp);
  auto source = findOp<XOp>(*moduleOp).getResult();
  auto output = findOp<HOp>(*moduleOp).getResult();

  qco::WireIterator it(source);
  ASSERT_EQ(it.operation(), source.getDefiningOp());
  ASSERT_EQ(it.qubit(), source);

  ++it;
  ASSERT_EQ(it.operation(), output.getDefiningOp());
  ASSERT_EQ(it.qubit(), output);

  ++it;
  ASSERT_TRUE(isa<func::ReturnOp>(it.operation()));
  ASSERT_EQ(it.qubit(), output);

  ++it;
  ASSERT_EQ(it, std::default_sentinel);

  --it;
  ASSERT_TRUE(isa<func::ReturnOp>(it.operation()));
  ASSERT_EQ(it.qubit(), output);

  --it;
  ASSERT_EQ(it.operation(), output.getDefiningOp());
  ASSERT_EQ(it.qubit(), output);
}

TEST_F(WireIteratorFixture, TraversalTerminatesAtUnknownCarrier) {
  OpBuilder builder(context.get());
  const auto location = builder.getUnknownLoc();
  auto moduleOp = ModuleOp::create(location);
  builder.setInsertionPointToStart(moduleOp.getBody());
  auto function = func::FuncOp::create(builder, location, "main",
                                       builder.getFunctionType({}, {}));
  Block* body = function.addEntryBlock();
  builder.setInsertionPointToStart(body);

  auto source = qco::AllocOp::create(builder, location).getResult();
  auto carrier = UnrealizedConversionCastOp::create(
      builder, location, TypeRange{source.getType()}, ValueRange{source});
  auto carried = carrier.getResult(0);
  qco::SinkOp::create(builder, location, carried);
  func::ReturnOp::create(builder, location);

  qco::WireIterator forward(source);
  ++forward;
  EXPECT_EQ(forward.operation(), carrier.getOperation());
  ++forward;
  EXPECT_EQ(forward, std::default_sentinel);

  qco::WireIterator backward(carried);
  --backward;
  EXPECT_EQ(backward, std::default_sentinel);
}

TEST_F(WireIteratorFixture, UnitaryCallContinuesWire) {
  QCOProgramBuilder builder(context.get());
  builder.initialize();
  auto flip = builder.createUnitaryFunction(
      "flip",
      TypeRange{
          builder.getF64Type(),
          QubitType::get(context.get()),
          QubitType::get(context.get()),
      },
      [&](ValueRange arguments) {
        return SmallVector<Value>{
            builder.rx(arguments[0], arguments[1]),
            builder.x(arguments[2]),
        };
      });
  SmallVector<Value> inputs{builder.allocQubit(), builder.allocQubit()};
  auto outputs =
      builder.call(flip, {builder.floatConstant(0.5), inputs[0], inputs[1]});
  for (auto output : outputs) {
    builder.sink(output);
  }
  auto moduleOp = builder.finalize();
  ASSERT_TRUE(moduleOp);

  for (size_t i = 0; i < inputs.size(); ++i) {
    WireIterator iterator(inputs[i]);
    ++iterator;
    EXPECT_TRUE(isa<CallOp>(iterator.operation()));
    EXPECT_EQ(iterator.qubit(), outputs[i]);
    --iterator;
    EXPECT_EQ(iterator.qubit(), inputs[i]);
  }
}

TEST_F(WireIteratorFixture, GenericCallIsWireBoundary) {
  QCOProgramBuilder builder(context.get());
  builder.initialize();
  auto reset = builder.createFunction(
      "reset", TypeRange{QubitType::get(context.get())},
      [&](ValueRange arguments) {
        return SmallVector<Value>{builder.reset(arguments[0])};
      });
  Value input = builder.allocQubit();
  Value output = builder.call(reset, input).front();
  builder.sink(output);
  auto moduleOp = builder.finalize();
  ASSERT_TRUE(moduleOp);

  WireIterator forward(input);
  ++forward;
  EXPECT_TRUE(isa<func::CallOp>(forward.operation()));
  ++forward;
  EXPECT_EQ(forward, std::default_sentinel);

  WireIterator backward(output);
  --backward;
  EXPECT_EQ(backward, std::default_sentinel);
}
