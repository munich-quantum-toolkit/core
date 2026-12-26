/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "mqt/Conversion/JeffToQCO/JeffToQCO.h"
#include "mqt/Conversion/QCOToJeff/QCOToJeff.h"
#include "mqt/Conversion/QCOToQC/QCOToQC.h"
#include "mqt/Conversion/QCToQCO/QCToQCO.h"
#include "mqt/Dialect/CBit/IR/CBitDialect.h"
#include "mqt/Dialect/CBit/IR/CBitOps.h"
#include "mqt/Dialect/MQT/IR/MQTDialect.h"
#include "mqt/Dialect/MQT/Transforms/Passes.h"
#include "mqt/Dialect/QC/IR/QCOps.h"
#include "mqt/Dialect/QCO/IR/QCODialect.h"
#include "mqt/Dialect/QCO/IR/QCOOps.h"
#include "mqt/Dialect/QCO/Transforms/Passes.h"
#include "mqt/Dialect/QCO/Utils/DDFunctionality.h"
#include "mqt/Dialect/QCO/Utils/LinearityUtils.h"
#include "mqt/Dialect/QTensor/IR/QTensorDialect.h"
#include "mqt/Dialect/QTensor/IR/QTensorOps.h"
#include "mqt/Support/Passes.h"
#include "mqt/Target/OpenQASM/TranslateOpenQASMToQC.h"

#include "QCOProgramBuilder.h"
#include "Support/IRVerification.h"
#include "TestCaseUtils.h"
#include "qco_programs.h"

#include "gtest/gtest.h"
#include "jeff/IR/JeffDialect.h"
#include "jeff/IR/JeffOps.h"
#include "jeff/Translation/Deserialize.hpp"
#include "jeff/Translation/Metadata.hpp"
#include "jeff/Translation/Serialize.hpp"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlow.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/raw_ostream.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <numbers>
#include <random>
#include <string>
#include <utility>

using namespace mlir;

namespace {

struct JeffRoundTripTestCase {
  std::string name;
  ::mqt::test::NamedMLIRBuilder<qco::QCOProgramBuilder> programBuilder;
  ::mqt::test::NamedMLIRBuilder<qco::QCOProgramBuilder> referenceBuilder;
  bool expectPowAfterCleanup = false;
};

using JeffRoundTripTest = ::mqt::test::TestWithMLIRContext<
    JeffRoundTripTestCase, mlir::mqt::MQTDialect, arith::ArithDialect,
    cbit::CBitDialect, func::FuncDialect, mlir::jeff::JeffDialect,
    memref::MemRefDialect, qco::QCODialect, scf::SCFDialect>;

} // namespace

static Value lastMeasurement(qco::QCOProgramBuilder& b) {
  auto q = b.allocQubit();
  auto c = b.allocClassicalBitRegister(1);
  q = b.measure(q).first;
  q = b.measure(q).first;
  b.measure(q, c, 0);
  return c;
}

static Value measureToRegister(qco::QCOProgramBuilder& b, ValueRange qubits) {
  auto c = b.allocClassicalBitRegister(static_cast<int64_t>(qubits.size()));
  for (auto [i, q] : llvm::enumerate(qubits)) {
    b.measure(q, c, static_cast<int64_t>(i));
  }
  return c;
}

// DCX and U gates with dynamic parameters survive `FoldPowIntoGate`, so they
// exercise power modifiers that reach the jeff conversion.

static Value powDcx(qco::QCOProgramBuilder& b) {
  auto q = b.allocQubitRegister(2);
  auto powOut = b.pow(2.0, {q[0], q[1]}, [&](ValueRange qubits) {
    auto [q0, q1] = b.dcx(qubits[0], qubits[1]);
    return SmallVector{q0, q1};
  });
  return measureToRegister(b, powOut);
}

static Value powInvDcx(qco::QCOProgramBuilder& b) {
  auto q = b.allocQubitRegister(2);
  auto powOut = b.pow(2.0, {q[0], q[1]}, [&](ValueRange qubits) {
    auto inner = b.inv({qubits[0], qubits[1]}, [&](ValueRange invArgs) {
      auto [q0, q1] = b.dcx(invArgs[0], invArgs[1]);
      return SmallVector{q0, q1};
    });
    return llvm::to_vector(inner);
  });
  return measureToRegister(b, powOut);
}

static Value ctrlPowDcx(qco::QCOProgramBuilder& b) {
  auto q = b.allocQubitRegister(4);
  auto [controlsOut, targetsOut] =
      b.ctrl({q[0], q[1]}, {q[2], q[3]}, [&](ValueRange targets) {
        auto inner =
            b.pow(2.0, {targets[0], targets[1]}, [&](ValueRange powArgs) {
              auto [q0, q1] = b.dcx(powArgs[0], powArgs[1]);
              return SmallVector{q0, q1};
            });
        return llvm::to_vector(inner);
      });
  return measureToRegister(
      b, {controlsOut[0], controlsOut[1], targetsOut[0], targetsOut[1]});
}

static Value ctrlPowInvDcx(qco::QCOProgramBuilder& b) {
  auto q = b.allocQubitRegister(4);
  auto [controlsOut, targetsOut] =
      b.ctrl({q[0], q[1]}, {q[2], q[3]}, [&](ValueRange targets) {
        auto inner =
            b.pow(2.0, {targets[0], targets[1]}, [&](ValueRange powArgs) {
              auto invOut =
                  b.inv({powArgs[0], powArgs[1]}, [&](ValueRange invArgs) {
                    auto [q0, q1] = b.dcx(invArgs[0], invArgs[1]);
                    return SmallVector{q0, q1};
                  });
              return llvm::to_vector(invOut);
            });
        return llvm::to_vector(inner);
      });
  return measureToRegister(
      b, {controlsOut[0], controlsOut[1], targetsOut[0], targetsOut[1]});
}

static Value powU(qco::QCOProgramBuilder& b) {
  auto q = b.allocQubitRegister(1);
  auto powOut =
      b.pow(3.0, q[0], [&](Value qubit) { return b.u(0.1, 0.2, 0.3, qubit); });
  return b.measure(powOut).second;
}

static void makePowUParameterDynamic(ModuleOp program) {
  auto funcOp = cast<func::FuncOp>(program.getBody()->front());
  ASSERT_TRUE(succeeded(funcOp.insertArgument(
      0, Float64Type::get(program.getContext()), {}, funcOp.getLoc())));
  auto powOp = *funcOp.getBody().getOps<qco::PowOp>().begin();
  auto uOp = *powOp.getBody()->getOps<qco::UOp>().begin();
  uOp.getThetaMutable().assign(funcOp.getArgument(0));
}

static Value ifWithAngle(qco::QCOProgramBuilder& b) {
  auto theta = b.floatConstant(0.123);
  auto reg = b.allocQubitRegister(1);
  auto q0 = b.h(reg[0]);
  auto [q1, measureResult] = b.measure(q0);
  auto q2 = b.qcoIf(measureResult, q1, [&](ValueRange args) {
    auto innerQubit = b.rx(theta, args[0]);
    return SmallVector{innerQubit};
  })[0];
  return b.measure(q2).second;
}

static Value forLoopWithAngle(qco::QCOProgramBuilder& b) {
  auto theta = b.floatConstant(0.123);
  auto reg = b.qtensorAlloc(2);
  auto res = b.scfFor(0, 2, 1, {reg}, [&](Value iv, ValueRange iterArgs) {
    auto [t0, q0] = b.qtensorExtract(iterArgs[0], iv);
    auto q1 = b.rx(theta, q0);
    auto insert = b.qtensorInsert(q1, t0, iv);
    return SmallVector{insert};
  });
  auto q = b.qtensorExtract(res[0], 0).second;
  return b.measure(q).second;
}

static Value nestedIfOpForLoopWithAngle(qco::QCOProgramBuilder& b) {
  auto theta1 = b.floatConstant(0.123);
  auto theta2 = b.floatConstant(0.456);
  auto reg = b.qtensorAlloc(3);
  auto q0 = b.allocQubit();
  auto q1 = b.h(q0);
  auto [q2, cond] = b.measure(q1);
  auto res = b.qcoIf(
      cond, {reg, q2},
      [&](ValueRange args) {
        auto q3 = b.rx(theta1, args[1]);
        return SmallVector{args[0], q3};
      },
      [&](ValueRange args) {
        auto scfFor =
            b.scfFor(0, 3, 1, args[0], [&](Value iv, ValueRange iterArgs) {
              auto [t0, q4] = b.qtensorExtract(iterArgs[0], iv);
              auto q5 = b.rx(theta2, q4);
              auto insert = b.qtensorInsert(q5, t0, iv);
              return SmallVector{insert};
            });
        return SmallVector{scfFor[0], args[1]};
      });
  return b.measure(res[1]).second;
}

static SmallVector<Value>
nestedIfWithCapturedMeasurement(qco::QCOProgramBuilder& b) {
  auto q = b.allocQubitRegister(2);
  auto c0 = b.allocClassicalBitRegister(1);
  auto c1 = b.allocClassicalBitRegister(1);
  auto measuredQubit = b.measure(q[0], c0, 0).first;
  auto results =
      b.qcoIf(c0, 0, {measuredQubit, q[1]}, [&](ValueRange outerArgs) {
        auto innerResult = b.qcoIf(true, outerArgs[1], [&](Value innerArg) {
          return b.measure(innerArg, c1, 0).first;
        });
        return SmallVector{outerArgs[0], innerResult};
      });
  b.sink(results[0]);
  b.sink(results[1]);
  return {c0, c1};
}

static Value whileWithAngle(qco::QCOProgramBuilder& b) {
  auto theta = b.floatConstant(0.123);
  auto q0 = b.allocQubit();
  auto q1 = b.h(q0);
  auto res = b.scfWhile(
      q1,
      [&](ValueRange iterArgs) {
        auto [q2, measureResult] = b.measure(iterArgs[0]);
        b.scfCondition(measureResult, q2);
        return SmallVector{q2};
      },
      [&](ValueRange iterArgs) {
        auto q3 = b.rx(theta, iterArgs[0]);
        return SmallVector{q3};
      });
  return b.measure(res[0]).second;
}

static Value forLoopWithTwoMeasurements(qco::QCOProgramBuilder& b) {
  auto reg = b.allocQubitRegister(2);
  auto c = b.allocClassicalBitRegister(2);
  b.scfFor(0, 1, 1, {reg.value}, [&](Value /*iv*/, ValueRange iterArgs) {
    auto [t0, q0] = b.qtensorExtract(iterArgs[0], 0);
    auto q0m = b.measure(q0, c, 0).first;
    auto t1 = b.qtensorInsert(q0m, t0, 0);
    auto [t2, q1] = b.qtensorExtract(t1, 1);
    auto q1m = b.measure(q1, c, 1).first;
    auto t3 = b.qtensorInsert(q1m, t2, 1);
    return SmallVector{t3};
  });
  return c;
}

static Value nestedForLoopForOp(qco::QCOProgramBuilder& b) {
  auto theta = b.floatConstant(0.123);
  auto reg = b.qtensorAlloc(2);
  auto res = b.scfFor(0, 2, 1, {reg}, [&](Value /*iv*/, ValueRange iterArgs) {
    auto inner =
        b.scfFor(0, 2, 1, iterArgs, [&](Value innerIv, ValueRange innerArgs) {
          auto [t0, q0] = b.qtensorExtract(innerArgs[0], innerIv);
          auto q1 = b.rx(theta, q0);
          auto insert = b.qtensorInsert(q1, t0, innerIv);
          return SmallVector{insert};
        });
    return SmallVector{inner[0]};
  });
  auto q = b.qtensorExtract(res[0], 0).second;
  return b.measure(q).second;
}

static Value whileWithMeasurement(qco::QCOProgramBuilder& b) {
  auto q0 = b.allocQubit();
  auto c = b.allocClassicalBitRegister(1);
  auto q1 = b.h(q0);
  auto res = b.scfWhile(
      q1,
      [&](ValueRange iterArgs) {
        auto [q2, measureResult] = b.measure(iterArgs[0], c, 0);
        b.scfCondition(measureResult, q2);
        return SmallVector{q2};
      },
      [&](ValueRange iterArgs) {
        auto q3 = b.h(iterArgs[0]);
        return SmallVector{q3};
      });
  b.sink(res[0]);
  return c;
}

static Value whileWithRead(qco::QCOProgramBuilder& b) {
  auto q0 = b.allocQubit();
  auto c = b.allocClassicalBitRegister(1);
  auto q1 = b.h(q0);
  auto res = b.scfWhile(
      q1,
      [&](ValueRange iterArgs) {
        auto q2 = b.measure(iterArgs[0], c, 0).first;
        b.scfCondition(c, 0, q2);
        return SmallVector{q2};
      },
      [&](ValueRange iterArgs) {
        auto q3 = b.h(iterArgs[0]);
        return SmallVector{q3};
      });
  b.sink(res[0]);
  return c;
}

static Value nestedWhileOpIfOp(qco::QCOProgramBuilder& b) {
  auto q0 = b.allocQubit();
  auto c = b.allocClassicalBitRegister(1);
  auto q1 = b.h(q0);
  auto res = b.scfWhile(
      q1,
      [&](ValueRange iterArgs) {
        auto q2 = b.measure(iterArgs[0], c, 0).first;
        b.scfCondition(c, 0, q2);
        return SmallVector{q2};
      },
      [&](ValueRange iterArgs) {
        auto inner = b.qcoIf(c, 0, iterArgs[0], [&](ValueRange innerArgs) {
          return SmallVector{b.x(innerArgs[0])};
        });
        return SmallVector{inner[0]};
      });
  return b.measure(res[0]).second;
}

static LogicalResult convertQCOToJeff(ModuleOp moduleOp) {
  PassManager pm(moduleOp.getContext());
  pm.addPass(mlir::mqt::createUnrollModifiers());
  pm.addPass(createQCOToJeff());
  return pm.run(moduleOp);
}

static LogicalResult convertJeffToQCO(ModuleOp moduleOp) {
  PassManager pm(moduleOp.getContext());
  pm.addPass(createJeffToQCO());
  return pm.run(moduleOp);
}

TEST_F(JeffRoundTripTest, PreservesPhysicalGateSites) {
  auto program = parseSourceString<ModuleOp>(R"mlir(
    module {
      func.func @main() attributes {mqt.entry_point} {
        %a = qco.static 4294967297 : !qco.qubit
        %b = qco.static 5 : !qco.qubit
        %x = qco.x %a : !qco.qubit
        %h = qco.h %b : !qco.qubit
        %u = qco.reset %x : !qco.qubit
        %v = qco.reset %h : !qco.qubit
        qco.sink %u : !qco.qubit
        qco.sink %v : !qco.qubit
        return
      }
    })mlir",
                                             context.get());
  ASSERT_TRUE(program);
  ASSERT_TRUE(succeeded(convertQCOToJeff(*program)));
  ASSERT_TRUE(succeeded(runJeffCleanupPipeline(*program)));
  program = deserialize(context.get(), serialize(*program));
  ASSERT_TRUE(program);

  auto invalid = OwningOpRef<ModuleOp>(program->clone());
  auto allocs = invalid->lookupSymbol<func::FuncOp>("main")
                    .getOps<mlir::jeff::QubitAllocOp>();
  ASSERT_EQ(llvm::range_size(allocs), 2);
  auto metadata = mlir::jeff::getMetadata((*allocs.begin()).getOperation());
  ASSERT_TRUE(succeeded(metadata));
  ASSERT_TRUE(*metadata);
  ASSERT_EQ((*metadata).size(), 1U);
  EXPECT_EQ(
      cast<DictionaryAttr>((*metadata)[0]).getAs<StringAttr>("name").getValue(),
      "mqt.static_site");
  ASSERT_TRUE(succeeded(mlir::jeff::setMetadata(
      (*std::next(allocs.begin())).getOperation(), *metadata)));
  EXPECT_TRUE(failed(convertJeffToQCO(*invalid)));

  ASSERT_TRUE(succeeded(convertJeffToQCO(*program)));
  ASSERT_TRUE(succeeded(qco::verifyLinearity(*program)));
  auto main = program->lookupSymbol<func::FuncOp>("main");
  auto xs = main.getOps<qco::XOp>();
  auto hs = main.getOps<qco::HOp>();
  ASSERT_TRUE(llvm::hasSingleElement(xs));
  ASSERT_TRUE(llvm::hasSingleElement(hs));
  auto xSite = (*xs.begin()).getQubitIn().getDefiningOp<qco::StaticOp>();
  auto hSite = (*hs.begin()).getQubitIn().getDefiningOp<qco::StaticOp>();
  ASSERT_TRUE(xSite && hSite);
  EXPECT_EQ(xSite.getIndex(), 4294967297ULL);
  EXPECT_EQ(hSite.getIndex(), 5U);
}

TEST_F(JeffRoundTripTest, ReadsExternalLayoutMetadata) {
  auto program = parseSourceString<ModuleOp>(R"mlir(
    module { func.func @main() attributes {mqt.entry_point} { return } }
  )mlir",
                                             context.get());
  ASSERT_TRUE(program);
  ASSERT_TRUE(succeeded(convertQCOToJeff(*program)));
  OpBuilder builder(context.get());
  auto textEntry = [&](StringRef name, StringRef text) {
    auto payload = mlir::jeff::serializeTextMetadata(program->getLoc(), text);
    return builder.getDictionaryAttr({
        builder.getNamedAttr("name", builder.getStringAttr(name)),
        builder.getNamedAttr("value", *payload),
    });
  };
  auto foreign = textEntry("example.annotation", "preserve me");
  auto layout = textEntry("mqt.layout", R"({"initial":[0],"input_count":1})");
  auto invalid = textEntry("mqt.layout", R"({"initial":[1],"input_count":1})");
  for (auto entries : {
           builder.getArrayAttr({layout, layout}),
           builder.getArrayAttr({invalid}),
       }) {
    auto copy = OwningOpRef<ModuleOp>(program->clone());
    ASSERT_TRUE(
        succeeded(mlir::jeff::setMetadata(copy->getOperation(), entries)));
    EXPECT_TRUE(failed(convertJeffToQCO(*copy)));
  }
  ASSERT_TRUE(succeeded(mlir::jeff::setMetadata(
      program->getOperation(), builder.getArrayAttr({layout, foreign}))));
  ASSERT_TRUE(succeeded(convertJeffToQCO(*program)));
  auto attr = (*program)->getAttrOfType<DictionaryAttr>("mqt.layout");
  ASSERT_TRUE(attr);
  EXPECT_EQ(attr.get("initial"), builder.getDenseI64ArrayAttr({0}));
  EXPECT_EQ(attr.get("input_count"), builder.getI64IntegerAttr(1));
  EXPECT_FALSE(attr.get("routing"));
  EXPECT_FALSE(attr.get("sites"));
  auto remaining = mlir::jeff::getMetadata(program->getOperation());
  ASSERT_TRUE(succeeded(remaining));
  EXPECT_EQ(*remaining, builder.getArrayAttr({foreign}));
}

TEST(JeffRoundTripRegressionTest, PreservesOpenQASMArrayStorage) {
  for (const auto* body : {
           R"qasm(def first(readonly array[int, #dim = 1] a) -> int {
               return a[0];
             }
             def unused(readonly array[int, #dim = 1] a) -> int {
               return first(a);
             }
             array[int, 1] a = {1};
             if (first(a) == 1) { x q; })qasm",
           R"qasm(array[int, 4] a = {1, 2, 3, 4};
             x q; bit choice = measure q; reset q;
             int i = int(choice);
             a = a[i:] ++ a[:i-1];
             if (a[i] == 3 && a[-i] == 1 && sizeof(a[:i]) == 2) { x q; })qasm",
           R"qasm(array[int, 4] a = {1, 2, 3, 4};
             x q; bit choice = measure q; reset q;
             int i = int(choice);
             a = a[3:-i:0];
             if (a[0] == 4 && a[3] == 1) { x q; })qasm",
           R"qasm(array[int, 4] a = {1, 2, 3, 4};
             array[int, 3] saved = a[:-1:1];
             a[1:] = a[:2];
             int digits = 0;
             for int v in saved { digits = 10 * digits + v; }
             if (digits == 432 && a[3] == 3) { x q; })qasm",
           R"qasm(array[int[3], 2, 3] a = {{1, -2, 3}, {-4, 3, -2}};
             a = a[1:1, :] ++ a[0:0, :];
             array[int[3], 3] b = a[0];
             b = b[2:2] ++ b[:1];
             int sum = 0;
             for int v in b { sum += v; }
             if (sum == -3) { x q; })qasm",
           R"qasm(array[float, 2] a = {0.5, 1.5};
             array[bool, 2] flags = {true, false};
             float old = a[0];
             if (flags[0]) { a[0] = 9.0; flags[0] = false; }
             while (a[0] > 3.0) { a[0] -= 1.0; }
             if (!flags[0] && old == 0.5 && a[0] == 3.0) { x q; })qasm",
           R"qasm(array[int, 2, 0] empty = {{}, {}};
             array[int, 0] row = empty[1];
             for int v in row { x q; }
             x q;)qasm",
           R"qasm(array[angle[8], 2] a = {0.0, pi};
             for angle[8] theta in a { ry(theta) q; })qasm",
           R"qasm(array[float, 10001] a;
             a[0] = 0.0; a[1] = pi;
             a[0:1] = a[1:-1:0];
             ry(a[0]) q;)qasm",
       }) {
    SCOPED_TRACE(body);
    MLIRContext context;
    auto program = qc::translateOpenQASMToQC(
        std::string("OPENQASM 3.0; qubit q; output bit result; ") + body +
            "result = measure q;",
        &context);
    ASSERT_TRUE(program);
    PassManager manager(&context);
    manager.addPass(createQCToQCO());
    ASSERT_TRUE(succeeded(manager.run(*program)));
    auto expected =
        qco::sample(program->lookupSymbol<func::FuncOp>("main"), 1, 1);
    ASSERT_TRUE(succeeded(expected));
    ASSERT_EQ(expected->at("1"), 1);
    ASSERT_TRUE(succeeded(convertQCOToJeff(*program)));
    ASSERT_TRUE(succeeded(verify(*program)));
    auto data = serialize(*program);
    program = deserialize(&context, data);
    ASSERT_TRUE(program);
    ASSERT_TRUE(succeeded(convertJeffToQCO(*program)));
    ASSERT_TRUE(succeeded(verify(*program)));
    ASSERT_TRUE(succeeded(qco::verifyLinearity(*program)));
    auto actual =
        qco::sample(program->lookupSymbol<func::FuncOp>("main"), 1, 1);
    ASSERT_TRUE(succeeded(actual));
    EXPECT_EQ(*actual, *expected);
  }
}

TEST(JeffRoundTripRegressionTest, PreservesOpenQASMArrayOutputs) {
  MLIRContext context;
  auto program = qc::translateOpenQASMToQC(R"qasm(OPENQASM 3.0;
    def overwrite(mutable array[int[8], 2] values) { values[0] = values[1]; }
    output array[int[8], 2] a;
    output bit b;
    output array[float, 0] empty;
    a[0] = 5;
    a[1] = -7;
    overwrite(a);
    b = true;
  )qasm",
                                           &context);
  ASSERT_TRUE(program);
  auto type = program->lookupSymbol<func::FuncOp>("main").getFunctionType();
  PassManager manager(&context);
  manager.addPass(createQCToQCO());
  ASSERT_TRUE(succeeded(manager.run(*program)));
  ASSERT_TRUE(succeeded(convertQCOToJeff(*program)));
  auto data = serialize(*program);
  program = deserialize(&context, data);
  ASSERT_TRUE(program);
  ASSERT_TRUE(succeeded(convertJeffToQCO(*program)));
  ASSERT_TRUE(succeeded(verify(*program)));
  auto entry = program->lookupSymbol<func::FuncOp>("main");
  EXPECT_EQ(entry.getFunctionType(), type);
  std::mt19937_64 rng(42);
  auto outputs = qco::simulateOutputs(entry, rng);
  ASSERT_TRUE(succeeded(outputs));
  ASSERT_EQ(outputs->size(), 3U);
  auto values = cast<DenseElementsAttr>((*outputs)[0]).getValues<int8_t>();
  ASSERT_EQ(values.size(), 2U);
  EXPECT_EQ(values[0], -7);
  EXPECT_EQ(values[1], -7);
  EXPECT_TRUE(cast<DenseBoolArrayAttr>((*outputs)[1])[0]);
  EXPECT_EQ(cast<DenseElementsAttr>((*outputs)[2]).getNumElements(), 0);
}

TEST(JeffRoundTripRegressionTest, RejectsLossyArrayOutputs) {
  for (const auto* body : {
           "output array[int, 2, 0] a;",
           "output array[int[7], 1] a; a[0] = -1;",
           "output array[bool, 1] a; a[0] = true;",
       }) {
    SCOPED_TRACE(body);
    MLIRContext context;
    auto program = qc::translateOpenQASMToQC(
        std::string("OPENQASM 3.0; ") + body, &context);
    ASSERT_TRUE(program);
    PassManager manager(&context);
    manager.addPass(createQCToQCO());
    ASSERT_TRUE(succeeded(manager.run(*program)));
    std::string diagnostic;
    ScopedDiagnosticHandler handler(&context, [&](Diagnostic& error) {
      diagnostic += error.str();
      return success();
    });
    EXPECT_TRUE(failed(convertQCOToJeff(*program)));
    EXPECT_NE(diagnostic.find("jeff array outputs"), std::string::npos);
  }
}

TEST_F(JeffRoundTripTest, GivesSharedBitLiteralsIndependentLoopStorage) {
  auto program = parseSourceString<ModuleOp>(
      R"mlir(module attributes {jeff.entrypoint = 0 : ui16, jeff.strings = ["main"],
      jeff.tool = "test", jeff.toolVersion = "1", jeff.version = 0 : ui16,
      jeff.versionMinor = 3 : ui16, jeff.versionPatch = 0 : ui16} {
    func.func @main() -> (tensor<2xi1>, tensor<2xi1>) {
      %one = jeff.int_const32(1) : i32
      %two = jeff.int_const32(2) : i32
      %bits = jeff.int_array_const1([true, false]) : tensor<2xi1>
      %out:2 = jeff.for %i = %one to %two step %one args(%a = %bits, %b = %bits)
          -> (tensor<2xi1>, tensor<2xi1>) : i32 {
        %false = jeff.int_const1(false) : i1
        %true = jeff.int_const1(true) : i1
        %left = jeff.int_array_set_index(%i) %a %false
            : i32, tensor<2xi1>, i1 -> tensor<2xi1>
        %right = jeff.int_array_set_index(%i) %b %true
            : i32, tensor<2xi1>, i1 -> tensor<2xi1>
        jeff.yield %left, %right : tensor<2xi1>, tensor<2xi1>
      }
      return %out#0, %out#1 : tensor<2xi1>, tensor<2xi1>
    }
  })mlir",
      context.get());
  ASSERT_TRUE(program);
  program = deserialize(context.get(), serialize(*program));
  ASSERT_TRUE(program);
  ASSERT_TRUE(succeeded(convertJeffToQCO(*program)));
  auto counts = qco::sample(mlir::mqt::getEntryPoint(*program), 1, 1);
  ASSERT_TRUE(succeeded(counts));
  // Both registers retain bit zero and only the second sets bit one.
  ASSERT_EQ(counts->size(), 1U);
  EXPECT_EQ(counts->begin()->first, "1101");
}

TEST_F(JeffRoundTripTest, PreservesSharedBitsForwardedByLoop) {
  auto program = parseSourceString<ModuleOp>(R"mlir(
    module attributes {jeff.entrypoint = 0 : ui16, jeff.strings = ["main"]} {
      func.func @main() -> (tensor<2xi1>, tensor<2xi1>, tensor<2xi1>) {
        %zero = jeff.int_const32(0) : i32
        %one = jeff.int_const32(1) : i32
        %bits = jeff.int_array_const1([true, false]) : tensor<2xi1>
        %other = jeff.int_array_const1([false, false]) : tensor<2xi1>
        %out:3 = jeff.for %i = %zero to %one step %one
            args(%a = %bits, %b = %bits, %c = %other)
            -> (tensor<2xi1>, tensor<2xi1>, tensor<2xi1>) : i32 {
          jeff.yield %a, %b, %c : tensor<2xi1>, tensor<2xi1>, tensor<2xi1>
        }
        %independent = jeff.for %i = %zero to %one step %one args(%a = %out#2)
            -> (tensor<2xi1>) : i32 {
          %true = jeff.int_const1(true) : i1
          %set = jeff.int_array_set_index(%i) %a %true
              : i32, tensor<2xi1>, i1 -> tensor<2xi1>
          jeff.yield %set : tensor<2xi1>
        }
        %false = jeff.int_const1(false) : i1
        %updated = jeff.int_array_set_index(%zero) %out#0 %false
            : i32, tensor<2xi1>, i1 -> tensor<2xi1>
        return %updated, %out#1, %independent : tensor<2xi1>, tensor<2xi1>, tensor<2xi1>
      }
    })mlir",
                                             context.get());
  ASSERT_TRUE(program);
  ASSERT_TRUE(succeeded(convertJeffToQCO(*program)));
  ASSERT_TRUE(succeeded(verify(*program)));
  auto counts = qco::sample(mlir::mqt::getEntryPoint(*program), 1, 1);
  ASSERT_TRUE(succeeded(counts));
  ASSERT_EQ(counts->size(), 1U);
  EXPECT_EQ(counts->begin()->first, "010100");
}

TEST_F(JeffRoundTripTest, SharesDenseBitLiteralAcrossIndependentUpdates) {
  auto program = parseSourceString<ModuleOp>(R"mlir(
    module attributes {jeff.entrypoint = 0 : ui16, jeff.strings = ["main"]} {
      func.func @main() -> (tensor<4xi1>, tensor<4xi1>, tensor<4xi1>) {
        %zero = jeff.int_const32(0) : i32
        %one = jeff.int_const32(1) : i32
        %false = jeff.int_const1(false) : i1
        %bits = jeff.int_array_const1([true, true, true, true]) : tensor<4xi1>
        %a = jeff.int_array_set_index(%zero) %bits %false
            : i32, tensor<4xi1>, i1 -> tensor<4xi1>
        %b = jeff.int_array_set_index(%one) %bits %false
            : i32, tensor<4xi1>, i1 -> tensor<4xi1>
        return %bits, %a, %b : tensor<4xi1>, tensor<4xi1>, tensor<4xi1>
      }
    })mlir",
                                             context.get());
  ASSERT_TRUE(program);
  ASSERT_TRUE(succeeded(convertJeffToQCO(*program)));
  ASSERT_TRUE(succeeded(verify(*program)));
  auto main = mlir::mqt::getEntryPoint(*program);
  auto counts = qco::sample(main, 1, 1);
  ASSERT_TRUE(succeeded(counts));
  ASSERT_EQ(counts->size(), 1U);
  EXPECT_EQ(counts->begin()->first, "110111101111");
  // Allow one store per initial set bit and one per update.
  auto stores = main.getOps<cbit::StoreOp>();
  EXPECT_LE(std::distance(stores.begin(), stores.end()), 4 + 2);
}

TEST(JeffRoundTripRegressionTest, PreservesLiteralArraySnapshots) {
  MLIRContext context;
  context.loadDialect<func::FuncDialect, mlir::jeff::JeffDialect>();
  auto program = parseSourceString<ModuleOp>(R"mlir(
    module attributes {jeff.entrypoint = 0 : ui16, jeff.strings = ["main"]} {
      func.func @main() -> tensor<4xi1> {
        %index = jeff.int_const32(0) : i32
        %length = jeff.int_const32(2) : i32
        %half = jeff.float_const64(0.5) : f64
        %nine = jeff.float_const64(9.0) : f64
        %old = jeff.float_array_const64([0.5, 1.5]) : tensor<2xf64>
        %new = jeff.float_array_set_index(%index) %old %nine
            : i32, tensor<2xf64>, f64 -> tensor<2xf64>
        %original = jeff.float_array_get_index(%index) %old : i32, tensor<2xf64> -> f64
        %changed = jeff.float_array_get_index(%index) %new : i32, tensor<2xf64> -> f64
        %sizes = jeff.int_array_create %length, %length : i32, i32 -> tensor<2xi32>
        %size = jeff.int_array_length %sizes : tensor<2xi32> -> i32
        %a = jeff.float_comp_op [_eq] (%original, %half) : f64, f64 -> i1
        %b = jeff.float_comp_op [_eq] (%changed, %nine) : f64, f64 -> i1
        %c = jeff.int_comp_op [_eq] (%size, %length) : i32, i32 -> i1
        %largeLength = jeff.int_const32(10001) : i32
        %lastIndex = jeff.int_const32(10000) : i32
        %zero = jeff.float_const64(0.0) : f64
        %large = jeff.float_array_zero(%largeLength) : tensor<10001xf64>
        %last = jeff.float_array_get_index(%lastIndex) %large : i32, tensor<10001xf64> -> f64
        %d = jeff.float_comp_op [_eq] (%last, %zero) : f64, f64 -> i1
        %bits = jeff.int_array_create %a, %b, %c, %d : i1, i1, i1, i1 -> tensor<4xi1>
        return %bits : tensor<4xi1>
      }
    })mlir",
                                             &context);
  ASSERT_TRUE(program);
  ASSERT_TRUE(succeeded(convertJeffToQCO(*program)));
  ASSERT_TRUE(succeeded(verify(*program)));
  auto samples = qco::sample(program->lookupSymbol<func::FuncOp>("main"), 1, 1);
  ASSERT_TRUE(succeeded(samples));
  ASSERT_EQ(samples->size(), 1U);
  EXPECT_EQ(samples->begin()->first, "1111");

  ASSERT_TRUE(succeeded(convertQCOToJeff(*program)));
  auto main = program->lookupSymbol<func::FuncOp>("main");
  EXPECT_TRUE(main.getOps<mlir::jeff::ForOp>().empty());
  EXPECT_FALSE(main.getOps<mlir::jeff::FloatArrayConst64Op>().empty());
  // A 10,001-element zero initializer must stay compact on the wire.
  auto words = serialize(*program);
  ASSERT_TRUE(deserialize(&context, words));
  EXPECT_LT(words.size(), 1000U);
}

TEST(JeffRoundTripRegressionTest, RejectsUnsupportedArrayPreconditions) {
  MLIRContext context;
  context.loadDialect<cf::ControlFlowDialect, func::FuncDialect,
                      memref::MemRefDialect>();
  for (const auto& [body, expected] :
       std::to_array<std::pair<const char*, const char*>>({
           {
               "cf.assert %condition, \"unsupported runtime precondition\"",
               "runtime safety assertions",
           },
           {
               "%a = memref.alloca() : memref<1xf64> "
               "memref.copy %unranked, %unranked : memref<*xf64> to "
               "memref<*xf64>",
               "array copies require ranked storage",
           },
       })) {
    SCOPED_TRACE(body);
    auto checked = parseSourceString<ModuleOp>(
        std::string(
            "module { func.func @main(%condition: i1, "
            "%unranked: memref<*xf64>) attributes {mqt.entry_point} { ") +
            body + " return } }",
        &context);
    ASSERT_TRUE(checked);
    std::string diagnostic;
    ScopedDiagnosticHandler handler(&context, [&](Diagnostic& error) {
      diagnostic += error.str();
      return success();
    });
    EXPECT_TRUE(failed(convertQCOToJeff(*checked)));
    EXPECT_NE(diagnostic.find(expected), std::string::npos);
  }
}

TEST(JeffRoundTripRegressionTest, PreservesArrayFunctionInterfaces) {
  MLIRContext context;
  context.loadDialect<func::FuncDialect, mlir::jeff::JeffDialect>();
  auto program = parseSourceString<ModuleOp>(R"mlir(
    module attributes {jeff.entrypoint = 0 : ui16, jeff.strings = ["main"]} {
      func.func @main(%input: tensor<2xf64>) -> (tensor<2xf64>, tensor<2xi32>, f64) {
        %length = jeff.int_const32(2) : i32
        %array = jeff.int_array_zero(%length) : tensor<2xi32>
        %literal = jeff.float_array_const64([0.5, 1.5]) : tensor<2xf64>
        %value = func.call @read(%input) : (tensor<2xf64>) -> f64
        return %literal, %array, %value : tensor<2xf64>, tensor<2xi32>, f64
      }
      func.func @read(%input: tensor<2xf64>) -> f64 {
        %index = jeff.int_const32(0) : i32
        %value = jeff.float_array_get_index(%index) %input : i32, tensor<2xf64> -> f64
        return %value : f64
      }
    })mlir",
                                             &context);
  ASSERT_TRUE(program);
  auto type = program->lookupSymbol<func::FuncOp>("main").getFunctionType();
  ASSERT_TRUE(succeeded(convertJeffToQCO(*program)));
  ASSERT_TRUE(succeeded(verify(*program)));
  EXPECT_EQ(program->lookupSymbol<func::FuncOp>("main").getFunctionType(),
            type);
  ASSERT_TRUE(succeeded(convertQCOToJeff(*program)));
  EXPECT_TRUE(succeeded(verify(*program)));
  EXPECT_EQ(program->lookupSymbol<func::FuncOp>("main").getFunctionType(),
            type);
}

TEST(JeffRoundTripRegressionTest, RejectsBorrowedHelpersThatCannotInline) {
  MLIRContext context;
  context.loadDialect<func::FuncDialect, memref::MemRefDialect>();
  auto program = parseSourceString<ModuleOp>(R"mlir(module {
    func.func private @borrow(%array: memref<?xi8>) attributes {no_inline} {
      return
    }
    func.func @main(%array: memref<?xi8>) attributes {mqt.entry_point} {
      func.call @borrow(%array) : (memref<?xi8>) -> ()
      return
    }
  })mlir",
                                             &context);
  ASSERT_TRUE(program);
  std::string diagnostic;
  ScopedDiagnosticHandler handler(&context, [&](Diagnostic& error) {
    diagnostic += error.str();
    return success();
  });
  EXPECT_TRUE(failed(convertQCOToJeff(*program)));
  EXPECT_NE(diagnostic.find("borrowed array helper signatures"),
            std::string::npos);
}

TEST_F(JeffRoundTripTest, RejectsNonNormalizedModifiersBeforeMutation) {
  for (const auto* body : {
           "%s = qco.s %a : !qco.qubit\n"
           "qco.yield %s, %b : !qco.qubit, !qco.qubit",
           "%x, %y = qco.swap %b, %a : !qco.qubit, !qco.qubit\n"
           "qco.yield %y, %x : !qco.qubit, !qco.qubit",
       }) {
    const std::string source = std::string(R"mlir(
      func.func @main(%q0: !qco.qubit, %q1: !qco.qubit)
          -> (!qco.qubit, !qco.qubit) {
        %o0, %o1 = qco.inv(%a = %q0, %b = %q1) {
    )mlir") + body + R"mlir(
        } : {!qco.qubit, !qco.qubit} -> {!qco.qubit, !qco.qubit}
        return %o0, %o1 : !qco.qubit, !qco.qubit
      }
    )mlir";
    auto module = parseSourceString<ModuleOp>(source, context.get());
    ASSERT_TRUE(module);
    ASSERT_TRUE(succeeded(verify(*module)));
    ASSERT_TRUE(succeeded(qco::verifyLinearity(*module)));
    std::string before;
    llvm::raw_string_ostream beforeStream(before);
    module->print(beforeStream);
    bool diagnosed = false;
    ScopedDiagnosticHandler handler(context.get(), [&](Diagnostic& diagnostic) {
      diagnosed |= diagnostic.str().find("every modifier argument in order") !=
                   std::string::npos;
      return success();
    });
    PassManager pm(context.get());
    pm.addPass(createQCOToJeff());
    EXPECT_TRUE(failed(pm.run(*module)));
    EXPECT_TRUE(diagnosed);
    std::string after;
    llvm::raw_string_ostream afterStream(after);
    module->print(afterStream);
    EXPECT_EQ(after, before);
  }
}

TEST_F(JeffRoundTripTest, RejectsUnsupportedModulesBeforeMutation) {
  for (const auto& [source, expected] : {
           std::pair{R"mlir(
      func.func @main(%condition: i1) attributes {mqt.entry_point} {
        %q = qco.alloc : !qco.qubit
        scf.if %condition {
          %x = qco.x %q : !qco.qubit
          qco.sink %x : !qco.qubit
        }
        return
      })mlir",
                     "SCF regions that capture qubits"},
           std::pair{R"mlir(
      func.func @main() {
        %q = qco.alloc : !qco.qubit
        qco.sink %q : !qco.qubit
        return
      })mlir",
                     "expected an 'mqt.entry_point' function"},
       }) {
    SCOPED_TRACE(expected);
    auto module = parseSourceString<ModuleOp>(source, context.get());
    ASSERT_TRUE(module);
    std::string before;
    llvm::raw_string_ostream beforeStream(before);
    module->print(beforeStream);
    std::string diagnostic;
    ScopedDiagnosticHandler handler(context.get(), [&](Diagnostic& error) {
      diagnostic += error.str();
      return success();
    });
    EXPECT_TRUE(failed(convertQCOToJeff(*module)));
    EXPECT_NE(diagnostic.find(expected), std::string::npos) << diagnostic;
    std::string after;
    llvm::raw_string_ostream afterStream(after);
    module->print(afterStream);
    EXPECT_EQ(after, before);
  }
}

TEST_F(JeffRoundTripTest, CombinesPowersAcrossInvertedControls) {
  for (const double outer : {15.0, -15.0, 16.0}) {
    SCOPED_TRACE(outer);
    auto program = qco::QCOProgramBuilder::build(
        context.get(), [&](qco::QCOProgramBuilder& b) {
          auto wires = b.allocQubitRegister(2);
          auto result =
              b.pow(outer, {b.x(wires[0]), wires[1]}, [&](ValueRange inputs) {
                return llvm::to_vector(b.inv(inputs, [&](ValueRange args) {
                  auto [control, target] =
                      b.ctrl(args[0], args[1], [&](Value q) {
                        return b.pow(17.0, q, [&](Value t) {
                          return b.rx(std::numbers::pi / 510., t);
                        });
                      });
                  return SmallVector{control, target};
                }));
              });
          auto target = b.rx(std::numbers::pi / 2., result[1]);
          return measureToRegister(b, {result[0], target});
        });
    ASSERT_TRUE(program);
    ASSERT_TRUE(succeeded(verify(*program)));
    ASSERT_TRUE(succeeded(qco::verifyLinearity(*program)));
    if (outer == 16.0) {
      bool diagnosed = false;
      ScopedDiagnosticHandler handler(
          context.get(), [&](Diagnostic& diagnostic) {
            diagnosed |= diagnostic.str().find("combined power exceeds") !=
                         std::string::npos;
            return success();
          });
      EXPECT_TRUE(failed(convertQCOToJeff(*program)));
      EXPECT_TRUE(diagnosed);
      continue;
    }
    ASSERT_TRUE(succeeded(convertQCOToJeff(*program)));
    program = deserialize(context.get(), serialize(*program));
    ASSERT_TRUE(program);
    auto gates =
        program->lookupSymbol<func::FuncOp>("main").getOps<mlir::jeff::RxOp>();
    auto controlled = llvm::find_if(
        gates, [](mlir::jeff::RxOp op) { return op.getNumCtrls() == 1; });
    ASSERT_NE(controlled, gates.end());
    EXPECT_EQ((*controlled).getPower(), 255U);
    EXPECT_EQ((*controlled).getIsAdjoint(), outer > 0);
    ASSERT_TRUE(succeeded(convertJeffToQCO(*program)));
    ASSERT_TRUE(succeeded(qco::verifyLinearity(*program)));
    // The final RX(pi/2) either cancels or doubles the controlled rotation.
    auto counts = qco::sample(mlir::mqt::getEntryPoint(*program), 1, 17);
    ASSERT_TRUE(succeeded(counts));
    EXPECT_EQ((*counts)[outer > 0 ? "01" : "11"], 1U);
  }
}

TEST_F(JeffRoundTripTest, ZeroPowerCancelsOverflowInEitherOrder) {
  for (const bool zeroFirst : {true, false}) {
    SCOPED_TRACE(zeroFirst);
    auto program = qco::QCOProgramBuilder::build(
        context.get(), [&](qco::QCOProgramBuilder& b) {
          auto result =
              b.pow(zeroFirst ? 0.0 : 16.0, b.allocQubit(), [&](Value q) {
                return b.pow(16.0, q, [&](Value t) {
                  return b.pow(zeroFirst ? 16.0 : 0.0, t,
                               [&](Value u) { return b.x(u); });
                });
              });
          return b.measure(result).second;
        });
    ASSERT_TRUE(program);
    ASSERT_TRUE(succeeded(verify(*program)));
    ASSERT_TRUE(succeeded(qco::verifyLinearity(*program)));
    ASSERT_TRUE(succeeded(convertQCOToJeff(*program)));
    program = deserialize(context.get(), serialize(*program));
    ASSERT_TRUE(program);
    auto gates =
        program->lookupSymbol<func::FuncOp>("main").getOps<mlir::jeff::XOp>();
    ASSERT_TRUE(llvm::hasSingleElement(gates));
    EXPECT_EQ((*gates.begin()).getPower(), 0U);
    ASSERT_TRUE(succeeded(convertJeffToQCO(*program)));
    ASSERT_TRUE(succeeded(qco::verifyLinearity(*program)));
    auto counts = qco::sample(mlir::mqt::getEntryPoint(*program), 1, 17);
    ASSERT_TRUE(succeeded(counts));
    EXPECT_EQ((*counts)["0"], 1U);
  }
}

TEST_F(JeffRoundTripTest, ChecksBarrierWidthBeforeNarrowing) {
  for (int64_t width : {255, 256}) {
    SCOPED_TRACE(width);
    auto program = qco::QCOProgramBuilder::build(
        context.get(), [&](qco::QCOProgramBuilder& builder) {
          auto inputs = builder.allocQubitRegister(width);
          return measureToRegister(builder,
                                   builder.barrier(inputs.qubits).take_front());
        });
    ASSERT_TRUE(program);
    PassManager pm(context.get());
    // The converter must reject overflow even without the IR verifier.
    pm.enableVerifier(false);
    pm.addPass(createQCOToJeff());
    if (width == 256) {
      EXPECT_TRUE(failed(pm.run(*program)));
      continue;
    }
    ASSERT_TRUE(succeeded(pm.run(*program)));
    ASSERT_TRUE(succeeded(verify(*program)));
    program = deserialize(context.get(), serialize(*program));
    ASSERT_TRUE(program);
    ASSERT_TRUE(succeeded(convertJeffToQCO(*program)));
    EXPECT_TRUE(succeeded(qco::verifyLinearity(*program)));
  }
}

TEST_F(JeffRoundTripTest, RoundTripsSwapAtBinaryControlLimit) {
  for (size_t controls : {255U, 256U}) {
    SCOPED_TRACE(controls);
    auto program = qco::QCOProgramBuilder::build(
        context.get(), [&](qco::QCOProgramBuilder& builder) {
          SmallVector<Value> inputs;
          for (size_t i = 0; i < controls; ++i) {
            inputs.push_back(builder.x(builder.allocQubit()));
          }
          auto first = builder.allocQubit();
          auto second = builder.x(builder.allocQubit());
          // A live clean qubit keeps the wide decomposition linear in width.
          builder.allocQubit();
          auto [unused, targets] =
              builder.ctrl(inputs, {first, second}, [&](ValueRange args) {
                auto [a, b] = builder.swap(args[0], args[1]);
                return SmallVector{a, b};
              });
          return measureToRegister(builder, targets.take_front());
        });
    ASSERT_TRUE(program);
    PassManager pm(context.get());
    pm.addPass(createQCOToJeff());
    ASSERT_TRUE(succeeded(pm.run(*program)));
    ASSERT_EQ(llvm::range_size(program->lookupSymbol<func::FuncOp>("main")
                                   .getOps<mlir::jeff::SwapOp>()),
              controls == 255U ? 1U : 0U);
    program = deserialize(context.get(), serialize(*program));
    ASSERT_TRUE(program);
    ASSERT_TRUE(succeeded(convertJeffToQCO(*program)));
    ASSERT_TRUE(succeeded(qco::verifyLinearity(*program)));
    auto counts = qco::sample(mlir::mqt::getEntryPoint(*program), /*shots=*/8,
                              /*seed=*/17);
    ASSERT_TRUE(succeeded(counts));
    EXPECT_EQ(counts->size(), 1U);
    EXPECT_EQ((*counts)["1"], 8U);
  }
}

TEST_F(JeffRoundTripTest, PreservesControlledXZWireOrder) {
  auto program = parseSourceString<ModuleOp>(R"mlir(
    module attributes {jeff.entrypoint = 0 : ui16} {
      func.func @main() -> (i1, i1, i1) {
        %x = jeff.qubit_alloc : !jeff.qubit
        %z = jeff.qubit_alloc : !jeff.qubit
        %c = jeff.qubit_alloc : !jeff.qubit
        %one = jeff.x {is_adjoint = false, num_ctrls = 0 : i8, power = 1 : i8} %c : !jeff.qubit
        %pi = jeff.float_const64(3.141592653589793) : f64
        %a:2, %b = jeff.ppr(%pi, [1, 3]) {is_adjoint = false, num_ctrls = 1 : i8, power = 1 : i8} %x, %z ctrls(%one) : !jeff.qubit, !jeff.qubit ctrls !jeff.qubit
        %r = jeff.qubit_measure %a#0 : i1
        %s = jeff.qubit_measure %a#1 : i1
        %t = jeff.qubit_measure %b : i1
        return %r, %s, %t : i1, i1, i1
      }
    })mlir",
                                             context.get());
  ASSERT_TRUE(program);
  ASSERT_TRUE(succeeded(convertJeffToQCO(*program)));
  ASSERT_TRUE(succeeded(qco::verifyLinearity(*program)));
  auto histogram =
      qco::sample(program->lookupSymbol<func::FuncOp>("main"), 16, 17);
  ASSERT_TRUE(succeeded(histogram));
  EXPECT_EQ(histogram->at("101"), 16);
  EXPECT_TRUE(succeeded(convertQCOToJeff(*program)));
}

TEST_F(JeffRoundTripTest, KeepsWideCustomAndPauliProductGatesCompact) {
  auto program = qco::QCOProgramBuilder::build(
      context.get(), [](qco::QCOProgramBuilder& builder) {
        SmallVector<Value> inputs;
        for (size_t i = 0; i < 255; ++i) {
          inputs.push_back(builder.allocQubit());
        }
        auto first = builder.allocQubit();
        auto second = builder.allocQubit();
        auto [controls, targets] =
            builder.ctrl(inputs, {first, second}, [&](ValueRange args) {
              auto [a, b] = builder.dcx(args[0], args[1]);
              return SmallVector{a, b};
            });
        auto [nextControls, rotated] =
            builder.ctrl(controls, targets, [&](ValueRange args) {
              auto [a, b] = builder.rxx(0.25, args[0], args[1]);
              return SmallVector{a, b};
            });
        auto [lastControls, output] =
            builder.ctrl(nextControls, rotated, [&](ValueRange args) {
              return llvm::to_vector(
                  builder.inv(args, [&](ValueRange inverseArgs) {
                    auto [a, b] =
                        builder.rxx(0.5, inverseArgs[0], inverseArgs[1]);
                    return SmallVector{a, b};
                  }));
            });
        SmallVector<Value> wideControls(lastControls);
        wideControls.push_back(builder.allocQubit());
        builder.allocQubit();
        auto [unused, swapped] =
            builder.ctrl(wideControls, output, [&](ValueRange args) {
              auto [a, b] = builder.swap(args[0], args[1]);
              return SmallVector{a, b};
            });
        return measureToRegister(builder, swapped);
      });
  ASSERT_TRUE(program);
  ASSERT_TRUE(succeeded(convertQCOToJeff(*program)));
  program = deserialize(context.get(), serialize(*program));
  ASSERT_TRUE(program);
  auto main = program->lookupSymbol<func::FuncOp>("main");
  auto custom = main.getOps<mlir::jeff::CustomOp>();
  auto ppr = main.getOps<mlir::jeff::PPROp>();
  auto dcx = llvm::find_if(
      custom, [](mlir::jeff::CustomOp op) { return op.getName() == "dcx"; });
  ASSERT_NE(dcx, custom.end());
  ASSERT_EQ(llvm::range_size(ppr), 2U);
  EXPECT_EQ((*dcx).getNumCtrls(), 255U);
  for (auto op : ppr) {
    EXPECT_EQ(op.getNumCtrls(), 255U);
  }
}

TEST_F(JeffRoundTripTest, RejectsOversizedNestedControlOnUnsupportedGate) {
  auto program = qco::QCOProgramBuilder::build(
      context.get(), [](qco::QCOProgramBuilder& builder) {
        SmallVector<Value> inputs;
        for (size_t i = 0; i < 257; ++i) {
          inputs.push_back(builder.allocQubit());
        }
        ValueRange wires(inputs);
        auto [unused, targets] = builder.ctrl(
            wires.take_front(1), wires.drop_front(1), [&](ValueRange args) {
              auto [controls, target] =
                  builder.ctrl(args.drop_back(), args.back(),
                               [&](Value input) { return builder.h(input); });
              SmallVector<Value> results(controls);
              results.push_back(target);
              return results;
            });
        return measureToRegister(builder, targets.take_back());
      });
  ASSERT_TRUE(program);
  bool diagnosed = false;
  ScopedDiagnosticHandler handler(context.get(), [&](Diagnostic& diagnostic) {
    diagnosed |=
        diagnostic.str().find("control count exceeds") != std::string::npos;
    return success();
  });
  PassManager pm(context.get());
  pm.addPass(createQCOToJeff());
  EXPECT_TRUE(failed(pm.run(*program)));
  EXPECT_TRUE(diagnosed);
}

TEST(JeffRoundTripRegressionTest, PreservesPhaseOfControlledFunctionCall) {
  DialectRegistry registry;
  registry.insert<mlir::mqt::MQTDialect, arith::ArithDialect, func::FuncDialect,
                  qco::QCODialect, mlir::jeff::JeffDialect>();
  MLIRContext context(registry);
  auto moduleOp = parseSourceString<ModuleOp>(R"mlir(module {
    func.func private @phased_x(%q: !qco.qubit) -> !qco.qubit
        attributes {mqt.unitary} {
      %phase = arith.constant 0.25 : f64
      qco.gphase(%phase)
      %out = qco.call @flip(%q) : (!qco.qubit) -> !qco.qubit
      return %out : !qco.qubit
    }
    func.func private @flip(%q: !qco.qubit) -> !qco.qubit
        attributes {mqt.unitary} {
      %out = qco.x %q : !qco.qubit
      return %out : !qco.qubit
    }
    func.func @main() attributes {mqt.entry_point} {
      %control = qco.alloc : !qco.qubit
      %target = qco.alloc : !qco.qubit
      %c, %q = qco.ctrl(%control) targets(%arg = %target) {
        %out = qco.call @phased_x(%arg) : (!qco.qubit) -> !qco.qubit
        qco.yield %out : !qco.qubit
      } : ({!qco.qubit}, {!qco.qubit})
      qco.sink %c : !qco.qubit
      qco.sink %q : !qco.qubit
      return
    }
  })mlir",
                                              &context);
  ASSERT_TRUE(moduleOp);
  ASSERT_TRUE(succeeded(verify(*moduleOp)));
  ASSERT_TRUE(succeeded(convertQCOToJeff(*moduleOp)));
  EXPECT_TRUE(succeeded(verify(*moduleOp)));
  auto main = moduleOp->lookupSymbol<func::FuncOp>("main");
  ASSERT_TRUE(main);
  auto phases = llvm::to_vector(main.getOps<mlir::jeff::R1Op>());
  ASSERT_EQ(phases.size(), 1);
  auto angle =
      phases.front().getRotation().getDefiningOp<mlir::jeff::FloatConst64Op>();
  ASSERT_TRUE(angle);
  EXPECT_DOUBLE_EQ(angle.getVal().convertToDouble(), 0.25);
  EXPECT_EQ(phases.front().getNumCtrls(), 0);
  EXPECT_FALSE(phases.front().getIsAdjoint());
  auto gates = llvm::to_vector(main.getOps<mlir::jeff::XOp>());
  ASSERT_EQ(gates.size(), 1);
  EXPECT_EQ(gates.front().getNumCtrls(), 1);
  EXPECT_TRUE(main.getOps<func::CallOp>().empty());
  auto restored = deserialize(&context, serialize(*moduleOp).asPtr());
  ASSERT_TRUE(restored);
  EXPECT_TRUE(succeeded(verify(*restored)));
}

TEST(JeffRoundTripRegressionTest, RejectsInvalidJeffModuleMetadata) {
  DialectRegistry registry;
  registry.insert<mlir::mqt::MQTDialect, func::FuncDialect,
                  mlir::jeff::JeffDialect, qco::QCODialect>();
  MLIRContext context(registry);
  context.loadAllAvailableDialects();
  OpBuilder builder(&context);

  const auto rejects = [&](const ArrayRef<NamedAttribute> attributes,
                           const StringRef expected) {
    OwningOpRef moduleOp = ModuleOp::create(builder.getUnknownLoc());
    (*moduleOp)->setAttrs(builder.getDictionaryAttr(attributes));
    bool sawExpectedDiagnostic = false;
    ScopedDiagnosticHandler handler(&context, [&](Diagnostic& diagnostic) {
      std::string message;
      llvm::raw_string_ostream stream(message);
      diagnostic.print(stream);
      sawExpectedDiagnostic |= StringRef(message).contains(expected);
      return success();
    });
    EXPECT_TRUE(failed(convertJeffToQCO(*moduleOp)));
    EXPECT_TRUE(sawExpectedDiagnostic);
  };

  const auto uint16Type = builder.getIntegerType(16, false);
  const auto entryPoint = builder.getNamedAttr(
      "jeff.entrypoint", builder.getIntegerAttr(uint16Type, 0));
  rejects({}, "requires an unsigned integer 'jeff.entrypoint' attribute");
  rejects(
      {builder.getNamedAttr("jeff.entrypoint", builder.getStringAttr("main"))},
      "requires an unsigned integer 'jeff.entrypoint' attribute");
  rejects(
      {builder.getNamedAttr("jeff.entrypoint", builder.getI16IntegerAttr(0))},
      "requires an unsigned integer 'jeff.entrypoint' attribute");
  rejects({entryPoint}, "'jeff.entrypoint' function index is out of bounds");
  rejects(
      {
          builder.getNamedAttr("jeff.entrypoint",
                               builder.getIntegerAttr(uint16Type, 1)),
      },
      "'jeff.entrypoint' function index is out of bounds");
}

TEST(JeffRoundTripRegressionTest, PreservesVoidEntryPoint) {
  DialectRegistry registry;
  registry.insert<mlir::mqt::MQTDialect, arith::ArithDialect, cbit::CBitDialect,
                  func::FuncDialect, mlir::jeff::JeffDialect, qco::QCODialect,
                  scf::SCFDialect>();
  MLIRContext context(registry);
  context.loadAllAvailableDialects();
  OpBuilder builder(&context);
  auto loc = builder.getUnknownLoc();
  OwningOpRef program = ModuleOp::create(loc);
  (*program)->setAttr(
      "jeff.entrypoint",
      builder.getIntegerAttr(builder.getIntegerType(16, false), 0));
  (*program)->setAttr("jeff.strings",
                      builder.getArrayAttr({builder.getStringAttr("main")}));

  auto main = func::FuncOp::create(builder, loc, "main",
                                   builder.getFunctionType({}, {}));
  program->push_back(main);
  auto* block = main.addEntryBlock();
  builder.setInsertionPointToEnd(block);
  arith::ConstantIntOp::create(builder, loc, 1, 1);
  func::ReturnOp::create(builder, loc);

  ASSERT_TRUE(succeeded(convertJeffToQCO(*program)));
  EXPECT_TRUE(succeeded(verify(*program)));
  EXPECT_EQ(main.getFunctionType(), builder.getFunctionType({}, {}));
  auto returnOp = cast<func::ReturnOp>(block->getTerminator());
  EXPECT_EQ(returnOp.getNumOperands(), 0);
}

TEST(JeffRoundTripRegressionTest, RestoresEntryPointWithObservableResults) {
  DialectRegistry registry;
  registry.insert<mlir::mqt::MQTDialect, arith::ArithDialect, cbit::CBitDialect,
                  func::FuncDialect, mlir::jeff::JeffDialect,
                  memref::MemRefDialect, qco::QCODialect, scf::SCFDialect>();
  MLIRContext context(registry);
  context.loadAllAvailableDialects();
  auto program = ::mqt::test::buildMLIRProgram(
      &context, MQT_NAMED_BUILDER(qco::singleMeasurementToSingleBit));
  ASSERT_TRUE(program);
  ASSERT_TRUE(succeeded(convertQCOToJeff(*program)));
  auto jeffMain = program->lookupSymbol<func::FuncOp>("main");
  ASSERT_TRUE(jeffMain);
  auto jeffReturn =
      cast<func::ReturnOp>(jeffMain.getBody().front().getTerminator());
  ASSERT_EQ(jeffReturn.getNumOperands(), 1);
  auto bits =
      jeffReturn.getOperand(0).getDefiningOp<mlir::jeff::IntArrayCreateOp>();
  ASSERT_TRUE(bits);
  ASSERT_EQ(bits.getInArray().size(), 1U);
  EXPECT_TRUE(
      bits.getInArray().front().getDefiningOp<mlir::jeff::QubitMeasureOp>());

  ASSERT_TRUE(succeeded(convertJeffToQCO(*program)));
  auto main = program->lookupSymbol<func::FuncOp>("main");
  ASSERT_TRUE(main);
  EXPECT_TRUE(mlir::mqt::isEntryPoint(main));
  auto cregType = cbit::RegisterType::get(&context, 1);
  ASSERT_EQ(main.getFunctionType().getNumResults(), 1);
  EXPECT_EQ(main.getFunctionType().getResult(0), cregType);
  auto returnOp = cast<func::ReturnOp>(main.getBody().front().getTerminator());
  ASSERT_EQ(returnOp.getNumOperands(), 1);
  EXPECT_EQ(returnOp.getOperand(0).getType(), cregType);
}

TEST_F(JeffRoundTripTest, CapturesMeasurementBeforeItsWireIsReleased) {
  auto program = parseSourceString<ModuleOp>(R"mlir(
    func.func @main() -> !cbit.reg<1> attributes {mqt.entry_point} {
      %q = qco.alloc : !qco.qubit
      %one = qco.x %q : !qco.qubit
      %wire, %bit = qco.measure %one : !qco.qubit
      %out = cbit.alloc(#cbit.init<zero>) : !cbit.reg<1>
      %idx = arith.constant 0 : index
      scf.if %bit {
        cbit.store %bit, %out[%idx] : !cbit.reg<1>
      }
      qco.sink %wire : !qco.qubit
      return %out : !cbit.reg<1>
    }
  )mlir",
                                             context.get());
  ASSERT_TRUE(program);
  ASSERT_TRUE(succeeded(convertQCOToJeff(*program)));
  program = deserialize(context.get(), serialize(*program));
  ASSERT_TRUE(program);
  ASSERT_TRUE(succeeded(convertJeffToQCO(*program)));
  ASSERT_TRUE(succeeded(qco::verifyLinearity(*program)));
  auto counts = qco::sample(mlir::mqt::getEntryPoint(*program), 1, 1);
  ASSERT_TRUE(succeeded(counts));
  EXPECT_EQ(counts->at("1"), 1);
}

TEST_F(JeffRoundTripTest, CompactsReadoutInResultOrder) {
  auto program = qco::QCOProgramBuilder::build(
      context.get(), [](qco::QCOProgramBuilder& b) {
        auto q = b.allocQubitRegister(2);
        auto c = b.allocClassicalBitRegister(3);
        auto measured = b.measure(b.x(q[1]), c, 2).first;
        b.measure(b.x(measured), c, 0);
        b.measure(q[0], c, 1);
        return c;
      });
  ASSERT_TRUE(program);
  ASSERT_TRUE(succeeded(convertQCOToJeff(*program)));
  auto main = program->lookupSymbol<func::FuncOp>("main");
  EXPECT_TRUE(main.getOps<mlir::jeff::QuregAllocOp>().empty());
  EXPECT_TRUE(
      llvm::hasSingleElement(main.getOps<mlir::jeff::QubitMeasureNDOp>()));
  EXPECT_EQ(llvm::range_size(main.getOps<mlir::jeff::QubitMeasureOp>()), 2U);
  EXPECT_TRUE(
      llvm::hasSingleElement(main.getOps<mlir::jeff::IntArrayCreateOp>()));
  program = deserialize(context.get(), serialize(*program));
  ASSERT_TRUE(program);
  ASSERT_TRUE(succeeded(convertJeffToQCO(*program)));
  ASSERT_TRUE(succeeded(qco::verifyLinearity(*program)));
  auto counts = qco::sample(mlir::mqt::getEntryPoint(*program), 1, 1);
  ASSERT_TRUE(succeeded(counts));
  EXPECT_EQ(counts->at("100"), 1);
}

TEST_F(JeffRoundTripTest, RotatesRegisterAtRuntimeSplitPosition) {
  context->loadDialect<qtensor::QTensorDialect>();
  auto program = parseSourceString<ModuleOp>(R"mlir(
    func.func @main(%cut: i32) -> !cbit.reg<1> attributes {mqt.entry_point} {
      %n = arith.constant 3 : index
      %zero = arith.constant 0 : index
      %slot = arith.constant 1 : index
      %i = arith.index_cast %cut : i32 to index
      %reg = qtensor.alloc(%n) : tensor<3x!qco.qubit>
      %rest, %q = qtensor.extract %reg[%zero] : tensor<3x!qco.qubit>
      %one = qco.x %q : !qco.qubit
      %marked = qtensor.insert %one into %rest[%zero] : tensor<3x!qco.qubit>
      %a, %b = qtensor.split %marked[%i] : tensor<3x!qco.qubit> -> tensor<?x!qco.qubit>, tensor<?x!qco.qubit>
      %rotated = qtensor.join %b, %a : (tensor<?x!qco.qubit>, tensor<?x!qco.qubit>) -> tensor<?x!qco.qubit>
      %tail, %second = qtensor.extract %rotated[%slot] : tensor<?x!qco.qubit>
      %out, %bit = qco.measure %second : !qco.qubit
      %all = qtensor.insert %out into %tail[%slot] : tensor<?x!qco.qubit>
      qtensor.dealloc %all : tensor<?x!qco.qubit>
      %bits = cbit.alloc(#cbit.init<zero>) : !cbit.reg<1>
      cbit.store %bit, %bits[%zero] : !cbit.reg<1>
      return %bits : !cbit.reg<1>
    })mlir",
                                             context.get());
  ASSERT_TRUE(program);
  ASSERT_TRUE(succeeded(convertQCOToJeff(*program)));
  program = deserialize(context.get(), serialize(*program));
  ASSERT_TRUE(program);
  ASSERT_TRUE(succeeded(convertJeffToQCO(*program)));
  ASSERT_TRUE(succeeded(qco::verifyLinearity(*program)));
  auto main = program->lookupSymbol<func::FuncOp>("main");
  for (int cut : {-1, 0, 1, 2, 3, 4}) {
    SCOPED_TRACE(cut);
    qco::DDArgumentBindings args;
    args[main.getArgument(0)] = Builder(context.get()).getI32IntegerAttr(cut);
    auto counts = qco::sample(main, 1, 1, args);
    if (cut < 0 || cut > 3) {
      EXPECT_TRUE(failed(counts));
    } else {
      ASSERT_TRUE(succeeded(counts));
      EXPECT_EQ(counts->at(cut == 2 ? "1" : "0"), 1);
    }
  }
}

TEST_F(JeffRoundTripTest, PreservesRegisterOrderWhenExtractingInReverse) {
  auto program = qco::QCOProgramBuilder::build(
      context.get(), [](qco::QCOProgramBuilder& b) {
        auto [rest, high] = b.qtensorExtract(b.qtensorAlloc(2), 1);
        auto [empty, low] = b.qtensorExtract(rest, 0);
        auto reg = b.qtensorInsert(b.x(high), empty, 1);
        b.qtensorDealloc(b.qtensorInsert(b.z(low), reg, 0));
        return SmallVector<Value>{};
      });
  ASSERT_TRUE(program);
  ASSERT_TRUE(succeeded(convertQCOToJeff(*program)));
  program = deserialize(context.get(), serialize(*program));
  ASSERT_TRUE(program);
  ASSERT_TRUE(succeeded(convertJeffToQCO(*program)));
  auto counts = qco::sample(mlir::mqt::getEntryPoint(*program), 1, 1);
  ASSERT_TRUE(succeeded(counts));
  EXPECT_EQ(counts->at("10"), 1);
}

TEST_F(JeffRoundTripTest, ReleasesUnknownStatesWithoutAssumingZero) {
  auto program = qco::QCOProgramBuilder::build(
      context.get(), [](qco::QCOProgramBuilder& b) {
        b.sink(b.x(b.allocQubit()));
        auto reg = b.qtensorAlloc(2);
        auto [rest, q] = b.qtensorExtract(reg, 1);
        b.qtensorDealloc(b.qtensorInsert(b.x(q), rest, 1));
        return SmallVector<Value>{};
      });
  ASSERT_TRUE(program);
  ASSERT_TRUE(succeeded(convertQCOToJeff(*program)));
  auto main = program->lookupSymbol<func::FuncOp>("main");
  EXPECT_TRUE(llvm::hasSingleElement(main.getOps<mlir::jeff::QubitFreeOp>()));
  EXPECT_TRUE(llvm::hasSingleElement(main.getOps<mlir::jeff::QuregFreeOp>()));
  program = deserialize(context.get(), serialize(*program));
  ASSERT_TRUE(program);
  ASSERT_TRUE(succeeded(convertJeffToQCO(*program)));
  EXPECT_TRUE(succeeded(qco::verifyLinearity(*program)));
}

TEST(JeffRoundTripRegressionTest, ConvertsJeffBitArraysDirectlyToCBit) {
  DialectRegistry registry;
  registry.insert<mlir::mqt::MQTDialect, arith::ArithDialect, cbit::CBitDialect,
                  func::FuncDialect, mlir::jeff::JeffDialect, qco::QCODialect,
                  scf::SCFDialect>();
  MLIRContext context(registry);
  context.loadAllAvailableDialects();
  auto program =
      ::mqt::test::buildMLIRProgram(&context, MQT_NAMED_BUILDER(whileWithRead));
  ASSERT_TRUE(program);
  ASSERT_TRUE(succeeded(convertQCOToJeff(*program)));

  auto data = serialize(*program);
  program = deserialize(&context, data);
  ASSERT_TRUE(program);
  ASSERT_TRUE(succeeded(convertJeffToQCO(*program)));
  ASSERT_TRUE(succeeded(verify(*program)));

  size_t allocations = 0;
  size_t loads = 0;
  size_t stores = 0;
  bool hasI1Tensor = false;
  program->walk([&](Operation* op) {
    allocations += isa<cbit::AllocOp>(op);
    loads += isa<cbit::LoadOp>(op);
    stores += isa<cbit::StoreOp>(op);
    hasI1Tensor |= llvm::any_of(op->getResultTypes(), [](Type type) {
      const auto tensorType = dyn_cast<RankedTensorType>(type);
      return tensorType && tensorType.getElementType().isInteger(1);
    });
  });

  EXPECT_EQ(allocations, 1);
  EXPECT_GE(loads, 1);
  EXPECT_GE(stores, 1);
  EXPECT_FALSE(hasI1Tensor);
}

TEST(JeffRoundTripRegressionTest, ConvertsBitArrayCreationAndLength) {
  MLIRContext context;
  context.loadDialect<cbit::CBitDialect, qco::QCODialect, arith::ArithDialect,
                      func::FuncDialect, mlir::jeff::JeffDialect>();
  auto program = parseSourceString<ModuleOp>(R"mlir(
    module attributes {jeff.entrypoint = 0 : ui16, jeff.strings = ["main"]} {
      func.func @main() -> tensor<3xi1> {
        %false = jeff.int_const1(false) : i1
        %true = jeff.int_const1(true) : i1
        %bits = jeff.int_array_create %true, %false, %true
            : i1, i1, i1 -> tensor<3xi1>
        %length = jeff.int_array_length %bits : tensor<3xi1> -> i32
        return %bits : tensor<3xi1>
      }
    }
  )mlir",
                                             &context);
  ASSERT_TRUE(program);
  ASSERT_TRUE(succeeded(verify(*program)));
  ASSERT_TRUE(succeeded(convertJeffToQCO(*program)));
  ASSERT_TRUE(succeeded(verify(*program)));
  auto main = program->lookupSymbol<func::FuncOp>("main");
  auto returned = cast<func::ReturnOp>(main.getBody().front().getTerminator());
  ASSERT_EQ(returned.getNumOperands(), 1);
  EXPECT_EQ(returned.getOperand(0).getType(),
            cbit::RegisterType::get(&context, 3));
  bool hasLength = false;
  for (auto constant : main.getOps<arith::ConstantIntOp>()) {
    if (constant.getType().isInteger(32)) {
      EXPECT_EQ(constant.value(), 3);
      hasLength = true;
    }
  }
  EXPECT_TRUE(hasLength);
  auto histogram = qco::sample(main, 1, 1);
  ASSERT_TRUE(succeeded(histogram));
  EXPECT_EQ(histogram->at("101"), 1);
}

TEST(JeffRoundTripRegressionTest, RejectsInvalidBitArrayCreation) {
  MLIRContext context;
  context.loadDialect<func::FuncDialect, mlir::jeff::JeffDialect>();
  for (const auto& [expression, expectedDiagnostic] : {
           std::pair{"jeff.int_array_const1([true, false]) : tensor<3xi1>",
                     "element count must match"},
           std::pair{"jeff.int_array_create %true, %true : i1, i1 -> "
                     "tensor<3xi1>",
                     "element count must match"},
           std::pair{"jeff.int_array_create %byte, %true, %true : i8, i1, i1 "
                     "-> tensor<3xi1>",
                     "CBit arrays require i1 elements"},
       }) {
    SCOPED_TRACE(expression);
    const auto source = std::string(R"mlir(
      module attributes {jeff.entrypoint = 0 : ui16, jeff.strings = ["main"]} {
        func.func @main() -> tensor<3xi1> {
          %true = jeff.int_const1(true) : i1
          %byte = jeff.int_const8(1) : i8
          %bits = )mlir") +
                        expression + R"mlir(
          return %bits : tensor<3xi1>
        }
      }
    )mlir";
    auto program = parseSourceString<ModuleOp>(source, &context);
    ASSERT_TRUE(program);
    ASSERT_TRUE(succeeded(verify(*program)));
    std::string before;
    llvm::raw_string_ostream beforeStream(before);
    program->print(beforeStream);
    bool diagnosed = false;
    ScopedDiagnosticHandler handler(&context, [&](Diagnostic& diagnostic) {
      diagnosed |=
          diagnostic.str().find(expectedDiagnostic) != std::string::npos;
      return success();
    });
    EXPECT_TRUE(failed(convertJeffToQCO(*program)));
    EXPECT_TRUE(diagnosed);
    EXPECT_TRUE(succeeded(verify(*program)));
    std::string after;
    llvm::raw_string_ostream afterStream(after);
    program->print(afterStream);
    EXPECT_EQ(after, before);
  }
}

TEST(JeffRoundTripRegressionTest, RejectsNumericArraysOfAnotherLength) {
  MLIRContext context;
  context.loadDialect<func::FuncDialect, mlir::jeff::JeffDialect>();
  for (const auto& [literal, type] : {
           std::pair{"jeff.int_array_const8([1, 2])", "tensor<3xi8>"},
           std::pair{"jeff.int_array_const16([1, 2, 3, 4])", "tensor<3xi16>"},
           std::pair{"jeff.int_array_const32([1])", "tensor<3xi32>"},
           std::pair{"jeff.int_array_const64([1, 2])", "tensor<3xi64>"},
           std::pair{"jeff.float_array_const32([1.0, 2.0])", "tensor<3xf32>"},
           std::pair{"jeff.float_array_const64([1.0])", "tensor<3xf64>"},
       }) {
    SCOPED_TRACE(literal);
    const auto source = llvm::formatv(R"mlir(
      module attributes {{jeff.entrypoint = 0 : ui16, jeff.strings = ["main"]} {{
        func.func @main() -> {1} {{
          %array = {0} : {1}
          return %array : {1}
        }
      }
    )mlir",
                                      literal, type)
                            .str();
    auto program = parseSourceString<ModuleOp>(source, &context);
    ASSERT_TRUE(program);
    std::string diagnostic;
    ScopedDiagnosticHandler handler(&context, [&](Diagnostic& error) {
      diagnostic += error.str();
      return success();
    });
    EXPECT_TRUE(failed(convertJeffToQCO(*program)));
    EXPECT_NE(diagnostic.find("element count must match"), std::string::npos)
        << diagnostic;
  }
}

TEST(JeffRoundTripRegressionTest, KeepsWiderIntegerArraysAsTensors) {
  MLIRContext context;
  context.loadDialect<func::FuncDialect, mlir::jeff::JeffDialect>();
  auto program = parseSourceString<ModuleOp>(R"mlir(
    module attributes {jeff.entrypoint = 0 : ui16, jeff.strings = ["main"]} {
      func.func @main() -> tensor<3xi8> {
        %bits = jeff.int_array_const8([1, 2, 3]) : tensor<3xi8>
        return %bits : tensor<3xi8>
      }
    }
  )mlir",
                                             &context);
  ASSERT_TRUE(program);
  ASSERT_TRUE(succeeded(verify(*program)));
  ASSERT_TRUE(succeeded(convertJeffToQCO(*program)));
  ASSERT_TRUE(succeeded(verify(*program)));
  auto main = program->lookupSymbol<func::FuncOp>("main");
  auto returned = cast<func::ReturnOp>(main.getBody().front().getTerminator());
  auto constant = returned.getOperand(0).getDefiningOp<arith::ConstantOp>();
  ASSERT_TRUE(constant);
  const auto elements = cast<DenseIntElementsAttr>(constant.getValue());
  EXPECT_EQ(elements.getType(),
            RankedTensorType::get({3}, IntegerType::get(&context, 8)));
  EXPECT_EQ(llvm::to_vector(elements.getValues<int8_t>()),
            (SmallVector<int8_t>{1, 2, 3}));
}

TEST(JeffRoundTripRegressionTest, PreservesLiveOldArrayValues) {
  MLIRContext context;
  context.loadDialect<cbit::CBitDialect, qco::QCODialect, arith::ArithDialect,
                      func::FuncDialect, mlir::jeff::JeffDialect>();
  auto program = parseSourceString<ModuleOp>(R"mlir(
    module attributes {jeff.entrypoint = 0 : ui16, jeff.strings = ["main"],
      jeff.tool = "test", jeff.toolVersion = "1", jeff.version = 0 : ui16,
      jeff.versionMinor = 3 : ui16, jeff.versionPatch = 0 : ui16} {
      func.func @main() -> (tensor<1xi1>, tensor<1xi1>) {
        %size = jeff.int_const32(1) : i32
        %index = jeff.int_const32(0) : i32
        %true = jeff.int_const1(true) : i1
        %old = jeff.int_array_zero(%size) : tensor<1xi1>
        %new = jeff.int_array_set_index(%index) %old %true
            : i32, tensor<1xi1>, i1 -> tensor<1xi1>
        return %old, %new : tensor<1xi1>, tensor<1xi1>
      }
    }
  )mlir",
                                             &context);
  ASSERT_TRUE(program);
  auto bytes = serialize(*program);
  program = deserialize(&context, bytes);
  ASSERT_TRUE(program);
  ASSERT_TRUE(succeeded(convertJeffToQCO(*program)));
  ASSERT_TRUE(succeeded(verify(*program)));
  auto histogram =
      qco::sample(program->lookupSymbol<func::FuncOp>("main"), 1, 1);
  ASSERT_TRUE(succeeded(histogram));
  EXPECT_EQ(histogram->at("10"), 1);
}

TEST_F(JeffRoundTripTest, PreservesArrayAfterUpdatingForwardedSwitchResult) {
  auto program = parseSourceString<ModuleOp>(R"mlir(
    module attributes {jeff.entrypoint = 0 : ui16, jeff.strings = ["main"]} {
      func.func @main() -> (tensor<2xi1>, tensor<2xi1>) {
        %initial = jeff.int_array_const1([true, false]) : tensor<2xi1>
        %false = jeff.int_const1(false) : i1
        %selected = jeff.switch (%false, %initial) : (i1, tensor<2xi1>) -> (tensor<2xi1>)
        case 0 args(%input) {
          %zero = jeff.int_const32(0) : i32
          %one = jeff.int_const32(1) : i32
          %out = jeff.for %i = %zero to %one step %one args(%array = %input)
              -> (tensor<2xi1>) : i32 {
            jeff.yield %array : tensor<2xi1>
          }
          jeff.yield %out : tensor<2xi1>
        }
        default args(%input) {
          jeff.yield %input : tensor<2xi1>
        }
        %index = jeff.int_const32(0) : i32
        %updated = jeff.int_array_set_index(%index) %selected %false
            : i32, tensor<2xi1>, i1 -> tensor<2xi1>
        return %updated, %initial : tensor<2xi1>, tensor<2xi1>
      }
    })mlir",
                                             context.get());
  ASSERT_TRUE(program);
  ASSERT_TRUE(succeeded(convertJeffToQCO(*program)));
  ASSERT_TRUE(succeeded(verify(*program)));
  auto counts = qco::sample(mlir::mqt::getEntryPoint(*program), 1, 1);
  ASSERT_TRUE(succeeded(counts));
  ASSERT_EQ(counts->size(), 1U);
  EXPECT_EQ(counts->begin()->first, "0100");
}

TEST(JeffRoundTripRegressionTest,
     ReadsAndWritesRegistersInsideConvertedRegions) {
  MLIRContext context;
  context.loadDialect<cbit::CBitDialect, qco::QCODialect, arith::ArithDialect,
                      scf::SCFDialect, func::FuncDialect,
                      mlir::jeff::JeffDialect>();
  auto program = parseSourceString<ModuleOp>(R"mlir(module {
    func.func @main() -> !cbit.reg<3> attributes {mqt.entry_point} {
      %q = qco.alloc : !qco.qubit
      %remaining, %choose = qco.measure %q : !qco.qubit
      qco.sink %remaining : !qco.qubit
      %reg = cbit.alloc(#cbit.init<zero>) : !cbit.reg<3>
      %initial = arith.constant 5 : i3
      cbit.write %initial, %reg : i3, !cbit.reg<3>
      %true = arith.constant true
      %false = arith.constant false
      %done = scf.while (%again = %true) : (i1) -> i1 {
        scf.if %again {
          scf.if %choose {
            cbit.write %initial, %reg : i3, !cbit.reg<3>
            %old = cbit.read %reg : !cbit.reg<3> -> i3
            %one = arith.constant 1 : i3
            %next = arith.xori %old, %one : i3
            cbit.write %next, %reg : i3, !cbit.reg<3>
          } else {
            cbit.write %initial, %reg : i3, !cbit.reg<3>
            %old = cbit.read %reg : !cbit.reg<3> -> i3
            %three = arith.constant 3 : i3
            %next = arith.xori %old, %three : i3
            cbit.write %next, %reg : i3, !cbit.reg<3>
          }
        }
        scf.condition(%again) %false : i1
      } do {
      ^bb0(%next: i1):
        scf.yield %next : i1
      }
      return %reg : !cbit.reg<3>
    }
  })mlir",
                                             &context);
  ASSERT_TRUE(program);
  ASSERT_TRUE(succeeded(convertQCOToJeff(*program)));
  ASSERT_TRUE(succeeded(verify(*program)));
  auto bytes = serialize(*program);
  program = deserialize(&context, bytes);
  ASSERT_TRUE(program);
  ASSERT_TRUE(succeeded(convertJeffToQCO(*program)));
  auto counts = qco::sample(program->lookupSymbol<func::FuncOp>("main"), 1, 1);
  ASSERT_TRUE(succeeded(counts));
  EXPECT_EQ(counts->at("110"), 1);
}

TEST_F(JeffRoundTripTest, UpdatesCapturedRegisterAcrossNestedLoops) {
  auto program = parseSourceString<ModuleOp>(R"mlir(
    func.func @main() -> !cbit.reg<2> attributes {mqt.entry_point} {
      %out = cbit.alloc(#cbit.init<zero>) : !cbit.reg<2>
      %zero = arith.constant 0 : index
      %one = arith.constant 1 : index
      %two = arith.constant 2 : index
      %true = arith.constant true
      %false = arith.constant false
      %outer = scf.while (%again = %true) : (i1) -> i1 {
        scf.condition(%again) %again : i1
      } do {
      ^bb0(%start: i1):
        %inner = scf.while (%next = %start, %bit = %true) : (i1, i1) -> i1 {
          scf.condition(%next) %bit : i1
        } do {
        ^bb0(%value: i1):
          scf.for %i = %zero to %two step %one {
            cbit.store %value, %out[%i] : !cbit.reg<2>
          }
          scf.yield %false, %false : i1, i1
        }
        scf.yield %false : i1
      }
      return %out : !cbit.reg<2>
    }
  )mlir",
                                             context.get());
  ASSERT_TRUE(program);
  ASSERT_TRUE(succeeded(convertQCOToJeff(*program)));
  program = deserialize(context.get(), serialize(*program));
  ASSERT_TRUE(program);
  ASSERT_TRUE(succeeded(convertJeffToQCO(*program)));
  ASSERT_TRUE(succeeded(verify(*program)));
  auto counts = qco::sample(mlir::mqt::getEntryPoint(*program), 1, 1);
  ASSERT_TRUE(succeeded(counts));
  EXPECT_EQ(counts->at("11"), 1);
}

TEST_F(JeffRoundTripTest, SharesForwardedRegisterWithOriginalAllocation) {
  auto program = parseSourceString<ModuleOp>(R"mlir(
    func.func @main() -> !cbit.reg<3> attributes {mqt.entry_point} {
      %out = cbit.alloc(#cbit.init<zero>) : !cbit.reg<3>
      %zero = arith.constant 0 : index
      %one = arith.constant 1 : index
      %two = arith.constant 2 : index
      %true = arith.constant true
      %result = scf.for %i = %zero to %two step %one
          iter_args(%reg = %out) -> (!cbit.reg<3>) {
        cbit.store %true, %reg[%i] : !cbit.reg<3>
        scf.yield %reg : !cbit.reg<3>
      }
      %bit = cbit.load %out[%zero] : !cbit.reg<3>
      cbit.store %bit, %result[%two] : !cbit.reg<3>
      return %out : !cbit.reg<3>
    }
  )mlir",
                                             context.get());
  ASSERT_TRUE(program);
  for (int round = 0; round < 2; ++round) {
    ASSERT_TRUE(succeeded(convertQCOToJeff(*program)));
    program = deserialize(context.get(), serialize(*program));
    ASSERT_TRUE(program);
    ASSERT_TRUE(succeeded(convertJeffToQCO(*program)));
    auto counts = qco::sample(mlir::mqt::getEntryPoint(*program), 1, 1);
    ASSERT_TRUE(succeeded(counts));
    EXPECT_EQ(counts->at("111"), 1);
  }
}

TEST_F(JeffRoundTripTest, ForwardsRegisterThroughWhileAndBranch) {
  auto program = parseSourceString<ModuleOp>(R"mlir(
    func.func @main() -> !cbit.reg<2> attributes {mqt.entry_point} {
      %out = cbit.alloc(#cbit.init<zero>) : !cbit.reg<2>
      %zero = arith.constant 0 : index
      %one = arith.constant 1 : index
      %true = arith.constant true
      %false = arith.constant false
      %result:2 = scf.while (%again = %true, %r = %out)
          : (i1, !cbit.reg<2>) -> (i1, !cbit.reg<2>) {
        scf.condition(%again) %again, %r : i1, !cbit.reg<2>
      } do {
      ^bb0(%start: i1, %reg: !cbit.reg<2>):
        cbit.store %start, %reg[%zero] : !cbit.reg<2>
        scf.yield %false, %reg : i1, !cbit.reg<2>
      }
      %bit = cbit.load %result#1[%zero] : !cbit.reg<2>
      %selected = scf.if %bit -> (!cbit.reg<2>) {
        cbit.store %bit, %out[%one] : !cbit.reg<2>
        scf.yield %out : !cbit.reg<2>
      } else {
        scf.yield %out : !cbit.reg<2>
      }
      %second = cbit.load %selected[%one] : !cbit.reg<2>
      cbit.store %second, %out[%zero] : !cbit.reg<2>
      return %out : !cbit.reg<2>
    }
  )mlir",
                                             context.get());
  ASSERT_TRUE(program);
  ASSERT_TRUE(succeeded(convertQCOToJeff(*program)));
  program = deserialize(context.get(), serialize(*program));
  ASSERT_TRUE(program);
  ASSERT_TRUE(succeeded(convertJeffToQCO(*program)));
  auto counts = qco::sample(mlir::mqt::getEntryPoint(*program), 1, 1);
  ASSERT_TRUE(succeeded(counts));
  EXPECT_EQ(counts->at("11"), 1);
}

TEST_F(JeffRoundTripTest, MovesLoopBodyWithoutCarriedValues) {
  auto program = parseSourceString<ModuleOp>(R"mlir(
    func.func @main() attributes {mqt.entry_point} {
      %zero = arith.constant 0 : index
      %one = arith.constant 1 : index
      %end = arith.constant 5 : index
      scf.for %i = %zero to %end step %one {
        %q = qco.alloc : !qco.qubit
        %out, %bit = qco.measure %q : !qco.qubit
        qco.sink %out : !qco.qubit
      }
      return
    }
  )mlir",
                                             context.get());
  ASSERT_TRUE(program);
  ASSERT_TRUE(succeeded(convertQCOToJeff(*program)));
  program = deserialize(context.get(), serialize(*program));
  ASSERT_TRUE(program);
  ASSERT_TRUE(succeeded(convertJeffToQCO(*program)));
  ASSERT_TRUE(succeeded(verify(*program)));
  auto loops = program->lookupSymbol<func::FuncOp>("main").getOps<scf::ForOp>();
  ASSERT_TRUE(llvm::hasSingleElement(loops));
  EXPECT_TRUE(llvm::hasSingleElement(
      (*loops.begin()).getBody()->getOps<qco::MeasureOp>()));
}

TEST(JeffRoundTripRegressionTest, PreservesConstantBitArrayInLoop) {
  MLIRContext context;
  context.loadDialect<cbit::CBitDialect, qco::QCODialect, arith::ArithDialect,
                      func::FuncDialect, mlir::jeff::JeffDialect,
                      scf::SCFDialect, tensor::TensorDialect>();
  auto program = parseSourceString<ModuleOp>(R"mlir(module {
    func.func @main() -> !cbit.reg<4> attributes {mqt.entry_point} {
      %q = qco.alloc : !qco.qubit
      %bits = arith.constant dense<[true, true, false, true]> : tensor<4xi1>
      %result = cbit.alloc(#cbit.init<zero>) : !cbit.reg<4>
      %zero = arith.constant 0 : index
      %four = arith.constant 4 : index
      %one = arith.constant 1 : index
      scf.for %i = %zero to %four step %one {
        %bit = tensor.extract %bits[%i] : tensor<4xi1>
        cbit.store %bit, %result[%i] : !cbit.reg<4>
      }
      qco.sink %q : !qco.qubit
      return %result : !cbit.reg<4>
    }
  })mlir",
                                             &context);
  ASSERT_TRUE(program);
  ASSERT_TRUE(succeeded(verify(*program)));
  ASSERT_TRUE(succeeded(qco::verifyLinearity(*program)));
  ASSERT_TRUE(succeeded(convertQCOToJeff(*program)));
  ASSERT_TRUE(succeeded(verify(*program)));
  auto bytes = serialize(*program);
  program = deserialize(&context, bytes);
  ASSERT_TRUE(program);
  ASSERT_TRUE(succeeded(convertJeffToQCO(*program)));
  ASSERT_TRUE(succeeded(verify(*program)));
  ASSERT_TRUE(succeeded(qco::verifyLinearity(*program)));
  auto main = program->lookupSymbol<func::FuncOp>("main");
  EXPECT_FALSE(main.getOps<scf::ForOp>().empty());
  // Literal bit arrays need at most one scalar constant, regardless of width.
  EXPECT_LE(llvm::count_if(
                main.getOps<arith::ConstantOp>(),
                [](auto constant) { return constant.getType().isInteger(1); }),
            1);
  auto histogram = qco::sample(main, 1, 1);
  ASSERT_TRUE(succeeded(histogram));
  EXPECT_EQ(histogram->at("1011"), 1);

  ASSERT_TRUE(succeeded(convertQCOToJeff(*program)));
  auto literals = program->lookupSymbol<func::FuncOp>("main")
                      .getOps<mlir::jeff::IntArrayConst1Op>();
  ASSERT_TRUE(llvm::hasSingleElement(literals));
  EXPECT_EQ((*literals.begin()).getInArray(),
            (ArrayRef<bool>{true, true, false, true}));
}

TEST(JeffRoundTripRegressionTest, CapturesHelperArgumentsInLoop) {
  MLIRContext context;
  context.loadDialect<arith::ArithDialect, cbit::CBitDialect, func::FuncDialect,
                      mlir::jeff::JeffDialect, qco::QCODialect, scf::SCFDialect,
                      tensor::TensorDialect>();
  auto program = parseSourceString<ModuleOp>(R"mlir(module {
    func.func private @rotate(%angles: tensor<2xf64>, %q: !qco.qubit) -> !qco.qubit {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c2 = arith.constant 2 : index
      %out = scf.for %i = %c0 to %c2 step %c1 iter_args(%current = %q) -> !qco.qubit {
        %angle = tensor.extract %angles[%i] : tensor<2xf64>
        %negative = arith.negf %angle : f64
        %next = qco.p(%negative) %current : !qco.qubit
        scf.yield %next : !qco.qubit
      }
      return %out : !qco.qubit
    }
    func.func @main() -> !cbit.reg<1> attributes {mqt.entry_point} {
      %angles = arith.constant dense<[0.0, -1.5707963267948966]> : tensor<2xf64>
      %q = qco.alloc : !qco.qubit
      %h = qco.h %q : !qco.qubit
      %rotated = func.call @rotate(%angles, %h) : (tensor<2xf64>, !qco.qubit) -> !qco.qubit
      %shifted = qco.s %rotated : !qco.qubit
      %final = qco.h %shifted : !qco.qubit
      %out, %bit = qco.measure %final : !qco.qubit
      %result = cbit.alloc(#cbit.init<zero>) : !cbit.reg<1>
      %c0 = arith.constant 0 : index
      cbit.store %bit, %result[%c0] : !cbit.reg<1>
      qco.sink %out : !qco.qubit
      return %result : !cbit.reg<1>
    }
  })mlir",
                                             &context);
  ASSERT_TRUE(program);
  ASSERT_TRUE(succeeded(verify(*program)));
  ASSERT_TRUE(succeeded(qco::verifyLinearity(*program)));
  ASSERT_TRUE(succeeded(convertQCOToJeff(*program)));
  ASSERT_TRUE(succeeded(verify(*program)));
  auto bytes = serialize(*program);
  program = deserialize(&context, bytes);
  ASSERT_TRUE(program);
  ASSERT_TRUE(succeeded(convertJeffToQCO(*program)));
  ASSERT_TRUE(succeeded(verify(*program)));
  ASSERT_TRUE(succeeded(qco::verifyLinearity(*program)));
  auto main = program->lookupSymbol<func::FuncOp>("main");
  auto histogram = qco::sample(main, 16, 17);
  ASSERT_TRUE(succeeded(histogram));
  EXPECT_EQ(histogram->at("1"), 16);
}

TEST_F(JeffRoundTripTest, ReordersRegisterSlicesAndReleasesLastMeasurement) {
  auto program = parseSourceString<ModuleOp>(R"mlir(
    module attributes {jeff.entrypoint = 0 : ui16} {
      func.func @main() -> i1 {
        %i = jeff.int_const32(0) : i32
        %j = jeff.int_const32(1) : i32
        %a = jeff.qubit_alloc : !jeff.qubit
        %b = jeff.qubit_alloc : !jeff.qubit
        %x = jeff.x {is_adjoint = false, num_ctrls = 0 : i8, power = 1 : i8} %a : !jeff.qubit
        %reg = jeff.qureg_create %x, %b : !jeff.qureg<2>
        %r, %tail = jeff.qureg_extract_slice(%j, %j) %reg : (!jeff.qureg<2>, i32, i32) -> (!jeff.qureg<2>, !jeff.qureg<?>)
        %s, %head = jeff.qureg_extract_slice(%i, %j) %r : (!jeff.qureg<2>, i32, i32) -> (!jeff.qureg<2>, !jeff.qureg<?>)
        %t = jeff.qureg_insert_slice(%j) %s %head : (!jeff.qureg<2>, i32, !jeff.qureg<?>) -> !jeff.qureg<2>
        %u = jeff.qureg_insert_slice(%i) %t %tail : (!jeff.qureg<2>, i32, !jeff.qureg<?>) -> !jeff.qureg<2>
        %v, %q = jeff.qureg_extract_index(%j) %u : (!jeff.qureg<2>, i32) -> (!jeff.qureg<2>, !jeff.qubit)
        %bit = jeff.qubit_measure %q : i1
        jeff.qureg_free %v : !jeff.qureg<2>
        return %bit : i1
      }
    })mlir",
                                             context.get());
  ASSERT_TRUE(program);
  auto overlap = OwningOpRef<ModuleOp>(program->clone());
  auto cuts = overlap->lookupSymbol<func::FuncOp>("main")
                  .getOps<mlir::jeff::QuregExtractSliceOp>();
  auto first = *cuts.begin();
  auto second = *std::next(cuts.begin());
  second.getStartMutable().set(first.getStart());
  EXPECT_TRUE(failed(convertJeffToQCO(*overlap)));

  ASSERT_TRUE(succeeded(convertJeffToQCO(*program)));
  ASSERT_TRUE(succeeded(qco::verifyLinearity(*program)));
  auto copy = OwningOpRef<ModuleOp>(program->clone());
  ASSERT_TRUE(succeeded(convertQCOToJeff(*copy)));
  ASSERT_TRUE(deserialize(context.get(), serialize(*copy)));
  PassManager pm(context.get());
  pm.addPass(createQCOToQC());
  ASSERT_TRUE(succeeded(pm.run(*program)));
  auto main = program->lookupSymbol<func::FuncOp>("main");
  EXPECT_EQ(llvm::range_size(main.getOps<qc::DeallocOp>()), 2U);
}

TEST_F(JeffRoundTripTest, MovesAndReplacesExtractedQubits) {
  auto program = parseSourceString<ModuleOp>(R"mlir(
    module attributes {jeff.entrypoint = 0 : ui16} {
      func.func @main() -> (i1, i1) {
        %i = arith.constant 0 : i32
        %j = arith.constant 1 : i32
        %n = arith.constant 2 : i32
        %reg = jeff.qureg_alloc(%n) : !jeff.qureg<?>
        %r, %a = jeff.qureg_extract_index(%i) %reg : (!jeff.qureg<?>, i32) -> (!jeff.qureg<?>, !jeff.qubit)
        %s, %b = jeff.qureg_extract_index(%j) %r : (!jeff.qureg<?>, i32) -> (!jeff.qureg<?>, !jeff.qubit)
        %x = jeff.x {is_adjoint = false, num_ctrls = 0 : i8, power = 1 : i8} %a : !jeff.qubit
        %t = jeff.qureg_insert_index(%i) %s %b : (!jeff.qureg<?>, i32, !jeff.qubit) -> !jeff.qureg<?>
        %u = jeff.qureg_insert_index(%j) %t %x : (!jeff.qureg<?>, i32, !jeff.qubit) -> !jeff.qureg<?>
        %partial, %keep = jeff.qureg_extract_index(%i) %u : (!jeff.qureg<?>, i32) -> (!jeff.qureg<?>, !jeff.qubit)
        // Another register discards the same slot while the first is open.
        %other = jeff.qureg_alloc(%n) : !jeff.qureg<?>
        %rest, %discard = jeff.qureg_extract_index(%j) %other : (!jeff.qureg<?>, i32) -> (!jeff.qureg<?>, !jeff.qubit)
        jeff.qubit_free %discard : !jeff.qubit
        jeff.qureg_free %rest : !jeff.qureg<?>
        %v, %old = jeff.qureg_extract_index(%j) %partial : (!jeff.qureg<?>, i32) -> (!jeff.qureg<?>, !jeff.qubit)
        %before = jeff.qubit_measure %old : i1
        %fresh = jeff.qubit_alloc : !jeff.qubit
        %w = jeff.qureg_insert_index(%j) %v %fresh : (!jeff.qureg<?>, i32, !jeff.qubit) -> !jeff.qureg<?>
        %full = jeff.qureg_insert_index(%i) %w %keep : (!jeff.qureg<?>, i32, !jeff.qubit) -> !jeff.qureg<?>
        %z, %new = jeff.qureg_extract_index(%j) %full : (!jeff.qureg<?>, i32) -> (!jeff.qureg<?>, !jeff.qubit)
        %after = jeff.qubit_measure %new : i1
        jeff.qureg_free %z : !jeff.qureg<?>
        return %before, %after : i1, i1
      }
    })mlir",
                                             context.get());
  ASSERT_TRUE(program);
  ASSERT_TRUE(succeeded(convertJeffToQCO(*program)));
  ASSERT_TRUE(succeeded(qco::verifyLinearity(*program)));
  auto sample = qco::sample(program->lookupSymbol<func::FuncOp>("main"), 1, 17);
  ASSERT_TRUE(succeeded(sample));
  EXPECT_EQ(sample->at("01"), 1);
  ASSERT_TRUE(succeeded(convertQCOToJeff(*program)));
  auto copy = deserialize(context.get(), serialize(*program));
  ASSERT_TRUE(copy);
  ASSERT_TRUE(succeeded(convertJeffToQCO(*copy)));
  PassManager pm(context.get());
  pm.addPass(createQCOToQC());
  EXPECT_TRUE(succeeded(pm.run(*copy)));
}

TEST_F(JeffRoundTripTest, RoundTripsReplacementAtRuntimePositionThroughQC) {
  auto program = parseSourceString<ModuleOp>(R"mlir(
    module attributes {jeff.entrypoint = 0 : ui16} {
      func.func @main(%i: i32) -> i1 {
        %zero = arith.constant 0 : i32
        %n = arith.constant 2 : i32
        %reg = jeff.qureg_alloc(%n) : !jeff.qureg<?>
        %r, %old = jeff.qureg_extract_index(%i) %reg : (!jeff.qureg<?>, i32) -> (!jeff.qureg<?>, !jeff.qubit)
        jeff.qubit_free %old : !jeff.qubit
        %fresh = jeff.qubit_alloc : !jeff.qubit
        %x = jeff.x {is_adjoint = false, num_ctrls = 0 : i8, power = 1 : i8} %fresh : !jeff.qubit
        %s = jeff.qureg_insert_index(%i) %r %x : (!jeff.qureg<?>, i32, !jeff.qubit) -> !jeff.qureg<?>
        %t, %q = jeff.qureg_extract_index(%zero) %s : (!jeff.qureg<?>, i32) -> (!jeff.qureg<?>, !jeff.qubit)
        %bit = jeff.qubit_measure %q : i1
        jeff.qureg_free %t : !jeff.qureg<?>
        return %bit : i1
      }
    })mlir",
                                             context.get());
  ASSERT_TRUE(program);
  ASSERT_TRUE(succeeded(convertJeffToQCO(*program)));
  PassManager pm(context.get());
  pm.addPass(createQCOToQC());
  pm.addPass(createQCToQCO());
  pm.addPass(createQCOToJeff());
  ASSERT_TRUE(succeeded(pm.run(*program)));
  program = deserialize(context.get(), serialize(*program));
  ASSERT_TRUE(program);
  ASSERT_TRUE(succeeded(convertJeffToQCO(*program)));
  ASSERT_TRUE(succeeded(qco::verifyLinearity(*program)));
  auto main = mlir::mqt::getEntryPoint(*program);
  for (int position : {0, 1}) {
    qco::DDArgumentBindings args;
    args[main.getArgument(0)] =
        Builder(context.get()).getI32IntegerAttr(position);
    auto counts = qco::sample(main, 1, 1, args);
    ASSERT_TRUE(succeeded(counts));
    EXPECT_EQ(counts->at(position == 0 ? "1" : "0"), 1);
  }
}

TEST_F(JeffRoundTripTest, ResolvesBorrowedSliceLength) {
  auto program = parseSourceString<ModuleOp>(R"mlir(
    module attributes {jeff.entrypoint = 0 : ui16} {
      func.func @main(%n: i32, %start: i32, %width: i32) -> i32 {
        %reg = jeff.qureg_alloc(%n) : !jeff.qureg<?>
        %r, %part = jeff.qureg_extract_slice(%start, %width) %reg : (!jeff.qureg<?>, i32, i32) -> (!jeff.qureg<?>, !jeff.qureg<?>)
        %s, %len = func.call @length(%part) : (!jeff.qureg<?>) -> (!jeff.qureg<?>, i32)
        %out = jeff.qureg_insert_slice(%start) %r %s : (!jeff.qureg<?>, i32, !jeff.qureg<?>) -> !jeff.qureg<?>
        jeff.qureg_free %out : !jeff.qureg<?>
        return %len : i32
      }
      func.func @length(%r: !jeff.qureg<?>) -> (!jeff.qureg<?>, i32) {
        %s, %n = jeff.qureg_length %r : (!jeff.qureg<?>) -> (!jeff.qureg<?>, i32)
        return %s, %n : !jeff.qureg<?>, i32
      }
    })mlir",
                                             context.get());
  ASSERT_TRUE(program);
  ASSERT_TRUE(succeeded(convertJeffToQCO(*program)));
  ASSERT_TRUE(succeeded(qco::verifyLinearity(*program)));
  auto main = program->lookupSymbol<func::FuncOp>("main");
  auto call = *main.getOps<func::CallOp>().begin();
  ASSERT_EQ(call.getNumOperands(), 2U);
  auto width = call.getOperand(1).getDefiningOp<arith::IndexCastOp>();
  ASSERT_TRUE(width);
  EXPECT_EQ(width.getIn(), main.getArgument(2));
  PassManager pm(context.get());
  pm.addPass(createQCOToQC());
  ASSERT_TRUE(succeeded(pm.run(*program)));
}

TEST_F(JeffRoundTripTest, BorrowsRegisterAllocatedByHelper) {
  auto program = parseSourceString<ModuleOp>(R"mlir(
    module attributes {jeff.entrypoint = 0 : ui16} {
      func.func @main(%i: i32) -> i1 {
        %n = arith.constant 2 : i32
        %q = jeff.qubit_alloc : !jeff.qubit
        %reg, %wire = func.call @fresh(%n, %q) : (i32, !jeff.qubit) -> (!jeff.qureg<?>, !jeff.qubit)
        jeff.qubit_free %wire : !jeff.qubit
        %out, %bit = func.call @read(%reg, %i) : (!jeff.qureg<?>, i32) -> (!jeff.qureg<?>, i1)
        jeff.qureg_free %out : !jeff.qureg<?>
        return %bit : i1
      }
      func.func @fresh(%n: i32, %q: !jeff.qubit) -> (!jeff.qureg<?>, !jeff.qubit) {
        %reg = jeff.qureg_alloc(%n) : !jeff.qureg<?>
        %wire = jeff.qubit_reset %q : !jeff.qubit
        return %reg, %wire : !jeff.qureg<?>, !jeff.qubit
      }
      func.func @read(%reg: !jeff.qureg<?>, %i: i32) -> (!jeff.qureg<?>, i1) {
        %rest, %q = jeff.qureg_extract_index(%i) %reg : (!jeff.qureg<?>, i32) -> (!jeff.qureg<?>, !jeff.qubit)
        %wire, %bit = jeff.qubit_measure_nd %q : !jeff.qubit, i1
        %out = jeff.qureg_insert_index(%i) %rest %wire : (!jeff.qureg<?>, i32, !jeff.qubit) -> !jeff.qureg<?>
        return %out, %bit : !jeff.qureg<?>, i1
      }
    })mlir",
                                             context.get());
  ASSERT_TRUE(program);
  PassManager pm(context.get());
  pm.addPass(createJeffToQCO());
  pm.addPass(createQCOToQC());
  pm.addPass(createQCToQCO());
  pm.addPass(createQCOToJeff());
  ASSERT_TRUE(succeeded(pm.run(*program)));
  auto fresh = program->lookupSymbol<func::FuncOp>("fresh");
  ASSERT_TRUE(fresh);
  ASSERT_EQ(fresh.getNumArguments(), 3U);
  EXPECT_TRUE(isa<mlir::jeff::QuregType>(fresh.getArgument(1).getType()));
  auto read = program->lookupSymbol<func::FuncOp>("read");
  ASSERT_TRUE(read);
  EXPECT_TRUE(isa<mlir::jeff::QuregType>(read.getArgument(0).getType()));
}

TEST_F(JeffRoundTripTest, BorrowsReturnedAllocationsAcrossSharedCalls) {
  for (bool measure : {false, true}) {
    SCOPED_TRACE(measure);
    const std::string source =
        R"mlir(
    module attributes {jeff.entrypoint = 0 : ui16} {
      func.func @main() -> i1 {
        %q = func.call @outer() : () -> !jeff.qubit
        %bit = jeff.qubit_measure %q : i1
        return %bit : i1
      }
      func.func @outer() -> !jeff.qubit {
        %a = func.call @pair() : () -> !jeff.qubit
        %b = func.call @pair() : () -> !jeff.qubit
        jeff.qubit_free %a : !jeff.qubit
        return %b : !jeff.qubit
      }
      func.func @pair() -> !jeff.qubit {
        %a = func.call @new() : () -> !jeff.qubit
        %b = func.call @new() : () -> !jeff.qubit
        jeff.qubit_free %a : !jeff.qubit
        return %b : !jeff.qubit
      }
      func.func @new() -> !jeff.qubit {
        %q = jeff.qubit_alloc : !jeff.qubit
    )mlir" +
        std::string(measure ? R"mlir(
        %wire, %bit = jeff.qubit_measure_nd %q : !jeff.qubit, i1
        return %wire : !jeff.qubit)mlir"
                            : "return %q : !jeff.qubit") +
        R"mlir(
      }
    })mlir";
    auto program = parseSourceString<ModuleOp>(source, context.get());
    ASSERT_TRUE(program);
    ASSERT_TRUE(succeeded(convertJeffToQCO(*program)));
    ASSERT_TRUE(succeeded(qco::verifyLinearity(*program)));
    auto main = mlir::mqt::getEntryPoint(*program);
    EXPECT_TRUE(llvm::hasSingleElement(main.getOps<qco::AllocOp>()));
    if (measure) {
      auto leaf = program->lookupSymbol<func::FuncOp>("new");
      ASSERT_TRUE(leaf);
      EXPECT_EQ(leaf.getNumArguments(), 1U);
      EXPECT_TRUE(llvm::hasSingleElement(leaf.getOps<qco::MeasureOp>()));
      EXPECT_EQ(llvm::range_size(program->getOps<func::FuncOp>()), 4U);
    } else {
      EXPECT_TRUE(llvm::hasSingleElement(program->getOps<func::FuncOp>()));
    }
  }
}

TEST_F(JeffRoundTripTest, RejectsUnrepresentableReturnedStorage) {
  const auto rejects = [&](const std::string& helper, const char* message) {
    auto program = parseSourceString<ModuleOp>(R"mlir(
    module attributes {jeff.entrypoint = 0 : ui16} {
      func.func @main() {
        %r = func.call @fresh() : () -> !jeff.qureg<?>
        jeff.qureg_free %r : !jeff.qureg<?>
        return
      }
    )mlir" + helper + "}",
                                               context.get());
    ASSERT_TRUE(program);
    std::string diagnostics;
    ScopedDiagnosticHandler handler(context.get(), [&](Diagnostic& diagnostic) {
      diagnostics += diagnostic.str();
      return success();
    });
    EXPECT_TRUE(failed(convertJeffToQCO(*program)));
    EXPECT_NE(diagnostics.find(message), std::string::npos) << diagnostics;
  };
  rejects(R"mlir(
      func.func @fresh() -> !jeff.qureg<?> {
        %q = jeff.qubit_alloc : !jeff.qubit
        %bit = jeff.qubit_measure %q : i1
        %one = arith.constant 1 : i32
        %two = arith.constant 2 : i32
        %size = jeff.int_select %bit, %one, %two : i32, i32 -> i32
        %r = jeff.qureg_alloc(%size) : !jeff.qureg<?>
        return %r : !jeff.qureg<?>
      }
    )mlir",
          "computable by the caller");
  rejects(R"mlir(
      func.func @fresh() -> (!jeff.qureg<?> {test.resource}) {
        %size = arith.constant 2 : i32
        %r = jeff.qureg_alloc(%size) : !jeff.qureg<?>
        return %r : !jeff.qureg<?>
      }
    )mlir",
          "cannot redistribute attributes");
  rejects(R"mlir(
      func.func @fresh() -> !jeff.qureg<?> {
        %r = func.call @fresh() : () -> !jeff.qureg<?>
        return %r : !jeff.qureg<?>
      }
    )mlir",
          "nonrecursive helper");
}

TEST_F(JeffRoundTripTest, SharesHelpersAcrossDynamicRegisterViews) {
  auto program = parseSourceString<ModuleOp>(R"mlir(
    module attributes {jeff.entrypoint = 0 : ui16} {
      func.func @main(%i: i32) -> i1 {
        %first = func.call @suffix(%i) : (i32) -> !jeff.qureg<?>
        %second = func.call @suffix(%i) : (i32) -> !jeff.qureg<?>
        %a = func.call @mark(%first) : (!jeff.qureg<?>) -> !jeff.qureg<?>
        %b = func.call @mark(%second) : (!jeff.qureg<?>) -> !jeff.qureg<?>
        jeff.qureg_free %a : !jeff.qureg<?>
        %zero = arith.constant 0 : i32
        %rest, %q = jeff.qureg_extract_index(%zero) %b : (!jeff.qureg<?>, i32) -> (!jeff.qureg<?>, !jeff.qubit)
        %wire, %bit = jeff.qubit_measure_nd %q : !jeff.qubit, i1
        %out = jeff.qureg_insert_index(%zero) %rest %wire : (!jeff.qureg<?>, i32, !jeff.qubit) -> !jeff.qureg<?>
        jeff.qureg_free %out : !jeff.qureg<?>
        return %bit : i1
      }
      func.func @suffix(%cut: i32) -> !jeff.qureg<?> {
        %n = arith.constant 3 : i32
        %reg = jeff.qureg_alloc(%n) : !jeff.qureg<?>
        %l, %r = jeff.qureg_split(%cut) %reg : (!jeff.qureg<?>, i32) -> (!jeff.qureg<?>, !jeff.qureg<?>)
        %zero = arith.constant 0 : i32
        %a, %b = jeff.qureg_split(%zero) %l : (!jeff.qureg<?>, i32) -> (!jeff.qureg<?>, !jeff.qureg<?>)
        jeff.qureg_free %a : !jeff.qureg<?>
        jeff.qureg_free %b : !jeff.qureg<?>
        return %r : !jeff.qureg<?>
      }
      func.func @mark(%reg: !jeff.qureg<?>) -> !jeff.qureg<?> {
        %zero = arith.constant 0 : i32
        %rest, %q = jeff.qureg_extract_index(%zero) %reg : (!jeff.qureg<?>, i32) -> (!jeff.qureg<?>, !jeff.qubit)
        %one = jeff.x {num_ctrls = 0 : i8, is_adjoint = false, power = 1 : i8} %q : !jeff.qubit
        %out = jeff.qureg_insert_index(%zero) %rest %one : (!jeff.qureg<?>, i32, !jeff.qubit) -> !jeff.qureg<?>
        return %out : !jeff.qureg<?>
      }
    })mlir",
                                             context.get());
  ASSERT_TRUE(program);
  ASSERT_TRUE(succeeded(convertJeffToQCO(*program)));
  ASSERT_TRUE(succeeded(qco::verifyLinearity(*program)));
  EXPECT_FALSE(program->lookupSymbol("suffix"));
  auto main = mlir::mqt::getEntryPoint(*program);
  EXPECT_EQ(llvm::range_size(main.getOps<qtensor::SplitOp>()), 4U);
  PassManager lower(context.get());
  lower.addPass(createQCOToQC());
  ASSERT_TRUE(succeeded(lower.run(*program)));
  auto calls = main.getOps<func::CallOp>();
  ASSERT_EQ(llvm::range_size(calls), 2U);
  EXPECT_EQ((*calls.begin()).getCallee(),
            (*std::next(calls.begin())).getCallee());
  EXPECT_EQ(llvm::range_size(program->getOps<func::FuncOp>()), 2U);
  PassManager restore(context.get());
  restore.addPass(createQCToQCO());
  restore.addPass(createQCOToJeff());
  EXPECT_TRUE(succeeded(restore.run(*program)));
}

TEST_F(JeffRoundTripTest, ComposesReturnedViewsBeforeReplayingCalls) {
  auto program = parseSourceString<ModuleOp>(R"mlir(
    module attributes {jeff.entrypoint = 0 : ui16} {
      func.func @main(%cut: i32) {
        %n = arith.constant 2 : i32
        %left = jeff.qureg_alloc(%n) : !jeff.qureg<?>
        %right = jeff.qureg_alloc(%n) : !jeff.qureg<?>
        %r = jeff.qureg_join %left %right : (!jeff.qureg<?>, !jeff.qureg<?>) -> !jeff.qureg<?>
        %v = func.call @cancel(%cut, %r) : (i32, !jeff.qureg<?>) -> !jeff.qureg<?>
        %a = func.call @twice(%cut, %v) : (i32, !jeff.qureg<?>) -> !jeff.qureg<?>
        %b = func.call @twice(%cut, %a) : (i32, !jeff.qureg<?>) -> !jeff.qureg<?>
        jeff.qureg_free %b : !jeff.qureg<?>
        return
      }
      func.func @cancel(%i: i32, %r: !jeff.qureg<?>) -> !jeff.qureg<?> {
        %a = func.call @exchange(%i, %r) : (i32, !jeff.qureg<?>) -> !jeff.qureg<?>
        %b = func.call @exchange(%i, %a) : (i32, !jeff.qureg<?>) -> !jeff.qureg<?>
        return %b : !jeff.qureg<?>
      }
      func.func @exchange(%i: i32, %r: !jeff.qureg<?>) -> !jeff.qureg<?> {
        %a, %tail = jeff.qureg_split(%i) %r : (!jeff.qureg<?>, i32) -> (!jeff.qureg<?>, !jeff.qureg<?>)
        %b, %c = jeff.qureg_split(%i) %tail : (!jeff.qureg<?>, i32) -> (!jeff.qureg<?>, !jeff.qureg<?>)
        %ac = jeff.qureg_join %a %c : (!jeff.qureg<?>, !jeff.qureg<?>) -> !jeff.qureg<?>
        %out = jeff.qureg_join %b %ac : (!jeff.qureg<?>, !jeff.qureg<?>) -> !jeff.qureg<?>
        return %out : !jeff.qureg<?>
      }
      func.func @twice(%i: i32, %r: !jeff.qureg<?>) -> !jeff.qureg<?> {
        %a = func.call @rotate(%i, %r) : (i32, !jeff.qureg<?>) -> !jeff.qureg<?>
        %b = func.call @rotate(%i, %a) : (i32, !jeff.qureg<?>) -> !jeff.qureg<?>
        return %b : !jeff.qureg<?>
      }
      func.func @rotate(%i: i32, %r: !jeff.qureg<?>) -> !jeff.qureg<?> {
        %l, %h = jeff.qureg_split(%i) %r : (!jeff.qureg<?>, i32) -> (!jeff.qureg<?>, !jeff.qureg<?>)
        %v = jeff.qureg_join %h %l : (!jeff.qureg<?>, !jeff.qureg<?>) -> !jeff.qureg<?>
        return %v : !jeff.qureg<?>
      }
    })mlir",
                                             context.get());
  ASSERT_TRUE(program);
  ASSERT_TRUE(succeeded(convertJeffToQCO(*program)));
  ASSERT_TRUE(succeeded(qco::verifyLinearity(*program)));
  auto main = mlir::mqt::getEntryPoint(*program);
  EXPECT_TRUE(llvm::hasSingleElement(main.getOps<qtensor::SplitOp>()));
  EXPECT_EQ(llvm::range_size(main.getOps<qtensor::JoinOp>()), 2U);
  EXPECT_TRUE(main.getOps<func::CallOp>().empty());
}

TEST_F(JeffRoundTripTest, PreservesWorkOnBothSidesOfAView) {
  auto program = parseSourceString<ModuleOp>(R"mlir(
    module attributes {jeff.entrypoint = 0 : ui16} {
      func.func @main() {
        %q = jeff.qubit_alloc : !jeff.qubit
        %reg = func.call @rotate(%q) : (!jeff.qubit) -> !jeff.qureg<?>
        jeff.qureg_free %reg : !jeff.qureg<?>
        return
      }
      func.func @rotate(%q: !jeff.qubit) -> !jeff.qureg<?> {
        %n = arith.constant 3 : i32
        %one = arith.constant 1 : i32
        %w, %bit = jeff.qubit_measure_nd %q : !jeff.qubit, i1
        %cut = jeff.int_select %bit, %one, %n : i32, i32 -> i32
        %reg = jeff.qureg_alloc(%n) : !jeff.qureg<?>
        %a = func.call @mark(%reg) : (!jeff.qureg<?>) -> !jeff.qureg<?>
        %l, %r = jeff.qureg_split(%cut) %a : (!jeff.qureg<?>, i32) -> (!jeff.qureg<?>, !jeff.qureg<?>)
        %rot = jeff.qureg_join %r %l : (!jeff.qureg<?>, !jeff.qureg<?>) -> !jeff.qureg<?>
        jeff.qubit_free %w : !jeff.qubit
        %b = func.call @mark(%rot) : (!jeff.qureg<?>) -> !jeff.qureg<?>
        return %b : !jeff.qureg<?>
      }
      func.func @mark(%reg: !jeff.qureg<?>) -> !jeff.qureg<?> {
        %zero = arith.constant 0 : i32
        %rest, %q = jeff.qureg_extract_index(%zero) %reg : (!jeff.qureg<?>, i32) -> (!jeff.qureg<?>, !jeff.qubit)
        %one = jeff.x {num_ctrls = 0 : i8, is_adjoint = false, power = 1 : i8} %q : !jeff.qubit
        %out = jeff.qureg_insert_index(%zero) %rest %one : (!jeff.qureg<?>, i32, !jeff.qubit) -> !jeff.qureg<?>
        return %out : !jeff.qureg<?>
      }
    })mlir",
                                             context.get());
  ASSERT_TRUE(program);
  ASSERT_TRUE(succeeded(convertJeffToQCO(*program)));
  ASSERT_TRUE(succeeded(qco::verifyLinearity(*program)));
  auto main = mlir::mqt::getEntryPoint(*program);
  EXPECT_TRUE(llvm::hasSingleElement(main.getOps<qtensor::JoinOp>()));
  EXPECT_EQ(llvm::range_size(main.getOps<func::CallOp>()), 2U);
  PassManager pm(context.get());
  pm.addPass(createQCOToQC());
  pm.addPass(createQCToQCO());
  pm.addPass(createQCOToJeff());
  EXPECT_TRUE(succeeded(pm.run(*program)));
}

TEST_F(JeffRoundTripTest, FeedsHelperMeasurementIntoDefaultBranch) {
  auto program = parseSourceString<ModuleOp>(R"mlir(
    module attributes {jeff.entrypoint = 0 : ui16, jeff.strings = ["main", "read", "fresh", "alloc"]} {
      func.func @main() -> tensor<1xi1> {
        %q = func.call @fresh() : () -> !jeff.qubit
        %wire, %bit = func.call @read(%q) {
          res_attrs = [{tag = "wire"}, {tag = "bit"}]
        } : (!jeff.qubit) -> (!jeff.qubit, i1)
        %out = jeff.switch (%bit, %wire) : (i1, !jeff.qubit) -> (!jeff.qubit)
        case 0 args(%a) {
          jeff.yield %a : !jeff.qubit
        }
        default args(%b) {
          %reset = jeff.qubit_reset %b : !jeff.qubit
          jeff.yield %reset : !jeff.qubit
        }
        %result = jeff.qubit_measure %out : i1
        %bits = jeff.int_array_create %result : i1 -> tensor<1xi1>
        return %bits : tensor<1xi1>
      }
      func.func @read(%q: !jeff.qubit) -> (!jeff.qubit {test.wire}, i1 {test.bit}) {
        %one = jeff.x {num_ctrls = 0 : i8, is_adjoint = false, power = 1 : i8} %q : !jeff.qubit
        %out, %bit = jeff.qubit_measure_nd %one : !jeff.qubit, i1
        return %out, %bit : !jeff.qubit, i1
      }
      func.func @fresh() -> !jeff.qubit {
        %ancilla = func.call @alloc() : () -> !jeff.qubit
        %q = func.call @alloc() : () -> !jeff.qubit
        jeff.qubit_free %ancilla : !jeff.qubit
        return %q : !jeff.qubit
      }
      func.func @alloc() -> !jeff.qubit {
        %q = jeff.qubit_alloc : !jeff.qubit
        %zero = jeff.qubit_reset %q : !jeff.qubit
        return %zero : !jeff.qubit
      }
    })mlir",
                                             context.get());
  ASSERT_TRUE(program);
  ASSERT_TRUE(succeeded(convertJeffToQCO(*program)));
  ASSERT_TRUE(succeeded(verify(*program)));
  ASSERT_TRUE(succeeded(qco::verifyLinearity(*program)));
  auto helper = program->lookupSymbol<func::FuncOp>("read");
  EXPECT_TRUE(helper.getResultAttr(0, "test.bit"));
  EXPECT_TRUE(helper.getResultAttr(1, "test.wire"));
  auto main = program->lookupSymbol<func::FuncOp>("main");
  auto calls = main.getOps<func::CallOp>();
  auto read = llvm::find_if(
      calls, [](func::CallOp call) { return call.getCallee() == "read"; });
  ASSERT_NE(read, calls.end());
  auto attrs = (*read).getResAttrsAttr();
  ASSERT_TRUE(attrs);
  EXPECT_EQ(cast<DictionaryAttr>(attrs[0]).get("tag"),
            StringAttr::get(context.get(), "bit"));
  EXPECT_EQ(cast<DictionaryAttr>(attrs[1]).get("tag"),
            StringAttr::get(context.get(), "wire"));
  auto counts = qco::sample(main, 1, 1);
  ASSERT_TRUE(succeeded(counts));
  EXPECT_EQ(counts->at("0"), 1);
}

TEST_F(JeffRoundTripTest, RejectsIncompleteOrNonBooleanSwitch) {
  for (StringRef type : {"i1", "i32"}) {
    SCOPED_TRACE(type.str());
    auto source =
        llvm::formatv(
            R"mlir(
      module attributes {{jeff.entrypoint = 0 : ui16, jeff.strings = ["main"]} {{
        func.func @main(%sel: {0}, %bit: i1) -> i1 {{
          %out = jeff.switch (%sel, %bit) : ({0}, i1) -> (i1)
          case 0 args(%x) {{ jeff.yield %x : i1 }
          {1}
          return %out : i1
        }
      })mlir",
            type, type == "i1" ? "" : "default args(%x) { jeff.yield %x : i1 }")
            .str();
    auto program = parseSourceString<ModuleOp>(source, context.get());
    ASSERT_TRUE(program);
    EXPECT_TRUE(failed(convertJeffToQCO(*program)));
  }
}

TEST(JeffRoundTripRegressionTest, PreservesSignedComparisons) {
  MLIRContext context;
  context.loadDialect<qco::QCODialect, arith::ArithDialect, func::FuncDialect,
                      mlir::jeff::JeffDialect>();
  auto program = parseSourceString<ModuleOp>(R"mlir(module {
    func.func @main(%lhs: index, %rhs: index, %n: i32, %m: i32) -> (i1, i1, i32) attributes {mqt.entry_point} {
      %q = qco.alloc : !qco.qubit
      %result = arith.cmpi slt, %lhs, %rhs : index
      %greater = arith.cmpi sgt, %n, %m : i32
      %flag = arith.extui %greater : i1 to i32
      qco.sink %q : !qco.qubit
      return %result, %greater, %flag : i1, i1, i32
    }
  })mlir",
                                             &context);
  ASSERT_TRUE(program);
  ASSERT_TRUE(succeeded(convertQCOToJeff(*program)));
  ASSERT_TRUE(succeeded(verify(*program)));
  auto main = program->lookupSymbol<func::FuncOp>("main");
  auto ret = cast<func::ReturnOp>(main.getBody().front().getTerminator());
  auto cmp = ret.getOperand(1).getDefiningOp<mlir::jeff::IntComparisonOp>();
  ASSERT_TRUE(cmp);
  EXPECT_EQ(cmp.getOp(), mlir::jeff::IntComparisonOperation::_ltS);
  EXPECT_EQ(cmp.getA(), main.getArgument(3));
  EXPECT_EQ(cmp.getB(), main.getArgument(2));
  auto flag = ret.getOperand(2).getDefiningOp<mlir::jeff::IntSelectOp>();
  ASSERT_TRUE(flag);
  EXPECT_EQ(flag.getCondition(), ret.getOperand(1));
}

TEST(JeffRoundTripRegressionTest, PreservesPromotedSignedOrdering) {
  MLIRContext context;
  context.loadDialect<cbit::CBitDialect, qco::QCODialect, arith::ArithDialect,
                      func::FuncDialect, mlir::jeff::JeffDialect>();
  auto program = parseSourceString<ModuleOp>(R"mlir(module {
    func.func @main() -> (!cbit.reg<3>, !cbit.reg<3>, !cbit.reg<1>) attributes {mqt.entry_point} {
      %q = qco.alloc : !qco.qubit
      %source = cbit.alloc(#cbit.init<zero>) : !cbit.reg<3>
      %negative = arith.constant -3 : i3
      cbit.write %negative, %source : i3, !cbit.reg<3>
      %value = cbit.read %source : !cbit.reg<3> -> i3
      %positive = arith.constant 2 : i3
      %minimum = arith.minsi %value, %positive : i3
      %maximum = arith.maxsi %value, %positive : i3
      %min = cbit.alloc(#cbit.init<zero>) : !cbit.reg<3>
      %max = cbit.alloc(#cbit.init<zero>) : !cbit.reg<3>
      cbit.write %minimum, %min : i3, !cbit.reg<3>
      cbit.write %maximum, %max : i3, !cbit.reg<3>
      %less = arith.cmpi slt, %value, %positive : i3
      %flag = cbit.alloc(#cbit.init<zero>) : !cbit.reg<1>
      cbit.write %less, %flag : i1, !cbit.reg<1>
      qco.sink %q : !qco.qubit
      return %min, %max, %flag : !cbit.reg<3>, !cbit.reg<3>, !cbit.reg<1>
    }
  })mlir",
                                             &context);
  ASSERT_TRUE(program);
  ASSERT_TRUE(succeeded(convertQCOToJeff(*program)));
  auto bytes = serialize(*program);
  program = deserialize(&context, bytes);
  ASSERT_TRUE(program);
  ASSERT_TRUE(succeeded(convertJeffToQCO(*program)));
  auto histogram =
      qco::sample(program->lookupSymbol<func::FuncOp>("main"), 1, 1);
  ASSERT_TRUE(succeeded(histogram));
  EXPECT_EQ(histogram->at("1010101"), 1);
}

TEST(JeffRoundTripRegressionTest, PreservesIntegerWidthsInIndexCasts) {
  MLIRContext context;
  context.loadDialect<cbit::CBitDialect, qco::QCODialect, arith::ArithDialect,
                      func::FuncDialect, scf::SCFDialect,
                      mlir::jeff::JeffDialect>();
  for (const auto* cast : {"index_cast", "index_castui"}) {
    const auto source = std::string(R"mlir(module {
      func.func @main() -> !cbit.reg<64> attributes {mqt.entry_point} {
        %q = qco.alloc : !qco.qubit
        %zero = arith.constant 0 : index
        %one = arith.constant 1 : index
        %four = arith.constant 4 : index
        %initial = arith.constant 0 : i64
        %sum = scf.for %index = %zero to %four step %one
            iter_args(%total = %initial) -> i64 {
          %wide = arith.)mlir") +
                        cast + R"mlir( %index : index to i64
          %next = arith.addi %total, %wide : i64
          scf.yield %next : i64
        }
        %result = cbit.alloc(#cbit.init<zero>) : !cbit.reg<64>
        cbit.write %sum, %result : i64, !cbit.reg<64>
        qco.sink %q : !qco.qubit
        return %result : !cbit.reg<64>
      }
    })mlir";
    auto program = parseSourceString<ModuleOp>(source, &context);
    ASSERT_TRUE(program);
    ASSERT_TRUE(succeeded(convertQCOToJeff(*program)));
    auto bytes = serialize(*program);
    program = deserialize(&context, bytes);
    ASSERT_TRUE(program);
    ASSERT_TRUE(succeeded(convertJeffToQCO(*program)));
    auto counts =
        qco::sample(program->lookupSymbol<func::FuncOp>("main"), 1, 1);
    ASSERT_TRUE(succeeded(counts));
    EXPECT_EQ(counts->at(std::string(61, '0') + "110"), 1U);
  }
}

TEST(JeffRoundTripRegressionTest, RejectsUnsupportedIndexCasts) {
  MLIRContext context;
  context.loadDialect<arith::ArithDialect, func::FuncDialect,
                      mlir::jeff::JeffDialect>();
  for (
      const auto* source : {
          R"mlir(module { func.func @main(%value: index) -> i64 attributes {mqt.entry_point} {
             %wide = arith.index_cast %value : index to i128
             %result = arith.trunci %wide : i128 to i64
             return %result : i64
           } })mlir",
          R"mlir(module { func.func @main(%value: vector<2xindex>) -> vector<2xi64>
               attributes {mqt.entry_point} {
             %result = arith.index_cast %value : vector<2xindex> to vector<2xi64>
             return %result : vector<2xi64>
           } })mlir",
      }) {
    auto program = parseSourceString<ModuleOp>(source, &context);
    ASSERT_TRUE(program);
    EXPECT_TRUE(failed(convertQCOToJeff(*program)));
  }
}

TEST(JeffRoundTripRegressionTest, RejectsPromotedUnsupportedMath) {
  MLIRContext context;
  context.loadDialect<arith::ArithDialect, func::FuncDialect, math::MathDialect,
                      mlir::jeff::JeffDialect>();
  for (const auto* const expression :
       {"math.absi %value", "math.ipowi %value, %value"}) {
    auto program = parseSourceString<ModuleOp>(
        std::string("module { func.func @main(%value: i3) -> i3 "
                    "attributes {mqt.entry_point} { %result = ") +
            expression + " : i3 return %result : i3 }}",
        &context);
    ASSERT_TRUE(program);
    EXPECT_TRUE(failed(convertQCOToJeff(*program)));
  }
}

TEST(JeffRoundTripRegressionTest, RejectsEffectsInIntegerSelection) {
  MLIRContext context;
  context.loadDialect<arith::ArithDialect, func::FuncDialect, qco::QCODialect,
                      mlir::jeff::JeffDialect>();
  auto program = parseSourceString<ModuleOp>(R"mlir(
    module attributes {jeff.entrypoint = 0 : ui16, jeff.strings = ["main"]} {
      func.func @main(%select: i1, %value: i8) -> i8 {
        %q = jeff.qubit_alloc : !jeff.qubit
        %result = jeff.switch (%select, %q, %value) : (i1, !jeff.qubit, i8) -> (i8)
        case 0 args(%inner, %integer) {
          jeff.qubit_free %inner : !jeff.qubit
          jeff.yield %integer : i8
        }
        case 1 args(%inner, %integer) {
          jeff.qubit_free %inner : !jeff.qubit
          jeff.yield %integer : i8
        }
        default args(%inner, %integer) {
          jeff.qubit_free %inner : !jeff.qubit
          jeff.yield %integer : i8
        }
        return %result : i8
      }
    })mlir",
                                             &context);
  ASSERT_TRUE(program);
  EXPECT_TRUE(failed(convertJeffToQCO(*program)));
}

TEST(JeffRoundTripRegressionTest,
     RejectsLiveComputedArraysInMutatingControlFlow) {
  MLIRContext context;
  context.loadDialect<cbit::CBitDialect, arith::ArithDialect, func::FuncDialect,
                      qco::QCODialect, mlir::jeff::JeffDialect>();
  constexpr llvm::StringLiteral source = R"mlir(
    module attributes {jeff.entrypoint = 0 : ui16, jeff.strings = ["main"]} {
      func.func @main(%select: i1, %initial: i1) -> (tensor<1xi1>, tensor<1xi1>) {
        %length = jeff.int_const32(1) : i32
        %index = jeff.int_const32(0) : i32
        %bit = jeff.int_const1(true) : i1
        %zero = jeff.int_array_zero(%length) : tensor<1xi1>
        %old = jeff.int_array_set_index(%index) %zero %initial
            : i32, tensor<1xi1>, i1 -> tensor<1xi1>
        %result = jeff.switch (%select, %old, %index, %bit)
            : (i1, tensor<1xi1>, i32, i1) -> (tensor<1xi1>)
        case 0 args(%array, %idx, %value) {
          jeff.yield %array : tensor<1xi1>
        }
        case 1 args(%array, %idx, %value) {
          %new = jeff.int_array_set_index(%idx) %array %value
              : i32, tensor<1xi1>, i1 -> tensor<1xi1>
          jeff.yield %new : tensor<1xi1>
        }
        default args(%array, %idx, %value) {
          jeff.yield %array : tensor<1xi1>
        }
        return %old, %result : tensor<1xi1>, tensor<1xi1>
      }
    })mlir";
  for (StringRef oldUse : {"outside", "inside", "duplicate"}) {
    SCOPED_TRACE(oldUse.str());
    auto program = parseSourceString<ModuleOp>(source, &context);
    ASSERT_TRUE(program);
    if (oldUse != "outside") {
      auto main = program->lookupSymbol<func::FuncOp>("main");
      auto returned =
          cast<func::ReturnOp>(main.getBody().front().getTerminator());
      returned->setOperand(0, returned.getOperand(1));
      auto selection = *main.getOps<mlir::jeff::SwitchOp>().begin();
      auto& branch = selection.getBranches()[1].front();
      if (oldUse == "duplicate") {
        auto old = selection.getInValues().front();
        selection.getInValuesMutable().append(old);
        for (auto& region : selection->getRegions()) {
          region.front().addArgument(old.getType(), old.getLoc());
        }
        branch.getTerminator()->setOperand(0, branch.getArguments().back());
      } else {
        branch.getTerminator()->setOperand(0, branch.getArgument(0));
      }
    }
    ASSERT_TRUE(succeeded(verify(*program)));
    EXPECT_TRUE(failed(convertJeffToQCO(*program)));
  }
}

TEST(JeffRoundTripRegressionTest, RejectsLoopLocalArrayResults) {
  MLIRContext context;
  context.loadDialect<func::FuncDialect, mlir::jeff::JeffDialect>();
  for (const auto* body : {
           "%result = jeff.float_array_const64([2.0]) : tensor<1xf64>",
           "%value = jeff.float_const64(2.0) : f64 "
           "%result = jeff.float_array_set_index(%iv) %array %value "
           ": i32, tensor<1xf64>, f64 -> tensor<1xf64> "
           "%old = jeff.float_array_get_index(%iv) %array "
           ": i32, tensor<1xf64> -> f64",
       }) {
    SCOPED_TRACE(body);
    auto program = parseSourceString<ModuleOp>(
        std::string(R"mlir(module attributes {jeff.entrypoint = 0 : ui16} {
          func.func @main() -> f64 {
            %zero = jeff.int_const32(0) : i32
            %one = jeff.int_const32(1) : i32
            %initial = jeff.float_array_const64([0.5]) : tensor<1xf64>
            %out = jeff.for %iv = %zero to %one step %one args(%array = %initial)
                -> (tensor<1xf64>) : i32 {
        )mlir") +
            body + R"mlir(
              jeff.yield %result : tensor<1xf64>
            }
            %value = jeff.float_array_get_index(%zero) %out : i32, tensor<1xf64> -> f64
            return %value : f64
          }
        })mlir",
        &context);
    ASSERT_TRUE(program);
    ASSERT_TRUE(succeeded(verify(*program)));
    EXPECT_TRUE(failed(convertJeffToQCO(*program)));
  }
}

TEST(JeffRoundTripRegressionTest, AcceptsArrayLengthAfterSwitchUpdate) {
  MLIRContext context;
  context.loadDialect<cbit::CBitDialect, arith::ArithDialect, func::FuncDialect,
                      memref::MemRefDialect, qco::QCODialect,
                      mlir::jeff::JeffDialect>();
  for (const bool floating : {false, true}) {
    SCOPED_TRACE(floating);
    const auto* type = floating ? "f64" : "i1";
    // A float tensor result would preserve value semantics instead of memrefs.
    const auto* results = floating ? "i32" : "tensor<1xi1>, i32";
    auto program = parseSourceString<ModuleOp>(
        llvm::formatv(R"mlir(
    module attributes {{jeff.entrypoint = 0 : ui16, jeff.strings = ["main"]} {{
      func.func @main(%select: i1) -> ({2}) {{
        %size = jeff.int_const32(1) : i32
        %index = jeff.int_const32(0) : i32
        %value = {3} : {0}
        %old = {4} : tensor<1x{0}>
        %result = jeff.switch (%select, %old, %index, %value)
            : (i1, tensor<1x{0}>, i32, {0}) -> (tensor<1x{0}>)
        case 0 args(%array, %idx, %element) {{
          jeff.yield %array : tensor<1x{0}>
        }
        case 1 args(%array, %idx, %element) {{
          %new = jeff.{1}_array_set_index(%idx) %array %element
              : i32, tensor<1x{0}>, {0} -> tensor<1x{0}>
          jeff.yield %new : tensor<1x{0}>
        }
        default args(%array, %idx, %element) {{
          jeff.yield %array : tensor<1x{0}>
        }
        %length = jeff.{1}_array_length %old : tensor<1x{0}> -> i32
        return {5}%length : {2}
      }
    })mlir",
                      type, floating ? "float" : "int", results,
                      floating ? "jeff.float_const64(1.0)"
                               : "jeff.int_const1(true)",
                      floating ? "jeff.float_array_const64([0.0])"
                               : "jeff.int_array_zero(%size)",
                      floating ? "" : "%result, ")
            .str(),
        &context);
    ASSERT_TRUE(program);
    ASSERT_TRUE(succeeded(verify(*program)));
    ASSERT_TRUE(succeeded(convertJeffToQCO(*program)));
    EXPECT_TRUE(succeeded(verify(*program)));
    size_t allocations = 0;
    size_t snapshots = 0;
    program->walk([&](Operation* op) {
      allocations +=
          floating ? isa<memref::AllocaOp>(op) : isa<cbit::AllocOp>(op);
      snapshots += isa<cbit::ReadOp, cbit::WriteOp, memref::CopyOp>(op);
    });
    EXPECT_EQ(allocations, 1);
    EXPECT_EQ(snapshots, 0);
  }
}

TEST(JeffRoundTripRegressionTest, PreservesClassicalIfResults) {
  DialectRegistry registry;
  registry.insert<mlir::mqt::MQTDialect, arith::ArithDialect, cbit::CBitDialect,
                  func::FuncDialect, mlir::jeff::JeffDialect, qco::QCODialect,
                  scf::SCFDialect>();
  MLIRContext context(registry);
  context.loadAllAvailableDialects();

  constexpr llvm::StringLiteral source = R"mlir(
module {
  func.func @main(%condition: i1) -> i64
      attributes {mqt.entry_point} {
    %q0 = qco.alloc : !qco.qubit
    %then = arith.constant 1 : i64
    %else = arith.constant 2 : i64
    %result, %q1 = qco.if %condition args(%arg = %q0)
        -> (i64, !qco.qubit) {
      qco.yield %then, %arg : i64, !qco.qubit
    } else args(%arg = %q0) {
      qco.yield %else, %arg : i64, !qco.qubit
    }
    qco.sink %q1 : !qco.qubit
    return %result : i64
  }
}
)mlir";

  auto moduleOp = parseSourceString<ModuleOp>(source, &context);
  ASSERT_TRUE(moduleOp);
  ASSERT_TRUE(succeeded(verify(*moduleOp)));

  ASSERT_TRUE(succeeded(convertQCOToJeff(*moduleOp)));
  ASSERT_TRUE(succeeded(verify(*moduleOp)));
  ASSERT_TRUE(succeeded(convertJeffToQCO(*moduleOp)));
  EXPECT_TRUE(succeeded(verify(*moduleOp)));
  auto function = *moduleOp->getOps<func::FuncOp>().begin();
  EXPECT_TRUE(function.getResultTypes().front().isInteger(64));
}

TEST(JeffRoundTripRegressionTest, RejectsLegacyClassicalMemref) {
  DialectRegistry registry;
  registry.insert<mlir::mqt::MQTDialect, arith::ArithDialect, cbit::CBitDialect,
                  func::FuncDialect, mlir::jeff::JeffDialect,
                  memref::MemRefDialect, qco::QCODialect, scf::SCFDialect>();
  MLIRContext context(registry);
  context.loadAllAvailableDialects();

  constexpr llvm::StringLiteral source = R"mlir(
module {
  func.func @main(%size: index) -> memref<?xi1>
      attributes {mqt.entry_point} {
    %c = memref.alloc(%size) : memref<?xi1>
    return %c : memref<?xi1>
  }
}
)mlir";
  auto moduleOp = parseSourceString<ModuleOp>(source, &context);
  ASSERT_TRUE(moduleOp);
  ASSERT_TRUE(succeeded(verify(*moduleOp)));
  EXPECT_TRUE(failed(convertQCOToJeff(*moduleOp)));
}

TEST_P(JeffRoundTripTest, ProgramEquivalence) {
  SCOPED_TRACE(
      llvm::formatv("JeffRoundTrip: {0}, original={1}, reference={2}",
                    GetParam().name,
                    ::mqt::test::displayName(GetParam().programBuilder.name),
                    ::mqt::test::displayName(GetParam().referenceBuilder.name))
          .str());
  const auto& [nameStr, programBuilder, referenceBuilder,
               expectPowAfterCleanup] = GetParam();
  const auto name = " (" + nameStr + ")";
  ::mqt::test::DeferredPrinter printer;

  auto program = ::mqt::test::buildMLIRProgram(context.get(), programBuilder);
  ASSERT_TRUE(program);
  if (expectPowAfterCleanup) {
    makePowUParameterDynamic(*program);
  }
  printer.record(program.get(), "Original QCO IR" + name);
  EXPECT_TRUE(verify(*program).succeeded());

  ASSERT_TRUE(succeeded(runPassPipeline(program.get(), "simplify-quantum")));
  EXPECT_TRUE(runQCOCleanupPipeline(program.get()).succeeded());
  printer.record(program.get(), "Canonicalized QCO IR" + name);
  EXPECT_TRUE(verify(*program).succeeded());
  if (expectPowAfterCleanup) {
    size_t powCount = 0;
    program->walk([&](qco::PowOp) { ++powCount; });
    EXPECT_EQ(powCount, 1U);
  }

  EXPECT_TRUE(succeeded(convertQCOToJeff(program.get())));
  printer.record(program.get(), "Converted jeff IR" + name);
  EXPECT_TRUE(verify(*program).succeeded());

  ASSERT_TRUE(succeeded(runJeffCleanupPipeline(*program)));

  printer.record(program.get(), "Canonicalized Converted jeff IR" + name);
  EXPECT_TRUE(verify(*program).succeeded());

  // Serialize and deserialize to ensure the jeff program is valid
  auto data = serialize(*program);
  program = deserialize(context.get(), data);

  EXPECT_TRUE(succeeded(convertJeffToQCO(program.get())));
  printer.record(program.get(), "Converted QCO IR" + name);
  EXPECT_TRUE(verify(*program).succeeded());

  ASSERT_TRUE(succeeded(runPassPipeline(program.get(), "simplify-quantum")));
  EXPECT_TRUE(runQCOCleanupPipeline(program.get()).succeeded());
  printer.record(program.get(), "Canonicalized Converted QCO IR" + name);
  EXPECT_TRUE(verify(*program).succeeded());

  auto reference =
      ::mqt::test::buildMLIRProgram(context.get(), referenceBuilder);
  ASSERT_TRUE(reference);
  if (expectPowAfterCleanup) {
    makePowUParameterDynamic(*reference);
  }
  printer.record(reference.get(), "Reference QCO IR" + name);
  EXPECT_TRUE(verify(*reference).succeeded());

  ASSERT_TRUE(succeeded(runPassPipeline(reference.get(), "simplify-quantum")));
  EXPECT_TRUE(runQCOCleanupPipeline(reference.get()).succeeded());
  qco::scalarizeLocalRegisters(*reference);
  ASSERT_TRUE(succeeded(runPassPipeline(*reference, "canonicalize")));
  printer.record(reference.get(), "Canonicalized Reference QCO IR" + name);
  EXPECT_TRUE(verify(*reference).succeeded());

  // A result array can now be created at its final write. Match independent
  // output allocations by return position instead of their creation order.
  for (auto mod : {program.get(), reference.get()}) {
    auto& block = mod.lookupSymbol<func::FuncOp>("main").front();
    for (auto result : block.getTerminator()->getOperands()) {
      if (auto alloc = result.getDefiningOp<cbit::AllocOp>()) {
        alloc->moveBefore(&block, block.begin());
      }
    }
  }
  EXPECT_TRUE(
      areModulesEquivalentWithPermutations(program.get(), reference.get()));
}

/// \name JeffRoundTrip/Modifiers/CtrlOp.cpp
/// @{
INSTANTIATE_TEST_SUITE_P(QCOCtrlOpTest, JeffRoundTripTest,
                         testing::Values(JeffRoundTripTestCase{
                             "CtrlTwo", MQT_NAMED_BUILDER(qco::ctrlTwo),
                             MQT_NAMED_BUILDER(qco::ctrlTwoUnrolled)}));
/// @}

/// \name JeffRoundTrip/Modifiers/InvOp.cpp
/// @{
INSTANTIATE_TEST_SUITE_P(
    QCOInvOpTest, JeffRoundTripTest,
    testing::Values(
        JeffRoundTripTestCase{"InvTwo", MQT_NAMED_BUILDER(qco::invTwo),
                              MQT_NAMED_BUILDER(qco::invTwoUnrolled)},
        JeffRoundTripTestCase{"InverseiSWAP",
                              MQT_NAMED_BUILDER(qco::inverseIswap),
                              MQT_NAMED_BUILDER(qco::inverseIswap)},
        JeffRoundTripTestCase{
            "InverseMultipleControllediSWAP",
            MQT_NAMED_BUILDER(qco::inverseMultipleControlledIswap),
            MQT_NAMED_BUILDER(qco::inverseMultipleControlledIswap)},
        JeffRoundTripTestCase{"InverseDCX", MQT_NAMED_BUILDER(qco::inverseDcx),
                              MQT_NAMED_BUILDER(qco::inverseDcx)},
        JeffRoundTripTestCase{
            "InverseMultipleControlledDCX",
            MQT_NAMED_BUILDER(qco::inverseMultipleControlledDcx),
            MQT_NAMED_BUILDER(qco::inverseMultipleControlledDcx)}));
/// @}

/// \name JeffRoundTrip/Modifiers/PowOp.cpp
/// @{
INSTANTIATE_TEST_SUITE_P(
    QCOPowOpTest, JeffRoundTripTest,
    testing::Values(
        JeffRoundTripTestCase{"PowEvenH", MQT_NAMED_BUILDER(qco::powEvenH),
                              MQT_NAMED_BUILDER(qco::alloc1QubitRegister)},
        JeffRoundTripTestCase{"PowOddH", MQT_NAMED_BUILDER(qco::powOddH),
                              MQT_NAMED_BUILDER(qco::h)},
        JeffRoundTripTestCase{"PowRxScaled",
                              MQT_NAMED_BUILDER(qco::powRxScaled),
                              MQT_NAMED_BUILDER(qco::rxScaled)},
        JeffRoundTripTestCase{"PowDCX", MQT_NAMED_BUILDER(powDcx),
                              MQT_NAMED_BUILDER(powDcx)},
        JeffRoundTripTestCase{"PowInvDCX", MQT_NAMED_BUILDER(powInvDcx),
                              MQT_NAMED_BUILDER(powInvDcx)},
        JeffRoundTripTestCase{"CtrlPowDcx", MQT_NAMED_BUILDER(ctrlPowDcx),
                              MQT_NAMED_BUILDER(ctrlPowDcx)},
        JeffRoundTripTestCase{"CtrlPowInvDcx", MQT_NAMED_BUILDER(ctrlPowInvDcx),
                              MQT_NAMED_BUILDER(ctrlPowInvDcx)},
        JeffRoundTripTestCase{"PowU", MQT_NAMED_BUILDER(powU),
                              MQT_NAMED_BUILDER(powU), true}));
/// @}

/// \name JeffRoundTrip/Operations/StandardGates/BarrierOp.cpp
/// @{
INSTANTIATE_TEST_SUITE_P(
    QCOBarrierOpTest, JeffRoundTripTest,
    testing::Values(
        JeffRoundTripTestCase{"Barrier", MQT_NAMED_BUILDER(qco::barrier),
                              MQT_NAMED_BUILDER(qco::barrier)},
        JeffRoundTripTestCase{"BarrierTwoQubits",
                              MQT_NAMED_BUILDER(qco::barrierTwoQubits),
                              MQT_NAMED_BUILDER(qco::barrierTwoQubits)},
        JeffRoundTripTestCase{"BarrierMultipleQubits",
                              MQT_NAMED_BUILDER(qco::barrierMultipleQubits),
                              MQT_NAMED_BUILDER(qco::barrierMultipleQubits)}));
/// @}

/// \name JeffRoundTrip/Operations/StandardGates/DcxOp.cpp
/// @{
INSTANTIATE_TEST_SUITE_P(
    QCODCXOpTest, JeffRoundTripTest,
    testing::Values(
        JeffRoundTripTestCase{"DCX", MQT_NAMED_BUILDER(qco::dcx),
                              MQT_NAMED_BUILDER(qco::dcx)},
        JeffRoundTripTestCase{"SingleControlledDCX",
                              MQT_NAMED_BUILDER(qco::singleControlledDcx),
                              MQT_NAMED_BUILDER(qco::singleControlledDcx)},
        JeffRoundTripTestCase{"MultipleControlledDCX",
                              MQT_NAMED_BUILDER(qco::multipleControlledDcx),
                              MQT_NAMED_BUILDER(qco::multipleControlledDcx)}));
/// @}

/// \name JeffRoundTrip/Operations/StandardGates/EcrOp.cpp
/// @{
INSTANTIATE_TEST_SUITE_P(
    QCOECROpTest, JeffRoundTripTest,
    testing::Values(
        JeffRoundTripTestCase{"ECR", MQT_NAMED_BUILDER(qco::ecr),
                              MQT_NAMED_BUILDER(qco::ecr)},
        JeffRoundTripTestCase{"SingleControlledECR",
                              MQT_NAMED_BUILDER(qco::singleControlledEcr),
                              MQT_NAMED_BUILDER(qco::singleControlledEcr)},
        JeffRoundTripTestCase{"MultipleControlledECR",
                              MQT_NAMED_BUILDER(qco::multipleControlledEcr),
                              MQT_NAMED_BUILDER(qco::multipleControlledEcr)}));
/// @}

/// \name JeffRoundTrip/Operations/StandardGates/GphaseOp.cpp
/// @{
INSTANTIATE_TEST_SUITE_P(
    QCOGPhaseOpTest, JeffRoundTripTest,
    testing::Values(JeffRoundTripTestCase{"GlobalPhase",
                                          MQT_NAMED_BUILDER(qco::globalPhase),
                                          MQT_NAMED_BUILDER(qco::globalPhase)},
                    JeffRoundTripTestCase{
                        "SingleControlledGlobalPhase",
                        MQT_NAMED_BUILDER(qco::singleControlledGlobalPhase),
                        MQT_NAMED_BUILDER(qco::p)},
                    JeffRoundTripTestCase{
                        "MultipleControlledGlobalPhase",
                        MQT_NAMED_BUILDER(qco::multipleControlledGlobalPhase),
                        MQT_NAMED_BUILDER(qco::multipleControlledP)},
                    JeffRoundTripTestCase{
                        "InverseGlobalPhase",
                        MQT_NAMED_BUILDER(qco::inverseGlobalPhase),
                        MQT_NAMED_BUILDER(qco::globalPhase)}));
/// @}

/// \name JeffRoundTrip/Operations/StandardGates/HOp.cpp
/// @{
INSTANTIATE_TEST_SUITE_P(
    QCOHOpTest, JeffRoundTripTest,
    testing::Values(
        JeffRoundTripTestCase{"H", MQT_NAMED_BUILDER(qco::h),
                              MQT_NAMED_BUILDER(qco::h)},
        JeffRoundTripTestCase{"SingleControlledH",
                              MQT_NAMED_BUILDER(qco::singleControlledH),
                              MQT_NAMED_BUILDER(qco::singleControlledH)},
        JeffRoundTripTestCase{"MultipleControlledH",
                              MQT_NAMED_BUILDER(qco::multipleControlledH),
                              MQT_NAMED_BUILDER(qco::multipleControlledH)},
        JeffRoundTripTestCase{"HWithoutRegister",
                              MQT_NAMED_BUILDER(qco::hWithoutRegister),
                              MQT_NAMED_BUILDER(qco::hWithoutRegister)}));
/// @}

/// \name JeffRoundTrip/Operations/StandardGates/IswapOp.cpp
/// @{
INSTANTIATE_TEST_SUITE_P(
    QCOiSWAPOpTest, JeffRoundTripTest,
    testing::Values(
        JeffRoundTripTestCase{"iSWAP", MQT_NAMED_BUILDER(qco::iswap),
                              MQT_NAMED_BUILDER(qco::iswap)},
        JeffRoundTripTestCase{"SingleControllediSWAP",
                              MQT_NAMED_BUILDER(qco::singleControlledIswap),
                              MQT_NAMED_BUILDER(qco::singleControlledIswap)},
        JeffRoundTripTestCase{
            "MultipleControllediSWAP",
            MQT_NAMED_BUILDER(qco::multipleControlledIswap),
            MQT_NAMED_BUILDER(qco::multipleControlledIswap)}));
/// @}

/// \name JeffRoundTrip/Operations/StandardGates/POp.cpp
/// @{
INSTANTIATE_TEST_SUITE_P(
    QCOPOpTest, JeffRoundTripTest,
    testing::Values(
        JeffRoundTripTestCase{"P", MQT_NAMED_BUILDER(qco::p),
                              MQT_NAMED_BUILDER(qco::p)},
        JeffRoundTripTestCase{"SingleControlledP",
                              MQT_NAMED_BUILDER(qco::singleControlledP),
                              MQT_NAMED_BUILDER(qco::singleControlledP)},
        JeffRoundTripTestCase{"MultipleControlledP",
                              MQT_NAMED_BUILDER(qco::multipleControlledP),
                              MQT_NAMED_BUILDER(qco::multipleControlledP)}));
/// @}

/// \name JeffRoundTrip/Operations/StandardGates/RCCXOp.cpp
/// @{
INSTANTIATE_TEST_SUITE_P(
    QCORCCXOpTest, JeffRoundTripTest,
    testing::Values(
        JeffRoundTripTestCase{"RCCX", MQT_NAMED_BUILDER(qco::rccx),
                              MQT_NAMED_BUILDER(qco::rccx)},
        JeffRoundTripTestCase{"SingleControlledRCCX",
                              MQT_NAMED_BUILDER(qco::singleControlledRccx),
                              MQT_NAMED_BUILDER(qco::singleControlledRccx)},
        JeffRoundTripTestCase{"MultipleControlledRCCX",
                              MQT_NAMED_BUILDER(qco::multipleControlledRccx),
                              MQT_NAMED_BUILDER(qco::multipleControlledRccx)}));
/// @}

/// \name JeffRoundTrip/Operations/StandardGates/ROp.cpp
/// @{
INSTANTIATE_TEST_SUITE_P(
    QCOROpTest, JeffRoundTripTest,
    testing::Values(
        JeffRoundTripTestCase{"R", MQT_NAMED_BUILDER(qco::r),
                              MQT_NAMED_BUILDER(qco::r)},
        JeffRoundTripTestCase{"SingleControlledR",
                              MQT_NAMED_BUILDER(qco::singleControlledR),
                              MQT_NAMED_BUILDER(qco::singleControlledR)},
        JeffRoundTripTestCase{"MultipleControlledR",
                              MQT_NAMED_BUILDER(qco::multipleControlledR),
                              MQT_NAMED_BUILDER(qco::multipleControlledR)}));
/// @}

/// \name JeffRoundTrip/Operations/StandardGates/RxOp.cpp
/// @{
INSTANTIATE_TEST_SUITE_P(
    QCORXOpTest, JeffRoundTripTest,
    testing::Values(
        JeffRoundTripTestCase{"RX", MQT_NAMED_BUILDER(qco::rx),
                              MQT_NAMED_BUILDER(qco::rx)},
        JeffRoundTripTestCase{"SingleControlledRX",
                              MQT_NAMED_BUILDER(qco::singleControlledRx),
                              MQT_NAMED_BUILDER(qco::singleControlledRx)},
        JeffRoundTripTestCase{"MultipleControlledRX",
                              MQT_NAMED_BUILDER(qco::multipleControlledRx),
                              MQT_NAMED_BUILDER(qco::multipleControlledRx)}));
/// @}

/// \name JeffRoundTrip/Operations/StandardGates/RxxOp.cpp
/// @{
INSTANTIATE_TEST_SUITE_P(
    QCORXXOpTest, JeffRoundTripTest,
    testing::Values(
        JeffRoundTripTestCase{"RXX", MQT_NAMED_BUILDER(qco::rxx),
                              MQT_NAMED_BUILDER(qco::rxx)},
        JeffRoundTripTestCase{"SingleControlledRXX",
                              MQT_NAMED_BUILDER(qco::singleControlledRxx),
                              MQT_NAMED_BUILDER(qco::singleControlledRxx)},
        JeffRoundTripTestCase{"MultipleControlledRXX",
                              MQT_NAMED_BUILDER(qco::multipleControlledRxx),
                              MQT_NAMED_BUILDER(qco::multipleControlledRxx)}));
/// @}

/// \name JeffRoundTrip/Operations/StandardGates/RyOp.cpp
/// @{
INSTANTIATE_TEST_SUITE_P(
    QCORYOpTest, JeffRoundTripTest,
    testing::Values(
        JeffRoundTripTestCase{"RY", MQT_NAMED_BUILDER(qco::ry),
                              MQT_NAMED_BUILDER(qco::ry)},
        JeffRoundTripTestCase{"SingleControlledRY",
                              MQT_NAMED_BUILDER(qco::singleControlledRy),
                              MQT_NAMED_BUILDER(qco::singleControlledRy)},
        JeffRoundTripTestCase{"MultipleControlledRY",
                              MQT_NAMED_BUILDER(qco::multipleControlledRy),
                              MQT_NAMED_BUILDER(qco::multipleControlledRy)}));
/// @}

/// \name JeffRoundTrip/Operations/StandardGates/RyyOp.cpp
/// @{
INSTANTIATE_TEST_SUITE_P(
    QCORYYOpTest, JeffRoundTripTest,
    testing::Values(
        JeffRoundTripTestCase{"RYY", MQT_NAMED_BUILDER(qco::ryy),
                              MQT_NAMED_BUILDER(qco::ryy)},
        JeffRoundTripTestCase{"SingleControlledRYY",
                              MQT_NAMED_BUILDER(qco::singleControlledRyy),
                              MQT_NAMED_BUILDER(qco::singleControlledRyy)},
        JeffRoundTripTestCase{"MultipleControlledRYY",
                              MQT_NAMED_BUILDER(qco::multipleControlledRyy),
                              MQT_NAMED_BUILDER(qco::multipleControlledRyy)}));
/// @}

/// \name JeffRoundTrip/Operations/StandardGates/RzOp.cpp
/// @{
INSTANTIATE_TEST_SUITE_P(
    QCORZOpTest, JeffRoundTripTest,
    testing::Values(
        JeffRoundTripTestCase{"RZ", MQT_NAMED_BUILDER(qco::rz),
                              MQT_NAMED_BUILDER(qco::rz)},
        JeffRoundTripTestCase{"SingleControlledRZ",
                              MQT_NAMED_BUILDER(qco::singleControlledRz),
                              MQT_NAMED_BUILDER(qco::singleControlledRz)},
        JeffRoundTripTestCase{"MultipleControlledRZ",
                              MQT_NAMED_BUILDER(qco::multipleControlledRz),
                              MQT_NAMED_BUILDER(qco::multipleControlledRz)}));
/// @}

/// \name JeffRoundTrip/Operations/StandardGates/RzxOp.cpp
/// @{
INSTANTIATE_TEST_SUITE_P(
    QCORZXOpTest, JeffRoundTripTest,
    testing::Values(
        JeffRoundTripTestCase{"RZX", MQT_NAMED_BUILDER(qco::rzx),
                              MQT_NAMED_BUILDER(qco::rzx)},
        JeffRoundTripTestCase{"SingleControlledRZX",
                              MQT_NAMED_BUILDER(qco::singleControlledRzx),
                              MQT_NAMED_BUILDER(qco::singleControlledRzx)},
        JeffRoundTripTestCase{"MultipleControlledRZX",
                              MQT_NAMED_BUILDER(qco::multipleControlledRzx),
                              MQT_NAMED_BUILDER(qco::multipleControlledRzx)}));
/// @}

/// \name JeffRoundTrip/Operations/StandardGates/RzzOp.cpp
/// @{
INSTANTIATE_TEST_SUITE_P(
    QCORZZOpTest, JeffRoundTripTest,
    testing::Values(
        JeffRoundTripTestCase{"RZZ", MQT_NAMED_BUILDER(qco::rzz),
                              MQT_NAMED_BUILDER(qco::rzz)},
        JeffRoundTripTestCase{"SingleControlledRZZ",
                              MQT_NAMED_BUILDER(qco::singleControlledRzz),
                              MQT_NAMED_BUILDER(qco::singleControlledRzz)},
        JeffRoundTripTestCase{"MultipleControlledRZZ",
                              MQT_NAMED_BUILDER(qco::multipleControlledRzz),
                              MQT_NAMED_BUILDER(qco::multipleControlledRzz)}));
/// @}

/// \name JeffRoundTrip/Operations/StandardGates/SOp.cpp
/// @{
INSTANTIATE_TEST_SUITE_P(
    QCOSOpTest, JeffRoundTripTest,
    testing::Values(
        JeffRoundTripTestCase{"S", MQT_NAMED_BUILDER(qco::s),
                              MQT_NAMED_BUILDER(qco::s)},
        JeffRoundTripTestCase{"SingleControlledS",
                              MQT_NAMED_BUILDER(qco::singleControlledS),
                              MQT_NAMED_BUILDER(qco::singleControlledS)},
        JeffRoundTripTestCase{"MultipleControlledS",
                              MQT_NAMED_BUILDER(qco::multipleControlledS),
                              MQT_NAMED_BUILDER(qco::multipleControlledS)}));
/// @}

/// \name JeffRoundTrip/Operations/StandardGates/SdgOp.cpp
/// @{
INSTANTIATE_TEST_SUITE_P(
    QCOSdgOpTest, JeffRoundTripTest,
    testing::Values(
        JeffRoundTripTestCase{"Sdg", MQT_NAMED_BUILDER(qco::sdg),
                              MQT_NAMED_BUILDER(qco::sdg)},
        JeffRoundTripTestCase{"SingleControlledSdg",
                              MQT_NAMED_BUILDER(qco::singleControlledSdg),
                              MQT_NAMED_BUILDER(qco::singleControlledSdg)},
        JeffRoundTripTestCase{"MultipleControlledSdg",
                              MQT_NAMED_BUILDER(qco::multipleControlledSdg),
                              MQT_NAMED_BUILDER(qco::multipleControlledSdg)}));
/// @}

/// \name JeffRoundTrip/Operations/StandardGates/SwapOp.cpp
/// @{
INSTANTIATE_TEST_SUITE_P(
    QCOSWAPOpTest, JeffRoundTripTest,
    testing::Values(
        JeffRoundTripTestCase{"SWAP", MQT_NAMED_BUILDER(qco::swap),
                              MQT_NAMED_BUILDER(qco::swap)},
        JeffRoundTripTestCase{"SingleControlledSWAP",
                              MQT_NAMED_BUILDER(qco::singleControlledSwap),
                              MQT_NAMED_BUILDER(qco::singleControlledSwap)},
        JeffRoundTripTestCase{"MultipleControlledSWAP",
                              MQT_NAMED_BUILDER(qco::multipleControlledSwap),
                              MQT_NAMED_BUILDER(qco::multipleControlledSwap)}));
/// @}

/// \name JeffRoundTrip/Operations/StandardGates/SxOp.cpp
/// @{
INSTANTIATE_TEST_SUITE_P(
    QCOSXOpTest, JeffRoundTripTest,
    testing::Values(
        JeffRoundTripTestCase{"SX", MQT_NAMED_BUILDER(qco::sx),
                              MQT_NAMED_BUILDER(qco::sx)},
        JeffRoundTripTestCase{"SingleControlledSX",
                              MQT_NAMED_BUILDER(qco::singleControlledSx),
                              MQT_NAMED_BUILDER(qco::singleControlledSx)},
        JeffRoundTripTestCase{"MultipleControlledSX",
                              MQT_NAMED_BUILDER(qco::multipleControlledSx),
                              MQT_NAMED_BUILDER(qco::multipleControlledSx)}));
/// @}

/// \name JeffRoundTrip/Operations/StandardGates/SxdgOp.cpp
/// @{
INSTANTIATE_TEST_SUITE_P(
    QCOSXdgOpTest, JeffRoundTripTest,
    testing::Values(
        JeffRoundTripTestCase{"SXdg", MQT_NAMED_BUILDER(qco::sxdg),
                              MQT_NAMED_BUILDER(qco::sxdg)},
        JeffRoundTripTestCase{"SingleControlledSXdg",
                              MQT_NAMED_BUILDER(qco::singleControlledSxdg),
                              MQT_NAMED_BUILDER(qco::singleControlledSxdg)},
        JeffRoundTripTestCase{"MultipleControlledSXdg",
                              MQT_NAMED_BUILDER(qco::multipleControlledSxdg),
                              MQT_NAMED_BUILDER(qco::multipleControlledSxdg)}));
/// @}

/// \name JeffRoundTrip/Operations/StandardGates/TOp.cpp
/// @{
INSTANTIATE_TEST_SUITE_P(
    QCOTOpTest, JeffRoundTripTest,
    testing::Values(
        JeffRoundTripTestCase{"T", MQT_NAMED_BUILDER(qco::t_),
                              MQT_NAMED_BUILDER(qco::t_)},
        JeffRoundTripTestCase{"SingleControlledT",
                              MQT_NAMED_BUILDER(qco::singleControlledT),
                              MQT_NAMED_BUILDER(qco::singleControlledT)},
        JeffRoundTripTestCase{"MultipleControlledT",
                              MQT_NAMED_BUILDER(qco::multipleControlledT),
                              MQT_NAMED_BUILDER(qco::multipleControlledT)}));
/// @}

/// \name JeffRoundTrip/Operations/StandardGates/TdgOp.cpp
/// @{
INSTANTIATE_TEST_SUITE_P(
    QCOTdgOpTest, JeffRoundTripTest,
    testing::Values(
        JeffRoundTripTestCase{"Tdg", MQT_NAMED_BUILDER(qco::tdg),
                              MQT_NAMED_BUILDER(qco::tdg)},
        JeffRoundTripTestCase{"SingleControlledTdg",
                              MQT_NAMED_BUILDER(qco::singleControlledTdg),
                              MQT_NAMED_BUILDER(qco::singleControlledTdg)},
        JeffRoundTripTestCase{"MultipleControlledTdg",
                              MQT_NAMED_BUILDER(qco::multipleControlledTdg),
                              MQT_NAMED_BUILDER(qco::multipleControlledTdg)}));
/// @}

/// \name JeffRoundTrip/Operations/StandardGates/U2Op.cpp
/// @{
INSTANTIATE_TEST_SUITE_P(
    QCOU2OpTest, JeffRoundTripTest,
    testing::Values(
        JeffRoundTripTestCase{"U2", MQT_NAMED_BUILDER(qco::u2),
                              MQT_NAMED_BUILDER(qco::u2)},
        JeffRoundTripTestCase{"SingleControlledU2",
                              MQT_NAMED_BUILDER(qco::singleControlledU2),
                              MQT_NAMED_BUILDER(qco::singleControlledU2)},
        JeffRoundTripTestCase{"MultipleControlledU2",
                              MQT_NAMED_BUILDER(qco::multipleControlledU2),
                              MQT_NAMED_BUILDER(qco::multipleControlledU2)}));
/// @}

/// \name JeffRoundTrip/Operations/StandardGates/UOp.cpp
/// @{
INSTANTIATE_TEST_SUITE_P(
    QCOUOpTest, JeffRoundTripTest,
    testing::Values(
        JeffRoundTripTestCase{"U", MQT_NAMED_BUILDER(qco::u),
                              MQT_NAMED_BUILDER(qco::u)},
        JeffRoundTripTestCase{"SingleControlledU",
                              MQT_NAMED_BUILDER(qco::singleControlledU),
                              MQT_NAMED_BUILDER(qco::singleControlledU)},
        JeffRoundTripTestCase{"MultipleControlledU",
                              MQT_NAMED_BUILDER(qco::multipleControlledU),
                              MQT_NAMED_BUILDER(qco::multipleControlledU)}));
/// @}

/// \name JeffRoundTrip/Operations/StandardGates/XOp.cpp
/// @{
INSTANTIATE_TEST_SUITE_P(
    QCOXOpTest, JeffRoundTripTest,
    testing::Values(
        JeffRoundTripTestCase{"X", MQT_NAMED_BUILDER(qco::x),
                              MQT_NAMED_BUILDER(qco::x)},
        JeffRoundTripTestCase{"SingleControlledX",
                              MQT_NAMED_BUILDER(qco::singleControlledX),
                              MQT_NAMED_BUILDER(qco::singleControlledX)},
        JeffRoundTripTestCase{"MultipleControlledX",
                              MQT_NAMED_BUILDER(qco::multipleControlledX),
                              MQT_NAMED_BUILDER(qco::multipleControlledX)}));
/// @}

/// \name JeffRoundTrip/Operations/StandardGates/XxMinusYyOp.cpp
/// @{
INSTANTIATE_TEST_SUITE_P(
    QCOXXMinusYYOpTest, JeffRoundTripTest,
    testing::Values(JeffRoundTripTestCase{"XXMinusYY",
                                          MQT_NAMED_BUILDER(qco::xxMinusYY),
                                          MQT_NAMED_BUILDER(qco::xxMinusYY)},
                    JeffRoundTripTestCase{
                        "SingleControlledXXMinusYY",
                        MQT_NAMED_BUILDER(qco::singleControlledXxMinusYY),
                        MQT_NAMED_BUILDER(qco::singleControlledXxMinusYY)},
                    JeffRoundTripTestCase{
                        "MultipleControlledXXMinusYY",
                        MQT_NAMED_BUILDER(qco::multipleControlledXxMinusYY),
                        MQT_NAMED_BUILDER(qco::multipleControlledXxMinusYY)}));
/// @}

/// \name JeffRoundTrip/Operations/StandardGates/XxPlusYyOp.cpp
/// @{
INSTANTIATE_TEST_SUITE_P(
    QCOXXPlusYYOpTest, JeffRoundTripTest,
    testing::Values(
        JeffRoundTripTestCase{"XXPlusYY", MQT_NAMED_BUILDER(qco::xxPlusYY),
                              MQT_NAMED_BUILDER(qco::xxPlusYY)},
        JeffRoundTripTestCase{"SingleControlledXXPlusYY",
                              MQT_NAMED_BUILDER(qco::singleControlledXxPlusYY),
                              MQT_NAMED_BUILDER(qco::singleControlledXxPlusYY)},
        JeffRoundTripTestCase{
            "MultipleControlledXXPlusYY",
            MQT_NAMED_BUILDER(qco::multipleControlledXxPlusYY),
            MQT_NAMED_BUILDER(qco::multipleControlledXxPlusYY)}));
/// @}

/// \name JeffRoundTrip/Operations/StandardGates/YOp.cpp
/// @{
INSTANTIATE_TEST_SUITE_P(
    QCOYOpTest, JeffRoundTripTest,
    testing::Values(
        JeffRoundTripTestCase{"Y", MQT_NAMED_BUILDER(qco::y),
                              MQT_NAMED_BUILDER(qco::y)},
        JeffRoundTripTestCase{"SingleControlledY",
                              MQT_NAMED_BUILDER(qco::singleControlledY),
                              MQT_NAMED_BUILDER(qco::singleControlledY)},
        JeffRoundTripTestCase{"MultipleControlledY",
                              MQT_NAMED_BUILDER(qco::multipleControlledY),
                              MQT_NAMED_BUILDER(qco::multipleControlledY)}));
/// @}

/// \name JeffRoundTrip/Operations/StandardGates/ZOp.cpp
/// @{
INSTANTIATE_TEST_SUITE_P(
    QCOZOpTest, JeffRoundTripTest,
    testing::Values(
        JeffRoundTripTestCase{"Z", MQT_NAMED_BUILDER(qco::z),
                              MQT_NAMED_BUILDER(qco::z)},
        JeffRoundTripTestCase{"SingleControlledZ",
                              MQT_NAMED_BUILDER(qco::singleControlledZ),
                              MQT_NAMED_BUILDER(qco::singleControlledZ)},
        JeffRoundTripTestCase{"MultipleControlledZ",
                              MQT_NAMED_BUILDER(qco::multipleControlledZ),
                              MQT_NAMED_BUILDER(qco::multipleControlledZ)}));
/// @}

/// \name JeffRoundTrip/Operations/MeasureOp.cpp
/// @{
INSTANTIATE_TEST_SUITE_P(
    QCOMeasureOpTest, JeffRoundTripTest,
    testing::Values(
        JeffRoundTripTestCase{
            "SingleMeasurementToSingleBit",
            MQT_NAMED_BUILDER(qco::singleMeasurementToSingleBit),
            MQT_NAMED_BUILDER(qco::singleMeasurementToSingleBit)},
        JeffRoundTripTestCase{
            "RepeatedMeasurementToSameBit",
            MQT_NAMED_BUILDER(qco::repeatedMeasurementToSameBit),
            MQT_NAMED_BUILDER(lastMeasurement)},
        JeffRoundTripTestCase{
            "RepeatedMeasurementToDifferentBits",
            MQT_NAMED_BUILDER(qco::repeatedMeasurementToDifferentBits),
            MQT_NAMED_BUILDER(qco::repeatedMeasurementToDifferentBits)},
        JeffRoundTripTestCase{
            "MultipleClassicalRegistersAndMeasurements",
            MQT_NAMED_BUILDER(qco::multipleClassicalRegistersAndMeasurements),
            MQT_NAMED_BUILDER(qco::multipleClassicalRegistersAndMeasurements)},
        JeffRoundTripTestCase{
            "PartialMeasurementToRegister",
            MQT_NAMED_BUILDER(qco::partialMeasurementToRegister),
            MQT_NAMED_BUILDER(qco::partialMeasurementToRegister)},
        JeffRoundTripTestCase{
            "DynamicallyIndexedMeasurement",
            MQT_NAMED_BUILDER(qco::dynamicallyIndexedMeasurement),
            MQT_NAMED_BUILDER(qco::dynamicallyIndexedMeasurement)},
        JeffRoundTripTestCase{
            "MeasurementWithoutRegisters",
            MQT_NAMED_BUILDER(qco::measurementWithoutRegisters),
            MQT_NAMED_BUILDER(qco::measurementWithoutRegisters)}));
/// @}

/// \name JeffRoundTrip/Operations/ResetOp.cpp
/// @{
INSTANTIATE_TEST_SUITE_P(
    QCOResetOpTest, JeffRoundTripTest,
    testing::Values(
        JeffRoundTripTestCase{"ResetQubitAfterSingleOp",
                              MQT_NAMED_BUILDER(qco::resetQubitAfterSingleOp),
                              MQT_NAMED_BUILDER(qco::resetQubitAfterSingleOp)},
        JeffRoundTripTestCase{
            "ResetMultipleQubitsAfterSingleOp",
            MQT_NAMED_BUILDER(qco::resetMultipleQubitsAfterSingleOp),
            MQT_NAMED_BUILDER(qco::resetMultipleQubitsAfterSingleOp)}));
/// @}

/// \name JeffRoundTrip/Operations/IfOp.cpp
/// @{
INSTANTIATE_TEST_SUITE_P(
    QCOIfOpTest, JeffRoundTripTest,
    testing::Values(
        JeffRoundTripTestCase{"SimpleIf", MQT_NAMED_BUILDER(qco::simpleIf),
                              MQT_NAMED_BUILDER(qco::simpleIf)},
        JeffRoundTripTestCase{"IfElse", MQT_NAMED_BUILDER(qco::ifElse),
                              MQT_NAMED_BUILDER(qco::ifElse)},
        JeffRoundTripTestCase{"IfTwoQubits",
                              MQT_NAMED_BUILDER(qco::ifTwoQubits),
                              MQT_NAMED_BUILDER(qco::ifTwoQubits)},
        JeffRoundTripTestCase{"IfWithMeasurement",
                              MQT_NAMED_BUILDER(qco::ifWithMeasurement),
                              MQT_NAMED_BUILDER(qco::ifWithMeasurement)},
        JeffRoundTripTestCase{"IfWithCreg", MQT_NAMED_BUILDER(qco::ifWithCreg),
                              MQT_NAMED_BUILDER(qco::ifWithCreg)},
        JeffRoundTripTestCase{"IfWithAngle", MQT_NAMED_BUILDER(ifWithAngle),
                              MQT_NAMED_BUILDER(ifWithAngle)},
        JeffRoundTripTestCase{"NestedIfOpForLoop",
                              MQT_NAMED_BUILDER(qco::nestedIfOpForLoop),
                              MQT_NAMED_BUILDER(qco::nestedIfOpForLoop)},
        JeffRoundTripTestCase{"NestedIfOpForLoopWithAngle",
                              MQT_NAMED_BUILDER(nestedIfOpForLoopWithAngle),
                              MQT_NAMED_BUILDER(nestedIfOpForLoopWithAngle)},
        JeffRoundTripTestCase{
            "NestedIfWithCapturedMeasurement",
            MQT_NAMED_BUILDER(nestedIfWithCapturedMeasurement),
            MQT_NAMED_BUILDER(nestedIfWithCapturedMeasurement)}));
/// @}

/// \name JeffRoundTrip/Operations/ForOp.cpp
/// @{
INSTANTIATE_TEST_SUITE_P(
    SCFForOpTest, JeffRoundTripTest,
    testing::Values(
        JeffRoundTripTestCase{"SimpleForLoop",
                              MQT_NAMED_BUILDER(qco::simpleForLoop),
                              MQT_NAMED_BUILDER(qco::simpleForLoop)},
        JeffRoundTripTestCase{"ForLoopWithAngle",
                              MQT_NAMED_BUILDER(forLoopWithAngle),
                              MQT_NAMED_BUILDER(forLoopWithAngle)},
        JeffRoundTripTestCase{"ForLoopWithTwoMeasurements",
                              MQT_NAMED_BUILDER(forLoopWithTwoMeasurements),
                              MQT_NAMED_BUILDER(forLoopWithTwoMeasurements)},
        JeffRoundTripTestCase{"NestedForLoopIfOp",
                              MQT_NAMED_BUILDER(qco::nestedForLoopIfOp),
                              MQT_NAMED_BUILDER(qco::nestedForLoopIfOp)},
        JeffRoundTripTestCase{"NestedForLoopWhileOp",
                              MQT_NAMED_BUILDER(qco::nestedForLoopWhileOp),
                              MQT_NAMED_BUILDER(qco::nestedForLoopWhileOp)},
        JeffRoundTripTestCase{"NestedForLoopForOp",
                              MQT_NAMED_BUILDER(nestedForLoopForOp),
                              MQT_NAMED_BUILDER(nestedForLoopForOp)},
        JeffRoundTripTestCase{
            "NestedForLoopCtrlOpWithSeparateQubit",
            MQT_NAMED_BUILDER(qco::nestedForLoopCtrlOpWithSeparateQubit),
            MQT_NAMED_BUILDER(qco::nestedForLoopCtrlOpWithSeparateQubit)},
        JeffRoundTripTestCase{
            "NestedForLoopCtrlOpWithExtractedQubit",
            MQT_NAMED_BUILDER(qco::nestedForLoopCtrlOpWithExtractedQubit),
            MQT_NAMED_BUILDER(qco::nestedForLoopCtrlOpWithExtractedQubit)}));
/// @}

/// \name JeffRoundTrip/Operations/WhileOp.cpp
/// @{
INSTANTIATE_TEST_SUITE_P(
    SCFWhileOpTest, JeffRoundTripTest,
    testing::Values(
        JeffRoundTripTestCase{"SimpleWhile",
                              MQT_NAMED_BUILDER(qco::simpleWhileReset),
                              MQT_NAMED_BUILDER(qco::simpleWhileReset)},
        JeffRoundTripTestCase{"SimpleDoWhile",
                              MQT_NAMED_BUILDER(qco::simpleDoWhileReset),
                              MQT_NAMED_BUILDER(qco::simpleDoWhileReset)},
        JeffRoundTripTestCase{"NestedWhileOpIfOp",
                              MQT_NAMED_BUILDER(nestedWhileOpIfOp),
                              MQT_NAMED_BUILDER(nestedWhileOpIfOp)},
        JeffRoundTripTestCase{"WhileWithAngle",
                              MQT_NAMED_BUILDER(whileWithAngle),
                              MQT_NAMED_BUILDER(whileWithAngle)},
        JeffRoundTripTestCase{"WhileWithMeasurement",
                              MQT_NAMED_BUILDER(whileWithMeasurement),
                              MQT_NAMED_BUILDER(whileWithMeasurement)},
        JeffRoundTripTestCase{"WhileWithRead", MQT_NAMED_BUILDER(whileWithRead),
                              MQT_NAMED_BUILDER(whileWithRead)}));
/// @}
