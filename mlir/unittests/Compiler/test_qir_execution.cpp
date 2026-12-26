/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "dd/Edge.hpp"
#include "dd/Package.hpp"
#include "mqt/Compiler/Programs.h"
#include "mqt/Dialect/MQT/IR/MQTDialect.h"
#include "mqt/Dialect/QCO/Utils/DDFunctionality.h"
#include "mqt/Dialect/QIR/Execution/JIT/Session.h"
#include "mqt/Dialect/QIR/Execution/Runtime/Runtime.h"
#include "mqt/Dialect/QIR/Utils/QIRProfile.h"

#include "support/TestSupport.hpp"

#include "gtest/gtest.h"

#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <map>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <variant>
#include <vector>

using mqt::test::value;

static void expectOpenQASMSampling(std::string_view source,
                                   std::string_view expected) {
  auto qc = mlir::QCProgram::fromOpenQASMString(source);
  MQT_ASSERT_SUCCESS(qc);
  auto qco = std::move(*qc).intoQCO();
  MQT_ASSERT_SUCCESS(qco);
  auto sampled =
      mlir::qco::sample(mlir::mqt::getEntryPoint(qco->module()), 1, 42);
  MQT_ASSERT_SUCCESS(sampled);
  ASSERT_EQ(sampled->size(), 1);
  EXPECT_EQ(sampled->begin()->first, expected);
  auto restored = std::move(*qco).intoQC();
  MQT_ASSERT_SUCCESS(restored);
  auto qir = std::move(*restored).intoQIR(mlir::QIRProfile::Adaptive);
  MQT_ASSERT_SUCCESS(qir);
  const auto ir = std::move(*qir).intoLLVMIR();
  MQT_ASSERT_SUCCESS(ir);
  auto sessionOwner = value(qir::JitSession::create(
      *ir, "openqasm-slices", qir::Execution::Sampling, 42));
  auto& session = *sessionOwner;
  session.runtime().disableOutput();
  std::vector<std::string> shots;
  ASSERT_EQ(value(session.sample(1, shots)), 0);
  // The JIT exposes recording order; DD strings put output bit zero on the
  // right.
  EXPECT_EQ(shots, std::vector<std::string>(
                       1, std::string(expected.rbegin(), expected.rend())));
}

static void expectRegisterReadout(mlir::QCOProgram qco) {
  auto exported = value(
      mlir::runDefaultPipeline(qco.copy(), mlir::ProgramFormat::OpenQASM3));
  expectOpenQASMSampling(std::get<mlir::OpenQASMProgram>(exported).source,
                         "11");
  auto qc = value(std::move(qco).intoQC());
  auto restored = value(qc.copy().intoQCO());
  auto counts = value(
      mlir::qco::sample(mlir::mqt::getEntryPoint(restored.module()), 1, 42));
  ASSERT_EQ(counts.size(), 1);
  EXPECT_EQ(counts.begin()->first, "11");
  MQT_ASSERT_SUCCESS(std::move(restored).intoJeff());
  auto qir = value(std::move(qc).intoQIR(mlir::QIRProfile::Adaptive));
  auto session = value(qir::JitSession::create(
      value(std::move(qir).intoLLVMIR()), "rotate", qir::Execution::Sampling,
      42, nullptr, /*maxQubits=*/3));
  std::vector<std::string> shots;
  ASSERT_EQ(value(session->sample(2, shots)), 0);
  EXPECT_EQ(shots, (std::vector<std::string>{"11", "11"}));
}

TEST(QIRExecution, ExecutesRuntimeRegisterPermutation) {
  auto qco = value(mlir::QCOProgram::fromMLIRString(R"mlir(module {
    func.func private @read(%reg: tensor<3x!qco.qubit>, %slot: index) -> (i1, tensor<3x!qco.qubit>) {
      %tail, %q = qtensor.extract %reg[%slot] : tensor<3x!qco.qubit>
      %out, %result = qco.measure %q : !qco.qubit
      %all = qtensor.insert %out into %tail[%slot] : tensor<3x!qco.qubit>
      return %result, %all : i1, tensor<3x!qco.qubit>
    }
    func.func @main() -> (i1, i1) attributes {mqt.entry_point} {
      %n = arith.constant 3 : index
      %zero = arith.constant 0 : index
      %reg = qtensor.alloc(%n) : tensor<3x!qco.qubit>
      %rest, %q = qtensor.extract %reg[%zero] : tensor<3x!qco.qubit>
      %one = qco.x %q : !qco.qubit
      %w, %bit = qco.measure %one : !qco.qubit
      %c1 = arith.constant 1 : index
      %c2 = arith.constant 2 : index
      %cut = scf.if %bit -> index {
        scf.yield %c1 : index
      } else {
        scf.yield %zero : index
      }
      %marked = qtensor.insert %w into %rest[%zero] : tensor<3x!qco.qubit>
      %a, %b = qtensor.split %marked[%cut] : tensor<3x!qco.qubit> -> tensor<?x!qco.qubit>, tensor<?x!qco.qubit>
      %rotated = qtensor.join %b, %a : (tensor<?x!qco.qubit>, tensor<?x!qco.qubit>) -> tensor<3x!qco.qubit>
      %result, %all = func.call @read(%rotated, %c2) : (tensor<3x!qco.qubit>, index) -> (i1, tensor<3x!qco.qubit>)
      %tail, %last = qtensor.extract %all[%c2] : tensor<3x!qco.qubit>
      %after, %again = qco.measure %last : !qco.qubit
      %done = qtensor.insert %after into %tail[%c2] : tensor<3x!qco.qubit>
      qtensor.dealloc %done : tensor<3x!qco.qubit>
      %reg2 = qtensor.alloc(%n) : tensor<3x!qco.qubit>
      %rest2, %q2 = qtensor.extract %reg2[%c1] : tensor<3x!qco.qubit>
      %x2 = qco.x %q2 : !qco.qubit
      %marked2 = qtensor.insert %x2 into %rest2[%c1] : tensor<3x!qco.qubit>
      %a2, %b2 = qtensor.split %marked2[%c2] : tensor<3x!qco.qubit> -> tensor<?x!qco.qubit>, tensor<1x!qco.qubit>
      %rot2 = qtensor.join %b2, %a2 : (tensor<1x!qco.qubit>, tensor<?x!qco.qubit>) -> tensor<3x!qco.qubit>
      %bit2, %all2 = func.call @read(%rot2, %c2) : (tensor<3x!qco.qubit>, index) -> (i1, tensor<3x!qco.qubit>)
      qtensor.dealloc %all2 : tensor<3x!qco.qubit>
      %both = arith.andi %result, %again : i1
      return %both, %bit2 : i1, i1
    }
  })mlir"));
  expectRegisterReadout(std::move(qco));
}

TEST(QIRExecution, SelectsBetweenIndependentAllocations) {
  auto qco = value(mlir::QCOProgram::fromMLIRString(R"mlir(module {
  func.func @main() -> (i1,i1) attributes {mqt.entry_point} {
    %c1 = arith.constant 1 : index
    %c0 = arith.constant 0 : index
    %a = qtensor.alloc(%c1) : tensor<1x!qco.qubit>
    %b = qtensor.alloc(%c1) : tensor<1x!qco.qubit>
    %t, %q = qtensor.extract %b[%c0] : tensor<1x!qco.qubit>
    %x = qco.x %q : !qco.qubit
    %w, %bit = qco.measure %x : !qco.qubit
    %ta, %qa = qtensor.extract %a[%c0] : tensor<1x!qco.qubit>
    %wa, %second = qco.measure %qa : !qco.qubit
    %ra = qtensor.insert %wa into %ta[%c0] : tensor<1x!qco.qubit>
    %select = arith.xori %bit, %second : i1
    %i = arith.index_castui %select : i1 to index
    %r = qtensor.insert %w into %t[%c0] : tensor<1x!qco.qubit>
    %j = qtensor.join %ra, %r : (tensor<1x!qco.qubit>, tensor<1x!qco.qubit>) -> tensor<2x!qco.qubit>
    %v, %e = qtensor.extract %j[%i] : tensor<2x!qco.qubit>
    %other = arith.subi %c1, %i : index
    %u, %p = qtensor.extract %v[%other] : tensor<2x!qco.qubit>
    %s, %d = qco.swap %e, %p : !qco.qubit, !qco.qubit
    %f, %out = qco.measure %d : !qco.qubit
    %rest = qtensor.insert %f into %u[%other] : tensor<2x!qco.qubit>
    %all = qtensor.insert %s into %rest[%i] : tensor<2x!qco.qubit>
    %l, %h = qtensor.split %all[%i] : tensor<2x!qco.qubit> -> tensor<?x!qco.qubit>, tensor<?x!qco.qubit>
    qtensor.dealloc %l : tensor<?x!qco.qubit>
    qtensor.dealloc %h : tensor<?x!qco.qubit>
    return %bit, %out : i1, i1
  }
})mlir"));
  expectRegisterReadout(std::move(qco));
}

TEST(OpenQASMExecutionTest, ExecutesAffineQuantumSlices) {
  expectOpenQASMSampling(R"qasm(OPENQASM 3.1;
qubit[4] q;
qubit[4] r;
reset q;
reset r;
x q[0:2:2];
for int i in [0:1] { cx q[2*i:2*i+1], r[2*i:2*i+1]; }
output bit[4] result;
result = measure r;
)qasm",
                         "0101");
}

TEST(OpenQASMExecutionTest, CopiesStridedClassicalSlices) {
  expectOpenQASMSampling(R"qasm(OPENQASM 3.1;
qubit q;
array[int, 6] a = {1, 2, 3, 4, 5, 6};
a[0:2:4] = a[4:-2:0];
if (a[0] == 5 && a[2] == 3 && a[4] == 1) { x q; }
output bit result;
result = measure q;
)qasm",
                         "1");
}

TEST(OpenQASMExecutionTest, ComparesScalarBitsWithBooleans) {
  expectOpenQASMSampling(R"qasm(OPENQASM 3.1;
qubit source;
qubit[4] q;
x source;
bit b = measure source;
const bool set = true;
if (b == true) { x q[0]; }
if (false != b) { x q[1]; }
if (b == set) { x q[2]; }
if (b != true) { x q[3]; }
output bit[4] out;
out = measure q;
)qasm",
                         "0111");
}

TEST(OpenQASMExecutionTest, ExecutesAliasedQuantumSlices) {
  expectOpenQASMSampling(R"qasm(OPENQASM 3.1;
qubit[4] q;
qubit[2] b;
let chunks = q[1:2] ++ b ++ q[0];
let flipped = chunks[4:-2:0];
x flipped;
cx chunks[0], q[2];
output bit[5] out;
out = measure chunks;
)qasm",
                         "10111");
  expectOpenQASMSampling(R"qasm(OPENQASM 3.1;
qubit first;
qubit[2] rest;
qubit[3] targets;
let mixed = first ++ rest;
x mixed;
cx mixed, targets;
output bit[3] out;
out = measure targets;
)qasm",
                         "111");
}

TEST(OpenQASMExecutionTest, ExecutesMeasurementDependentArithmetic) {
  auto qc = mlir::QCProgram::fromOpenQASMString(R"qasm(OPENQASM 3.1;
qubit q;
h q;
bit feedback = measure q;
int[64] limit = 10000;
if (feedback) { limit = 20000; }
int[64] sum = 0;
for int i in [0:limit-1] { sum += i; }
if (sum == 199990000) { x q; }
output bit result;
result = measure q;
)qasm");
  MQT_ASSERT_SUCCESS(qc);
  auto qir = std::move(*qc).intoQIR(mlir::QIRProfile::Adaptive);
  MQT_ASSERT_SUCCESS(qir);
  const auto ir = std::move(*qir).intoLLVMIR();
  MQT_ASSERT_SUCCESS(ir);
  auto sessionOwner = value(qir::JitSession::create(
      *ir, "feedback-arithmetic", qir::Execution::Sampling, 42));
  auto& session = *sessionOwner;
  session.runtime().disableOutput();
  EXPECT_FALSE(session.canSampleTerminal());
  ASSERT_TRUE(session.canSampleBranches());
  std::map<std::string, size_t> counts;
  ASSERT_EQ(value(session.sampleCounts(100000, counts)), 0);
  EXPECT_EQ(counts, (std::map<std::string, size_t>{{"0", 100000}}));
}

TEST(OpenQASMExecutionTest, PreservesBitstringAndSliceOrder) {
  expectOpenQASMSampling(R"qasm(OPENQASM 3.1;
output bit[6] literal;
output bit[3] selected;
output bit[6] copied;
literal = "00_1101";
selected = literal[3:-1:1];
copied = literal;
for int i in [0:1] {
  int next = uint[64](i) + uint[64](1);
  copied[next:next+1] = copied[i:i+1];
}
)qasm",
                         "000111011001101");
}

TEST(OpenQASMExecutionTest, ExecutesClassicalSliceExpressions) {
  expectOpenQASMSampling(R"qasm(OPENQASM 3.1;
int n = 2;
bit[6] b = "110101";
bit[3] a = b[0:n];
bit[4] partial;
partial[0:1] = "10";
output bit[3] result;
result[0] = (a == "101") && (~b[0:n] == "010") &&
    ((b[0:n] << uint(1)) == "010") &&
    (rotl(b[0:n], int[8](-1)) == "110") &&
    (rotr(b[0:n], -1) == "011") &&
    (popcount(b[0:n]) == 2) && (uint[3](b[0:n]) == 5) && bool(b[0:n]);
result[1] = (partial[0:1] == "10") && ((~0 ^ b[0:n]) == "010") &&
    ((b[0:n] & ~0) == "101");
b[n:-1:0] = "011";
result[2] = b[0:2] == "110";
b[0:n] = (~0 >> uint(n)) | rotl(1, n);
result[2] = result[2] && (b[0:2] == "101");
)qasm",
                         "111");
}

TEST(OpenQASMExecutionTest, RotatesWideRegistersByMeasuredDistances) {
  expectOpenQASMSampling(R"qasm(OPENQASM 3.1;
include "stdgates.inc";
qubit q;
x q;
bit[129] word;
word[0] = measure q;
int distance = int(word[0]) + 1;
output bit[3] result;
word = rotr(word, distance);
result[0] = word[127] && !word[0];
word = rotl(word, distance - 129);
result[1] = word[0] && !word[127];
word = rotr(word, distance - 2);
result[2] = word[0];
)qasm",
                         "111");
}

TEST(OpenQASMExecutionTest, ExecutesInclusiveRangeBoundaries) {
  const auto cases =
      std::to_array<std::tuple<std::string_view, std::string_view, int>>({
          {"[hi-1:hi]", "", 2},
          {"[lo:hi:hi]", "", 3},
          {"[hi-1+delta:hi]", "continue;", 2},
          {"[1:hi:1]", "continue;", 1},
          {"[lo+1+delta:-1:lo]", "", 2},
          {"[uint(-2)+uint(delta):uint(-1)]", "", 2},
          {"[int(-1)+delta:-1:uint(-3)]", "if (count == 2) { break; }", 2},
          {"[2+delta:1]", "", 0},
      });
  for (const auto& [range, tail, count] : cases) {
    SCOPED_TRACE(range);
    const auto source =
        "OPENQASM 3.1; qubit q; reset q; bit zero = measure q; "
        "int delta = int(zero); const int hi = 9223372036854775807; "
        "const int lo = -9223372036854775807 - 1; int count = 0; "
        "for int i in " +
        std::string(range) + " { count += 1; " + std::string(tail) +
        " } "
        "output bit ok; ok = count == " +
        std::to_string(count) + ";";
    expectOpenQASMSampling(source, "1");
  }
}

TEST(QIRExecution, KeepsSparseRegistersCompactAlongsideRuntimeIndices) {
  auto qc = value(mlir::QCProgram::fromMLIRString(R"mlir(module {
    func.func @main() -> (i1, i1) attributes {mqt.entry_point} {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %cond = qc.alloc : !qc.qubit
      %sparse = memref.alloc() : memref<2x!qc.qubit>
      %indexed = memref.alloc() : memref<2x!qc.qubit>
      %bit = qc.measure %cond : !qc.qubit -> i1
      %i = arith.select %bit, %c0, %c1 : index
      %a = memref.load %sparse[%c1] : memref<2x!qc.qubit>
      %b = memref.load %indexed[%i] : memref<2x!qc.qubit>
      qc.x %a : !qc.qubit
      %r = qc.measure %a : !qc.qubit -> i1
      %s = qc.measure %b : !qc.qubit -> i1
      return %r, %s : i1, i1
    }
  })mlir"));
  auto program = value(std::move(qc).intoQIR(mlir::QIRProfile::Adaptive));
  auto session = value(qir::JitSession::create(
      value(std::move(program).intoLLVMIR()), "sparse",
      qir::Execution::Sampling, 42, nullptr, /*maxQubits=*/4));
  std::vector<std::string> shots;
  ASSERT_EQ(value(session->sample(1, shots)), 0);
  EXPECT_EQ(shots, std::vector<std::string>{"10"});
}

TEST(QIRExecution, RecyclesOnlyDuringSampling) {
  auto qc = value(mlir::QCProgram::fromMLIRString(R"mlir(module {
    func.func @main() -> (i1, i1) attributes {mqt.entry_point} {
      %a = qc.alloc : !qc.qubit
      qc.x %a : !qc.qubit
      %r = qc.measure %a : !qc.qubit -> i1
      qc.dealloc %a : !qc.qubit
      %b = qc.alloc : !qc.qubit
      %s = qc.measure %b : !qc.qubit -> i1
      qc.dealloc %b : !qc.qubit
      return %r, %s : i1, i1
    }
  })mlir"));
  auto program = value(std::move(qc).intoQIR(mlir::QIRProfile::Adaptive));
  const auto ir = value(std::move(program).intoLLVMIR());
  auto sampling = value(qir::JitSession::create(
      ir, "reuse", qir::Execution::Sampling, 42, nullptr, /*maxQubits=*/1));
  std::vector<std::string> shots;
  ASSERT_EQ(value(sampling->sample(1, shots)), 0);
  EXPECT_EQ(shots, std::vector<std::string>{"10"});

  // Extraction retains the released wire and adds a fresh zero wire.
  auto extraction = value(qir::JitSession::create(
      ir, "reuse", qir::Execution::StateExtraction, 42));
  ASSERT_EQ(value(extraction->run()), 0);
  auto state = value(extraction->runtime().takeState());
  EXPECT_EQ(state.numQubits, 2U);
  EXPECT_EQ(value(dd::getValueByIndex(state.edge, 1)), 1.);
  state.dd->decRef(state.edge);
}

TEST(QIRBatchSampling, TerminalArraysPreserveProjectionAndState) {
  auto qc = mlir::QCProgram::fromOpenQASMString(R"qasm(
OPENQASM 3.0; include "stdgates.inc";
qubit[2] q; bit[3] c;
x q[1]; h q[0]; rz(0.6) q[0];
c[0] = measure q[1];
c[1] = measure q[0];
c[2] = measure q[0];
)qasm");
  MQT_ASSERT_SUCCESS(qc);
  auto qir = std::move(*qc).intoQIR(mlir::QIRProfile::Adaptive);
  MQT_ASSERT_SUCCESS(qir);
  auto ir = std::move(*qir).intoLLVMIR();
  MQT_ASSERT_SUCCESS(ir);
  auto sessionOwner = value(qir::JitSession::create(
      *ir, "terminal-arrays", qir::Execution::Sampling, 17, nullptr));
  auto& session = *sessionOwner;
  std::map<std::string, size_t> counts;
  bool retained = false;
  ASSERT_EQ(value(session.sampleCounts(32768, counts, &retained)), 0);
  ASSERT_TRUE(retained);
  ASSERT_EQ(counts.size(), 2);
  EXPECT_EQ(counts.at("100") + counts.at("111"), 32768);
  EXPECT_NEAR(static_cast<double>(counts.at("100")), 16384., 550.);
  auto state = value(session.runtime().takeState());
  const auto vector = value(dd::getVector(state.edge));
  ASSERT_EQ(vector.size(), 4);
  EXPECT_NEAR(std::abs(vector[2] - std::polar(std::sqrt(0.5), -0.3)), 0.,
              1e-12);
  EXPECT_NEAR(std::abs(vector[3] - std::polar(std::sqrt(0.5), 0.3)), 0., 1e-12);
  EXPECT_NEAR(std::abs(vector[0]) + std::abs(vector[1]), 0., 1e-12);
  state.dd->decRef(state.edge);
}
