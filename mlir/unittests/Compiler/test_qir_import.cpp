/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "mqt/Compiler/ProgramFormat.h"
#include "mqt/Compiler/Programs.h"
#include "mqt/Compiler/Target.h"
#include "mqt/Compiler/TargetEnvironment.h"
#include "mqt/Dialect/QIR/Execution/JIT/Session.h"
#include "mqt/Dialect/QIR/Utils/QIRProfile.h"

#include "support/TestSupport.hpp"

#include "gtest/gtest.h"

#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/LogicalResult.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/SMLoc.h"
#include "llvm/Support/SourceMgr.h"
#include "llvm/Support/raw_ostream.h"

#include <cstddef>
#include <initializer_list>
#include <optional>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <variant>
#include <vector>

namespace mqt::test::compiler {

/// Execute deterministic QIR and return the output row of every shot.
static std::vector<std::string>
sampleQIR(const std::string& llvmIR, llvm::StringRef expectedInteger = {}) {
  std::string records;
  llvm::raw_string_ostream output(records);
  auto session = value(::qir::JitSession::create(
      llvmIR, "qir", ::qir::Execution::Sampling, 42, &output));
  std::vector<std::string> rows;
  EXPECT_EQ(value(session->sample(4, rows)), 0);
  size_t integers = 0;
  for (auto line : llvm::split(records, '\n')) {
    if (line.consume_front("OUTPUT\tINT\t")) {
      EXPECT_EQ(line.split('\t').first, expectedInteger);
      ++integers;
    }
  }
  EXPECT_EQ(integers, expectedInteger.empty() ? 0U : rows.size());
  return rows;
}

/// Import QIR and export it again as LLVM assembly or bitcode.
static std::string
roundTrip(std::string_view source,
          mlir::PayloadEncoding encoding = mlir::PayloadEncoding::Text,
          mlir::QIRProfile profile = mlir::QIRProfile::Base) {
  auto qc = value(mlir::QCProgram::fromQIRString(source));
  auto qir = value(std::move(qc).intoQIR(profile));
  return value(std::move(qir).intoLLVMIR(encoding));
}

/// Replace every occurrence of @p from in @p text.
static std::string replaceAll(std::string text, std::string_view from,
                              std::string_view to) {
  for (auto at = text.find(from); at != std::string::npos;
       at = text.find(from, at + to.size())) {
    text.replace(at, from.size(), to);
  }
  return text;
}

static void expectImportError(std::string_view source,
                              std::string_view message) {
  auto program = mlir::QCProgram::fromQIRString(source);
  ASSERT_FALSE(static_cast<bool>(program));
  EXPECT_NE(llvm::toString(program.takeError()).find(message),
            std::string::npos);
}

TEST(QIRImport, RoundTripsGeneratedAssemblyAndBitcode) {
  auto qc = mlir::QCProgram::fromOpenQASMString(R"qasm(OPENQASM 3.0;
include "stdgates.inc";
qubit[4] q;
bit[3] a;
bit[1] b;
x q[0];
cx q[0], q[2];
ccx q[0], q[2], q[3];
cx q[3], q[2];
rx(pi) q[1];
sdg q[1];
a[0] = measure q[3];
a[1] = measure q[2];
a[2] = measure q[1];
b[0] = measure q[0];
)qasm");
  MQT_ASSERT_SUCCESS(qc);
  auto qir = std::move(*qc).intoQIR(mlir::QIRProfile::Base);
  ASSERT_TRUE(mlir::succeeded(qir));
  auto bitcode = qir->copy().intoLLVMIR(mlir::PayloadEncoding::Binary);
  ASSERT_TRUE(mlir::succeeded(bitcode));
  auto assembly = std::move(*qir).intoLLVMIR();
  ASSERT_TRUE(mlir::succeeded(assembly));

  const auto expected = sampleQIR(*assembly);
  EXPECT_EQ(expected, std::vector<std::string>(4, "1011"));
  EXPECT_EQ(sampleQIR(roundTrip(*assembly)), expected);
  EXPECT_EQ(sampleQIR(roundTrip(*bitcode)), expected);
  // The second export reads the labels that the first one wrote.
  EXPECT_EQ(roundTrip(roundTrip(*assembly)), roundTrip(*assembly));
}

TEST(QIRImport, RoundTripsTargetGateNames) {
  using Target = mlir::CompilerTarget;
  using Capability = Target::OperationCapability;
  const auto format = mlir::ProgramFormat::QIRBase;
  const auto payload =
      value(mlir::PayloadSpecification::forProgramFormat(format));
  auto input = value(mlir::QCProgram::fromOpenQASMString(
      "OPENQASM 3; include \"stdgates.inc\"; "
      "qubit q; x q; bit c = measure q;"));
  for (const auto& [name, expected] : {
           std::pair{"measure", "call void @__quantum__qis__mz__body"},
           std::pair{"m", "call void @__quantum__qis__m__body"},
       }) {
    SCOPED_TRACE(name);
    const auto target =
        value(Target::forGateSet(Target::NativeOperations::fromOperations({
            value(Capability::create("r", 1, 2)),
            value(Capability::create(name, 1, 0, {}, std::nullopt, std::nullopt,
                                     {}, "measure")),
        })));
    auto output = value(
        mlir::runDefaultPipeline(input.copy(), format, {target, payload}));
    const auto ir =
        value(std::move(std::get<mlir::QIRProgram>(output)).intoLLVMIR());
    EXPECT_NE(ir.find("call void @__quantum__qis__r__body(double "),
              std::string::npos);
    EXPECT_NE(ir.find(expected), std::string::npos);
    EXPECT_EQ(sampleQIR(roundTrip(ir)), std::vector<std::string>(4, "1"));
  }
}

TEST(QIRImport, ImportsPhasedRotationAdjoint) {
  // The phase selects Y. Its inverse quarter turn maps |+> to |0>.
  constexpr auto source = R"llvm(
define void @main() #0 {
  call void @__quantum__qis__h__body(ptr null)
  call void @__quantum__qis__r__adj(double 0x3FF921FB54442D18, double 0x3FF921FB54442D18, ptr null)
  call void @__quantum__qis__mz__body(ptr null, ptr null)
  call void @__quantum__rt__result_record_output(ptr null, ptr null)
  ret void
}
declare void @__quantum__qis__h__body(ptr)
declare void @__quantum__qis__r__adj(double, double, ptr)
declare void @__quantum__qis__mz__body(ptr, ptr)
declare void @__quantum__rt__result_record_output(ptr, ptr)
attributes #0 = { "entry_point" }
)llvm";
  EXPECT_EQ(sampleQIR(roundTrip(source)), std::vector<std::string>(4, "0"));
}

TEST(QIRImport, ImportsPauliRotations) {
  // Quarter turns about X, Z and Y take the Bloch vector from +Z to -Y,
  // then to +X and finally to -Z. The identity leaves it unchanged.
  constexpr auto source = R"llvm(
define void @main() #0 {
  call void @__quantum__qis__r__body(i2 1, double 0x3FF921FB54442D18, ptr null)
  call void @__quantum__qis__r__body(i2 0, double 0x400921FB54442D18, ptr null)
  call void @__quantum__qis__r__adj(i2 2, double 0xBFF921FB54442D18, ptr null)
  call void @__quantum__qis__r__body(i2 3, double 0x3FF921FB54442D18, ptr null)
  call void @__quantum__qis__mz__body(ptr null, ptr null)
  call void @__quantum__rt__result_record_output(ptr null, ptr null)
  ret void
}
declare void @__quantum__qis__r__body(i2, double, ptr)
declare void @__quantum__qis__r__adj(i2, double, ptr)
declare void @__quantum__qis__mz__body(ptr, ptr)
declare void @__quantum__rt__result_record_output(ptr, ptr)
attributes #0 = { "entry_point" }
)llvm";
  const auto ir = roundTrip(source);
  ASSERT_FALSE(ir.empty());
  EXPECT_EQ(sampleQIR(ir), std::vector<std::string>(4, "1"));
  expectImportError(replaceAll(source, "i2", "i8"), "__quantum__qis__r__body");
  expectImportError(replaceAll(source, "__r__", "__prx__"),
                    "requires double parameters");
}

TEST(QIRImport, InfersAdaptiveProfileForMeasurementDependentRotations) {
  const auto check = [](const char* rotation) {
    SCOPED_TRACE(rotation);
    const auto source = std::string{R"llvm(
define void @main() #0 {
  call void @__quantum__qis__h__body(ptr null)
  call void @__quantum__qis__mz__body(ptr null, ptr null)
  %bit = call i1 @__quantum__qis__read_result__body(ptr null)
)llvm"} + rotation + R"llvm(
  call void @__quantum__qis__mz__body(ptr null, ptr null)
  call void @__quantum__rt__result_record_output(ptr null, ptr null)
  ret void
}
declare void @__quantum__qis__h__body(ptr)
declare void @__quantum__qis__r__body(i2, double, ptr)
declare void @__quantum__qis__mz__body(ptr, ptr)
declare i1 @__quantum__qis__read_result__body(ptr)
declare void @__quantum__rt__result_record_output(ptr, ptr)
attributes #0 = { "entry_point" }
)llvm";
    llvm::SourceMgr buffer;
    buffer.AddNewSourceBuffer(llvm::MemoryBuffer::getMemBuffer(source),
                              llvm::SMLoc());
    auto profile = mlir::QIRProfile::Base;
    auto program =
        mlir::parseCompilerInput(buffer, mlir::createCompilerContext(),
                                 mlir::InputFormat::QIR, &profile);
    ASSERT_TRUE(mlir::succeeded(program));
    ASSERT_EQ(profile, mlir::QIRProfile::Adaptive);
    auto qir = std::move(std::get<mlir::QCProgram>(*program)).intoQIR(profile);
    ASSERT_TRUE(mlir::succeeded(qir));
    auto ir = std::move(*qir).intoLLVMIR();
    ASSERT_TRUE(mlir::succeeded(ir));
    EXPECT_EQ(sampleQIR(*ir), std::vector<std::string>(4, "1"));
  };
  // Y flips a measured zero, Z preserves a measured one.
  check(R"llvm(
  %axis = select i1 %bit, i2 2, i2 3
  call void @__quantum__qis__r__body(i2 %axis, double 0x400921FB54442D18, ptr null)
)llvm");
  // A computed axis selects X for a measured zero and I for a one.
  check(R"llvm(
  %low = zext i1 %bit to i2
  %axis = xor i2 %low, 1
  call void @__quantum__qis__r__body(i2 %axis, double 0x400921FB54442D18, ptr null)
)llvm");
  // Rotate by pi around X only for a measured zero.
  check(R"llvm(
  %angle = select i1 %bit, double 0.0, double 0x400921FB54442D18
  call void @__quantum__qis__r__body(i2 1, double %angle, ptr null)
)llvm");
}

TEST(QIRImport, ImportsTargetGateNamesAndControlledPulsePhases) {
  // GPI(0) is exactly X. Its controlled adjoint leaves |++> unchanged.
  // After the Hadamards, GPI2(0) and SXdg cancel up to a global phase.
  // Two square roots of iSWAP move the final excitation to the second qubit.
  constexpr std::string_view program = R"llvm(
define void @main() #0 {
  call void @__quantum__qis__h__body(ptr null)
  call void @__quantum__qis__h__body(ptr inttoptr (i64 1 to ptr))
  %controls = call ptr @__quantum__rt__array_create_1d(i32 8, i64 1)
  %control = call ptr @__quantum__rt__array_get_element_ptr_1d(ptr %controls, i64 0)
  store ptr null, ptr %control
  %payload = call ptr @__quantum__rt__tuple_create(i64 16)
  store double 0.0, ptr %payload
  %target = getelementptr { double, ptr }, ptr %payload, i32 0, i32 1
  store ptr inttoptr (i64 1 to ptr), ptr %target
  call void @__quantum__qis__gpi__ctladj(ptr %controls, ptr %payload)
  call void @__quantum__qis__h__body(ptr null)
  call void @__quantum__qis__h__body(ptr inttoptr (i64 1 to ptr))
  call void @__quantum__qis__gpi2__body(double 0.0, ptr null)
  call void @__quantum__qis__sxdg__body(ptr null)
  call void @__quantum__qis__gpi__body(double 0.0, ptr null)
  call void @__quantum__qis__zz__body(double 0.5, ptr null, ptr inttoptr (i64 1 to ptr))
  call void @__quantum__qis__sqrt_iswap__body(ptr null, ptr inttoptr (i64 1 to ptr))
  call void @__quantum__qis__sqrt_iswap__body(ptr null, ptr inttoptr (i64 1 to ptr))
  call void @__quantum__qis__mz__body(ptr null, ptr null)
  call void @__quantum__qis__mz__body(ptr inttoptr (i64 1 to ptr), ptr inttoptr (i64 1 to ptr))
  call void @__quantum__rt__result_record_output(ptr null, ptr null)
  call void @__quantum__rt__result_record_output(ptr inttoptr (i64 1 to ptr), ptr null)
  ret void
}
declare void @__quantum__qis__h__body(ptr)
declare ptr @__quantum__rt__array_create_1d(i32, i64)
declare ptr @__quantum__rt__array_get_element_ptr_1d(ptr, i64)
declare ptr @__quantum__rt__tuple_create(i64)
declare void @__quantum__qis__gpi__ctladj(ptr, ptr)
declare void @__quantum__qis__gpi2__body(double, ptr)
declare void @__quantum__qis__sxdg__body(ptr)
declare void @__quantum__qis__gpi__body(double, ptr)
declare void @__quantum__qis__zz__body(double, ptr, ptr)
declare void @__quantum__qis__sqrt_iswap__body(ptr, ptr)
declare void @__quantum__qis__mz__body(ptr, ptr)
declare void @__quantum__rt__result_record_output(ptr, ptr)
attributes #0 = { "entry_point" "required_num_qubits"="2" "required_num_results"="2" }
)llvm";
  const auto output = roundTrip(program, mlir::PayloadEncoding::Text,
                                mlir::QIRProfile::Adaptive);
  // The QIR records report the first qubit before the second.
  EXPECT_EQ(sampleQIR(output), std::vector<std::string>(4, "01"));
}

TEST(QIRImport, PreservesDirectControlsOnTargetGateNames) {
  // CV and the adjoint of CSXdg flip the second qubit. It then controls
  // a phase of pi between Hadamards, which clears the first qubit.
  constexpr std::string_view program = R"llvm(
define void @main() #0 {
  call void @__quantum__qis__x__body(ptr null)
  call void @__quantum__qis__cv__body(ptr null, ptr inttoptr (i64 1 to ptr))
  call void @__quantum__qis__csxdg__adj(ptr null, ptr inttoptr (i64 1 to ptr))
  call void @__quantum__qis__h__body(ptr null)
  call void @__quantum__qis__cphase__body(double 0x400921FB54442D18, ptr inttoptr (i64 1 to ptr), ptr null)
  call void @__quantum__qis__h__body(ptr null)
  call void @__quantum__qis__mz__body(ptr null, ptr null)
  call void @__quantum__qis__mz__body(ptr inttoptr (i64 1 to ptr), ptr inttoptr (i64 1 to ptr))
  call void @__quantum__rt__result_record_output(ptr null, ptr null)
  call void @__quantum__rt__result_record_output(ptr inttoptr (i64 1 to ptr), ptr null)
  ret void
}
declare void @__quantum__qis__x__body(ptr)
declare void @__quantum__qis__cv__body(ptr, ptr)
declare void @__quantum__qis__csxdg__adj(ptr, ptr)
declare void @__quantum__qis__h__body(ptr)
declare void @__quantum__qis__cphase__body(double, ptr, ptr)
declare void @__quantum__qis__mz__body(ptr, ptr)
declare void @__quantum__rt__result_record_output(ptr, ptr)
attributes #0 = { "entry_point" "required_num_qubits"="2" "required_num_results"="2" }
)llvm";
  EXPECT_EQ(sampleQIR(roundTrip(program)), std::vector<std::string>(4, "01"));
}

TEST(QIRImport, RoundTripsControlArraysAndPayloadTuples) {
  auto qc = mlir::QCProgram::fromOpenQASMString(R"qasm(OPENQASM 3.0;
include "stdgates.inc";
qubit[6] q;
bit[6] c;
x q[0];
x q[1];
x q[2];
ctrl(3) @ x q[0], q[1], q[2], q[3];
ctrl(3) @ swap q[0], q[1], q[2], q[3], q[4];
ctrl(3) @ rx(pi) q[0], q[1], q[2], q[5];
c = measure q;
)qasm");
  MQT_ASSERT_SUCCESS(qc);
  auto qir = std::move(*qc).intoQIR(mlir::QIRProfile::Adaptive);
  ASSERT_TRUE(mlir::succeeded(qir));
  auto assembly = std::move(*qir).intoLLVMIR();
  ASSERT_TRUE(mlir::succeeded(assembly));
  ASSERT_NE(assembly->find("__quantum__qis__rx__ctl"), std::string::npos);

  const auto expected = sampleQIR(*assembly);
  EXPECT_EQ(expected, std::vector<std::string>(4, "111011"));
  EXPECT_EQ(sampleQIR(roundTrip(*assembly, mlir::PayloadEncoding::Text,
                                mlir::QIRProfile::Adaptive)),
            expected);
}

TEST(QIRImport, RoundTripsFeedbackLoopsAndClassicalValues) {
  // The loop flips qubit 0 three times and counts two ones; the rotations
  // by pi / 4 times the running count add up to pi.
  for (const auto& [source, row, expectedInteger] : {
           std::tuple<std::string_view, std::string, llvm::StringRef>{
               R"qasm(OPENQASM 3.0;
include "stdgates.inc";
qubit[2] q;
bit[2] c;
int[32] n = 0;
for int i in [0:2] {
  x q[0];
  c[0] = measure q[0];
  if (c[0]) {
    n += 1;
  }
  rx(pi / 4 * n) q[1];
}
c[1] = measure q[1];
)qasm",
               "11",
               "2",
           },
           {
               R"qasm(OPENQASM 3.0;
include "stdgates.inc";
qubit q;
bit[3] out;
x q;
out[0] = measure q;
)qasm",
               "100",
               "",
           },
           {
               R"qasm(OPENQASM 3.0;
include "stdgates.inc";
qubit q;
x q;
bit result = measure q;
while (result) {
  x q;
  result = measure q;
}
)qasm",
               "0",
               "",
           },
       }) {
    auto qc = mlir::QCProgram::fromOpenQASMString(source);
    MQT_ASSERT_SUCCESS(qc);
    auto qir = std::move(*qc).intoQIR(mlir::QIRProfile::Adaptive);
    ASSERT_TRUE(mlir::succeeded(qir));
    auto assembly = std::move(*qir).intoLLVMIR();
    ASSERT_TRUE(mlir::succeeded(assembly));
    const auto exported = roundTrip(*assembly, mlir::PayloadEncoding::Text,
                                    mlir::QIRProfile::Adaptive);
    const std::vector<std::string> expected(4, row);
    EXPECT_EQ(sampleQIR(*assembly, expectedInteger), expected);
    EXPECT_EQ(sampleQIR(exported, expectedInteger), expected);
  }
}

// Measurement feedback in the style of other toolchains: the QIR 1.0 name for
// reading a Result that is never recorded, a switch, a phi, and scalar outputs.
static constexpr std::string_view QIR_FEEDBACK = R"llvm(
define i64 @main() #0 {
entry:
  call void @__quantum__qis__x__body(ptr null)
  call void @__quantum__qis__mz__body(ptr null, ptr null)
  %bit = call i1 @__quantum__qis__read_result__body(ptr null)
  %wide = zext i1 %bit to i64
  %twice = shl i64 %wide, 1
  switch i64 %twice, label %other [ i64 0, label %zero
                                    i64 2, label %two ]
zero:
  br label %continue
two:
  call void @__quantum__qis__x__body(ptr inttoptr (i64 1 to ptr))
  br label %continue
other:
  call void @__quantum__qis__h__body(ptr inttoptr (i64 1 to ptr))
  br label %continue
continue:
  %angle = phi double [ 0.0, %zero ], [ 0x400921FB54442D18, %two ], [ 1.0, %other ]
  %large = fcmp ogt double %angle, 3.0
  %count = select i1 %large, i64 7, i64 -1
  call void @__quantum__qis__rx__body(double %angle, ptr inttoptr (i64 2 to ptr))
  call void @__quantum__qis__mz__body(ptr inttoptr (i64 1 to ptr), ptr inttoptr (i64 1 to ptr))
  call void @__quantum__qis__mz__body(ptr inttoptr (i64 2 to ptr), ptr inttoptr (i64 2 to ptr))
  br label %output
output:
  %forwarded = phi i1 [ %large, %continue ]
  call void @__quantum__rt__result_record_output(ptr inttoptr (i64 1 to ptr), ptr null)
  call void @__quantum__rt__result_record_output(ptr inttoptr (i64 2 to ptr), ptr null)
  call void @__quantum__rt__int_record_output(i64 %count, ptr null)
  call void @__quantum__rt__bool_record_output(i1 %forwarded, ptr null)
  ret i64 0
}

declare void @__quantum__qis__x__body(ptr)
declare void @__quantum__qis__h__body(ptr)
declare void @__quantum__qis__rx__body(double, ptr)
declare void @__quantum__qis__mz__body(ptr, ptr)
declare i1 @__quantum__qis__read_result__body(ptr)
declare void @__quantum__rt__result_record_output(ptr, ptr)
declare void @__quantum__rt__int_record_output(i64, ptr)
declare void @__quantum__rt__bool_record_output(i1, ptr)

attributes #0 = { "entry_point" "qir_profiles"="adaptive_profile" "required_num_qubits"="3" "required_num_results"="3" }

!llvm.module.flags = !{!0, !1, !2, !3}
!0 = !{i32 1, !"qir_major_version", i32 2}
!1 = !{i32 7, !"qir_minor_version", i32 0}
!2 = !{i32 1, !"dynamic_qubit_management", i1 false}
!3 = !{i32 1, !"dynamic_result_management", i1 false}
)llvm";

TEST(QIRImport, ImportsSwitchesPhisAndScalarOutputs) {
  // Qubit 0 reads one, so the switch takes the case that flips qubit 1 and
  // rotates qubit 2 by pi.
  const auto exported = roundTrip(QIR_FEEDBACK, mlir::PayloadEncoding::Text,
                                  mlir::QIRProfile::Adaptive);
  // The row holds both Results and the Boolean output.
  EXPECT_EQ(sampleQIR(exported, "7"), std::vector<std::string>(4, "111"));
}

TEST(QIRImport, PreservesOutputsWhenAResultIsReused) {
  constexpr auto source = R"llvm(
define i64 @main() #0 {
  call void @__quantum__qis__x__body(ptr null)
  call void @__quantum__qis__mz__body(ptr null, ptr null)
  call void @__quantum__rt__result_record_output(ptr null, ptr null)
  call void @__quantum__qis__mz__body(ptr inttoptr (i64 1 to ptr), ptr null)
  call void @__quantum__rt__result_record_output(ptr null, ptr null)
  call void @__quantum__qis__mz__body(ptr null, ptr null)
  ret i64 0
}
declare void @__quantum__qis__x__body(ptr)
declare void @__quantum__qis__mz__body(ptr, ptr)
declare void @__quantum__rt__result_record_output(ptr, ptr)
attributes #0 = { "entry_point" "qir_profiles"="adaptive_profile" "required_num_qubits"="2" "required_num_results"="1" }
)llvm";
  EXPECT_EQ(sampleQIR(roundTrip(source, mlir::PayloadEncoding::Text,
                                mlir::QIRProfile::Adaptive)),
            sampleQIR(source));
}

// A program in the style of other toolchains: no profile name, a `void` entry
// point, a barrier without arguments, and a tuple whose first field is
// addressed through the tuple itself.
static constexpr std::string_view QIR_EXTERNAL = R"llvm(
@q = internal constant [2 x i8] c"q\00"
@labels = internal constant [6 x i8] c"q_1\00q\00"

define void @main() #0 {
entry:
  call void @__quantum__qis__x__body(ptr null)
  %controls = call ptr @__quantum__rt__array_create_1d(i32 8, i64 1)
  %control = call ptr @__quantum__rt__array_get_element_ptr_1d(ptr %controls, i64 0)
  store ptr null, ptr %control
  %payload = call ptr @__quantum__rt__tuple_create(i64 16)
  store double 0x400921FB54442D18, ptr %payload
  %target = getelementptr { double, ptr }, ptr %payload, i32 0, i32 1
  store ptr inttoptr (i64 1 to ptr), ptr %target
  call void @__quantum__qis__rx__ctl(ptr %controls, ptr %payload)
  call void @__quantum__rt__tuple_update_reference_count(ptr %payload, i32 -1)
  call void @__quantum__rt__array_update_reference_count(ptr %controls, i32 -1)
  call void @__quantum__qis__barrier__body()
  call void @__quantum__qis__mresetz__body(ptr null, ptr null)
  call void @__quantum__qis__mz__body(ptr null, ptr inttoptr (i64 1 to ptr))
  call void @__quantum__qis__mz__body(ptr inttoptr (i64 1 to ptr), ptr inttoptr (i64 2 to ptr))
  call void @__quantum__rt__array_record_output(i64 2, ptr @q)
  call void @__quantum__rt__result_record_output(ptr null, ptr null)
  call void @__quantum__rt__result_record_output(ptr inttoptr (i64 1 to ptr), ptr null)
  call void @__quantum__rt__array_record_output(i64 1, ptr @labels)
  call void @__quantum__rt__result_record_output(ptr null, ptr null)
  call void @__quantum__rt__result_record_output(ptr inttoptr (i64 2 to ptr), ptr getelementptr ([6 x i8], ptr @labels, i64 0, i64 4))
  ret void
}

declare void @__quantum__qis__x__body(ptr)
declare ptr @__quantum__rt__array_create_1d(i32, i64)
declare ptr @__quantum__rt__array_get_element_ptr_1d(ptr, i64)
declare ptr @__quantum__rt__tuple_create(i64)
declare void @__quantum__qis__rx__ctl(ptr, ptr)
declare void @__quantum__rt__tuple_update_reference_count(ptr, i32)
declare void @__quantum__rt__array_update_reference_count(ptr, i32)
declare void @__quantum__qis__barrier__body()
declare void @__quantum__qis__mresetz__body(ptr, ptr)
declare void @__quantum__qis__mz__body(ptr, ptr)
declare void @__quantum__rt__array_record_output(i64, ptr)
declare void @__quantum__rt__result_record_output(ptr, ptr)

attributes #0 = { "entry_point" "qir_profiles"="custom" "required_num_qubits"="2" "required_num_results"="3" }
)llvm";

TEST(QIRImport, ImportsBarriersMeasureResetAndRepeatedRecords) {
  // Result 0 is one before the reset and appears in both arrays.
  const auto output = roundTrip(QIR_EXTERNAL, mlir::PayloadEncoding::Text,
                                mlir::QIRProfile::Adaptive);
  EXPECT_EQ(sampleQIR(output), std::vector<std::string>(4, "1011"));
  // The arrays claim q and q_1. The last label points at q in the table.
  EXPECT_NE(output.find(R"(c"q_2\00")"), std::string::npos);
  auto qc = mlir::QCProgram::fromQIRString(QIR_EXTERNAL);
  MQT_ASSERT_SUCCESS(qc);
  const auto operations = qc->operationCounts();
  EXPECT_EQ(operations.at("qc.barrier"), 1U);
  EXPECT_EQ(operations.at("qc.reset"), 1U);
  EXPECT_EQ(operations.at("qc.ctrl"), 1U);
}

// Names of other toolchains: no qubit count, gate aliases, an adjoint without
// a table entry, C library and intrinsic calls, and an array of computed
// Booleans.
static constexpr std::string_view QIR_ALIASES = R"llvm(
define void @main() #0 {
entry:
  call void @__quantum__qis__phased_rx__body(double 0x400921FB54442D18, double 0.0, ptr null)
  call void @__quantum__qis__u__body(double 0x400921FB54442D18, double 0.0, double 0x400921FB54442D18, ptr inttoptr (i64 1 to ptr))
  call void @__quantum__qis__ccnot__body(ptr null, ptr inttoptr (i64 1 to ptr), ptr inttoptr (i64 2 to ptr))
  call void @__quantum__qis__toffoli__body(ptr null, ptr inttoptr (i64 1 to ptr), ptr inttoptr (i64 3 to ptr))
  %pi = call double @llvm.fabs.f64(double 0xC00921FB54442D18)
  %one = call double @sin(double 0x3FF921FB54442D18)
  %scaled = fmul double %pi, %one
  %angle = frem double %scaled, 4.0
  call void @__quantum__qis__rx__adj(double %angle, ptr inttoptr (i64 3 to ptr))
  call void @__quantum__qis__h__body(ptr inttoptr (i64 2 to ptr))
  call void @__quantum__qis__r1__body(double %angle, ptr inttoptr (i64 2 to ptr))
  call void @__quantum__qis__h__body(ptr inttoptr (i64 2 to ptr))
  call void @__quantum__qis__h__body(ptr inttoptr (i64 1 to ptr))
  call void @__quantum__qis__tdg__body(ptr inttoptr (i64 1 to ptr))
  call void @__quantum__qis__tdg__body(ptr inttoptr (i64 1 to ptr))
  call void @__quantum__qis__sdg__body(ptr inttoptr (i64 1 to ptr))
  call void @__quantum__qis__h__body(ptr inttoptr (i64 1 to ptr))
  call void @__quantum__qis__id__body(ptr null)
  call void @__quantum__qis__m__body(ptr null, ptr null)
  call void @__quantum__qis__m__body(ptr inttoptr (i64 1 to ptr), ptr inttoptr (i64 1 to ptr))
  call void @__quantum__qis__m__body(ptr inttoptr (i64 2 to ptr), ptr inttoptr (i64 2 to ptr))
  call void @__quantum__qis__m__body(ptr inttoptr (i64 3 to ptr), ptr inttoptr (i64 3 to ptr))
  %bit = call i1 @__quantum__rt__read_result(ptr null)
  %flipped = xor i1 %bit, true
  %frozen = freeze i1 %flipped
  call void @__quantum__rt__array_record_output(i64 4, ptr null)
  call void @__quantum__rt__result_record_output(ptr null, ptr null)
  call void @__quantum__rt__result_record_output(ptr inttoptr (i64 1 to ptr), ptr null)
  call void @__quantum__rt__result_record_output(ptr inttoptr (i64 2 to ptr), ptr null)
  call void @__quantum__rt__result_record_output(ptr inttoptr (i64 3 to ptr), ptr null)
  call void @__quantum__rt__array_record_output(i64 2, ptr null)
  call void @__quantum__rt__bool_record_output(i1 %bit, ptr null)
  call void @__quantum__rt__bool_record_output(i1 %frozen, ptr null)
  ret void
}

declare void @__quantum__qis__phased_rx__body(double, double, ptr)
declare void @__quantum__qis__u__body(double, double, double, ptr)
declare void @__quantum__qis__ccnot__body(ptr, ptr, ptr)
declare void @__quantum__qis__toffoli__body(ptr, ptr, ptr)
declare double @llvm.fabs.f64(double)
declare double @sin(double)
declare void @__quantum__qis__rx__adj(double, ptr)
declare void @__quantum__qis__h__body(ptr)
declare void @__quantum__qis__r1__body(double, ptr)
declare void @__quantum__qis__tdg__body(ptr)
declare void @__quantum__qis__sdg__body(ptr)
declare void @__quantum__qis__id__body(ptr)
declare void @__quantum__qis__m__body(ptr, ptr)
declare i1 @__quantum__rt__read_result(ptr)
declare void @__quantum__rt__array_record_output(i64, ptr)
declare void @__quantum__rt__result_record_output(ptr, ptr)
declare void @__quantum__rt__bool_record_output(i1, ptr)

attributes #0 = { "entry_point" }
)llvm";

TEST(QIRImport, ImportsAliasesAdjointsMathCallsAndBooleanArrays) {
  // The rotations by pi flip qubits 0 and 1, and the Toffoli gates then flip
  // qubits 2 and 3. Three more flips clear qubits 3, 2, and 1: the adjoint
  // rotation by the computed angle pi, a phase of pi between Hadamard gates,
  // and the phases of tdg, tdg, and sdg, which add up to Z. The Booleans are
  // Result 0 and its negation.
  EXPECT_EQ(sampleQIR(roundTrip(QIR_ALIASES, mlir::PayloadEncoding::Text,
                                mlir::QIRProfile::Adaptive)),
            std::vector<std::string>(4, "100010"));
  auto qc = mlir::QCProgram::fromQIRString(QIR_ALIASES);
  MQT_ASSERT_SUCCESS(qc);
  EXPECT_EQ(qc->inspect().numQubits, 4U);
}

// A QIR 1.0 program with typed pointers, as older toolchains emit it.
static constexpr std::string_view QIR_V1 = R"llvm(
%Qubit = type opaque
%Result = type opaque

@0 = internal constant [3 x i8] c"r0\00"
@1 = internal constant [3 x i8] c"r1\00"

define void @main() #0 {
entry:
  call void @__quantum__rt__initialize(i8* null)
  br label %body
body:
  call void @__quantum__qis__ry__body(double 0x400921FB54442D18, %Qubit* inttoptr (i64 2 to %Qubit*))
  call void @__quantum__qis__cnot__body(%Qubit* inttoptr (i64 2 to %Qubit*), %Qubit* null)
  call void @__quantum__qis__t__adj(%Qubit* inttoptr (i64 1 to %Qubit*))
  br label %measurements
measurements:
  call void @__quantum__qis__mz__body(%Qubit* null, %Result* writeonly inttoptr (i64 1 to %Result*))
  call void @__quantum__qis__mz__body(%Qubit* inttoptr (i64 1 to %Qubit*), %Result* writeonly null)
  call void @__quantum__qis__mz__body(%Qubit* inttoptr (i64 2 to %Qubit*), %Result* writeonly inttoptr (i64 2 to %Result*))
  br label %output
output:
  call void @__quantum__rt__tuple_record_output(i64 2, i8* null)
  call void @__quantum__rt__result_record_output(%Result* null, i8* getelementptr inbounds ([3 x i8], [3 x i8]* @0, i32 0, i32 0))
  call void @__quantum__rt__result_record_output(%Result* inttoptr (i64 1 to %Result*), i8* getelementptr inbounds ([3 x i8], [3 x i8]* @1, i32 0, i32 0))
  ret void
}

declare void @__quantum__rt__initialize(i8*)
declare void @__quantum__qis__ry__body(double, %Qubit*)
declare void @__quantum__qis__cnot__body(%Qubit*, %Qubit*)
declare void @__quantum__qis__t__adj(%Qubit*)
declare void @__quantum__qis__mz__body(%Qubit*, %Result* writeonly) #1
declare void @__quantum__rt__tuple_record_output(i64, i8*)
declare void @__quantum__rt__result_record_output(%Result*, i8*)

attributes #0 = { "entry_point" "qir_profiles"="base_profile" "output_labeling_schema"="schema_id" "required_num_qubits"="3" "required_num_results"="3" }
attributes #1 = { "irreversible" }

!llvm.module.flags = !{!0, !1, !2, !3}
!0 = !{i32 1, !"qir_major_version", i32 1}
!1 = !{i32 7, !"qir_minor_version", i32 0}
!2 = !{i32 1, !"dynamic_qubit_management", i1 false}
!3 = !{i32 1, !"dynamic_result_management", i1 false}
)llvm";

TEST(QIRImport, ImportsTypedPointerProgramWithUnrecordedResult) {
  const auto exported = roundTrip(QIR_V1);
  // Result 0 reads qubit 1, result 1 reads qubit 0, and result 2 is dropped.
  EXPECT_EQ(sampleQIR(exported), std::vector<std::string>(4, "01"));
  EXPECT_NE(exported.find("c\"r1\\00\""), std::string::npos);
  auto qc = mlir::QCProgram::fromQIRString(QIR_V1);
  MQT_ASSERT_SUCCESS(qc);
  EXPECT_EQ(qc->inspect().numQubits, 3U);
}

TEST(QIRImport, RejectsUnsupportedPrograms) {
  expectImportError(
      replaceAll(std::string(QIR_FEEDBACK), "ret i64 0", "ret i64 42"),
      "must return void or constant zero");
  expectImportError(replaceAll(std::string(QIR_ALIASES), "@sin", "@sin.fake"),
                    "unsupported QIR function or arguments: 'sin.fake'");
  expectImportError(replaceAll(std::string(QIR_ALIASES), "@sin", "@pow"),
                    "unsupported QIR function or arguments: 'pow'");
  expectImportError(replaceAll(std::string(QIR_ALIASES),
                               "declare double @sin(double)",
                               "declare double @sin(double) nobuiltin"),
                    "unsupported QIR function or arguments: 'sin'");
  const std::string source(QIR_V1);
  const auto replace = [&](std::string_view from, std::string_view to) {
    return replaceAll(source, from, to);
  };
  expectImportError(
      replace("br label %body", "%slot = alloca i64\n  br label %body"),
      "unsupported 'alloca' instruction");
  expectImportError(replace("i64 2 to %Qubit*", "i64 3 to %Qubit*"),
                    "below 'required_num_qubits'");
  expectImportError(
      replace("declare void @__quantum__qis__t__adj(%Qubit*)",
              "define void @__quantum__qis__t__adj(%Qubit*) { ret void }"),
      "unsupported 'call' instruction");
  expectImportError(
      replace("call void @__quantum__rt__initialize(i8* null)",
              R"(call void @__quantum__rt__initialize(i8* null) [ "tag"() ])"),
      "unsupported 'call' instruction");
  // Diagnostics quote the rejected instruction.
  expectImportError(
      replace("t__adj", "delay__body"),
      "unsupported QIR function or arguments: '__quantum__qis__delay__body' "
      "in 'call void @__quantum__qis__delay__body(");
  expectImportError(
      replace("\"qir_major_version\", i32 1", "\"qir_major_version\", i32 3"),
      "unsupported QIR major version 3");
  expectImportError(replace("\"qir_major_version\", i32 1",
                            "\"qir_major_version\", i128 18446744073709551616"),
                    "unsupported QIR major version 18446744073709551616");
  expectImportError(
      replace("\"qir_major_version\", i32 1", R"("qir_major_version", !"1")"),
      "nonnegative numeric version flags");
  expectImportError(
      replace("\"qir_minor_version\", i32 0", "\"qir_minor_version\", i32 -1"),
      "nonnegative numeric version flags");
  expectImportError(
      replace("body:\n", "body:\n  %bad = phi i64 [ 0, %output ]\n"),
      "Invalid QIR module");
  expectImportError(
      replace("void @__quantum__qis__mz__body", "i1 @__quantum__qis__mz__body"),
      "unsupported QIR function or arguments");
  expectImportError(replace("tuple_record_output", "custom_record_output"),
                    "unsupported QIR function or arguments");
  expectImportError(replace("tuple_record_output", "bool_record_output"),
                    "unsupported QIR output record");
  expectImportError(replace("rt__initialize", "rt__bool_record_output"),
                    "unsupported QIR output record");
  expectImportError(
      replace("cnot__body(%Qubit* inttoptr (i64 2 to %Qubit*), %Qubit* null)",
              "cnot__body(%Qubit* null, %Qubit* null)"),
      "requires double parameters and distinct static qubits");
  // Output that depends on the path taken has no fixed shape.
  const auto branching =
      replace("br label %output", "br i1 true, label %output, label %end");
  expectImportError(replaceAll(branching, "ret void\n}",
                               "br label %end\nend:\n  ret void\n}"),
                    "must record its output in the block that returns");
  expectImportError(
      replaceAll(branching, "output:\n", "end:\n  ret void\noutput:\n"),
      "multiple return points");
  expectImportError("define void @main() {\n  ret void\n}\n",
                    "exactly one defined entry point");
  expectImportError("not llvm", "expected top-level entity");
}

} // namespace mqt::test::compiler
