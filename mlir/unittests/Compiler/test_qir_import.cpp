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
#include "mqt/Dialect/QIR/Execution/JIT/Session.h"
#include "mqt/Dialect/QIR/Utils/QIRProfile.h"

#include "support/TestSupport.hpp"

#include "gtest/gtest.h"

#include "llvm/Support/Error.h"
#include "llvm/Support/LogicalResult.h"

#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace mqt::test::compiler {

/// Execute deterministic QIR and return the output row of every shot.
static std::vector<std::string> sampleQIR(const std::string& llvmIR) {
  auto session = value(::qir::JitSession::create(
      llvmIR, "qir", ::qir::Execution::Sampling, 42, nullptr));
  std::vector<std::string> rows;
  EXPECT_EQ(value(session->sample(4, rows)), 0);
  return rows;
}

/// Import QIR and export it again as LLVM assembly or bitcode.
static std::string
roundTrip(std::string_view source,
          mlir::PayloadEncoding encoding = mlir::PayloadEncoding::Text,
          mlir::QIRProfile profile = mlir::QIRProfile::Base) {
  auto qc = mlir::QCProgram::fromQIRString(source);
  if (!qc) {
    ADD_FAILURE() << llvm::toString(qc.takeError());
    return {};
  }
  auto qir = std::move(*qc).intoQIR(profile);
  EXPECT_TRUE(mlir::succeeded(qir));
  auto llvmIR = std::move(*qir).intoLLVMIR(encoding);
  EXPECT_TRUE(mlir::succeeded(llvmIR));
  return std::move(*llvmIR);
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

// A program in the style of other toolchains: no profile name, a `void` entry
// point, a barrier without arguments, and a tuple whose first field is
// addressed through the tuple itself.
static constexpr std::string_view QIR_EXTERNAL = R"llvm(
@a = internal constant [2 x i8] c"a\00"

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
  call void @__quantum__rt__array_record_output(i64 2, ptr @a)
  call void @__quantum__rt__result_record_output(ptr null, ptr null)
  call void @__quantum__rt__result_record_output(ptr inttoptr (i64 1 to ptr), ptr null)
  call void @__quantum__rt__array_record_output(i64 1, ptr @a)
  call void @__quantum__rt__result_record_output(ptr null, ptr null)
  call void @__quantum__rt__result_record_output(ptr inttoptr (i64 2 to ptr), ptr null)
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
  // Result 0 is one before the reset and appears in both arrays. The arrays
  // share a label.
  EXPECT_EQ(sampleQIR(roundTrip(QIR_EXTERNAL, mlir::PayloadEncoding::Text,
                                mlir::QIRProfile::Adaptive)),
            std::vector<std::string>(4, "1011"));
  auto qc = mlir::QCProgram::fromQIRString(QIR_EXTERNAL);
  MQT_ASSERT_SUCCESS(qc);
  const auto operations = qc->operationCounts();
  EXPECT_EQ(operations.at("qc.barrier"), 1U);
  EXPECT_EQ(operations.at("qc.reset"), 1U);
  EXPECT_EQ(operations.at("qc.ctrl"), 1U);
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

TEST(QIRImport, RejectsProgramsBeyondTheBaseProfile) {
  const std::string source(QIR_V1);
  const auto replace = [&](std::string_view from, std::string_view to) {
    auto changed = source;
    for (auto at = changed.find(from); at != std::string::npos;
         at = changed.find(from, at + to.size())) {
      changed.replace(at, from.size(), to);
    }
    return changed;
  };
  expectImportError(
      replace("br label %output", "br i1 true, label %output, label %body"),
      "unsupported 'br' instruction");
  expectImportError(replace("i64 2 to %Qubit*", "i64 3 to %Qubit*"),
                    "below 'required_num_qubits'");
  expectImportError(
      replace("t__adj", "tdg__body"),
      "unsupported QIR function or arguments: '__quantum__qis__tdg__body'");
  expectImportError(
      replace("\"qir_major_version\", i32 1", "\"qir_major_version\", i32 3"),
      "unsupported QIR major version 3");
  expectImportError(
      replace("cnot__body(%Qubit* inttoptr (i64 2 to %Qubit*), %Qubit* null)",
              "cnot__body(%Qubit* null, %Qubit* null)"),
      "requires constant parameters and distinct static qubits");
  expectImportError("define void @main() {\n  ret void\n}\n",
                    "exactly one defined entry point");
  expectImportError("not llvm", "expected top-level entity");
}

} // namespace mqt::test::compiler
