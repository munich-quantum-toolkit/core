/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#pragma once

#include "mqt/Conversion/QCToQCO/QCToQCO.h"
#include "mqt/Dialect/MQT/IR/MQTDialect.h"
#include "mqt/Dialect/MQT/Transforms/Passes.h"
#include "mqt/Dialect/QC/IR/QCDialect.h"
#include "mqt/Dialect/QC/IR/QCOps.h"
#include "mqt/Dialect/QIR/Utils/QIRUtils.h"
#include "mqt/Support/Passes.h"

#include "QIRExecutionTest.h"
#include "Support/IRVerification.h"
#include "TestCaseUtils.h"
#include "qc_programs.h"

#include "gtest/gtest.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlow.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Target/LLVMIR/Dialect/Builtin/BuiltinToLLVMIRTranslation.h"
#include "mlir/Target/LLVMIR/Dialect/LLVMIR/LLVMToLLVMIRTranslation.h"
#include "mlir/Target/LLVMIR/Export.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/Module.h"
#include "llvm/Support/raw_ostream.h"

#include <algorithm>
#include <array>
#include <string>

namespace mqt::test {

struct QIRConversionCase {
  const char* name;
  NamedMLIRBuilder<mlir::qc::QCProgramBuilder> programBuilder;
  /// The only QIS function besides measurement that the program lowers to.
  ///
  /// Null skips the check.
  const char* qisFunction = nullptr;
  /// Whether the oracle can simulate an uncollapsed terminal statevector.
  bool terminal = true;
};

using QIRConversionTest = ::mqt::test::TestWithMLIRContext<
    QIRConversionCase, mlir::qc::QCDialect, mlir::LLVM::LLVMDialect,
    mlir::arith::ArithDialect, mlir::func::FuncDialect,
    mlir::memref::MemRefDialect, mlir::scf::SCFDialect,
    mlir::cf::ControlFlowDialect>;

constexpr QIRConversionCase qirCase(const char* name, auto program,
                                    const char* qisFunction = nullptr) {
  return {name, {name, program}, qisFunction};
}

/// Describe a program whose measurements feed later operations.
constexpr QIRConversionCase measurementDependentCase(const char* name,
                                                     auto program) {
  return {name, {name, program}, nullptr, false};
}

inline constexpr auto COMMON_QIR_CASES = std::to_array<QIRConversionCase>({
    qirCase("Barrier", mlir::qc::barrier),
    qirCase("BarrierTwoQubits", mlir::qc::barrierTwoQubits),
    qirCase("BarrierMultipleQubits", mlir::qc::barrierMultipleQubits),
    qirCase("SingleControlledBarrier", mlir::qc::singleControlledBarrier),
    qirCase("GlobalPhase", mlir::qc::globalPhase, mlir::qir::QIR_GPHASE),
    qirCase("H", mlir::qc::h, mlir::qir::QIR_H),
    qirCase("SingleControlledH", mlir::qc::singleControlledH,
            mlir::qir::QIR_CH),
    qirCase("MultipleControlledH", mlir::qc::multipleControlledH,
            mlir::qir::QIR_CCH),
    qirCase("RCCX", mlir::qc::rccx, mlir::qir::QIR_RCCX),
    qirCase("R", mlir::qc::r, mlir::qir::QIR_R),
    qirCase("RX", mlir::qc::rx, mlir::qir::QIR_RX),
    qirCase("SingleControlledSWAP", mlir::qc::singleControlledSwap,
            mlir::qir::QIR_CSWAP),
    qirCase("MultipleControlledSWAP", mlir::qc::multipleControlledSwap,
            mlir::qir::QIR_CCSWAP),
    qirCase("U", mlir::qc::u, mlir::qir::QIR_U),
    qirCase("XXPlusYY", mlir::qc::xxPlusYY, mlir::qir::QIR_XXPLUSYY),
    qirCase("SingleMeasurementToSingleBit",
            mlir::qc::singleMeasurementToSingleBit),
    qirCase("MultipleClassicalRegistersAndMeasurements",
            mlir::qc::multipleClassicalRegistersAndMeasurements),
    qirCase("AllocQubit", mlir::qc::allocQubit),
    qirCase("AllocQubitRegister", mlir::qc::allocQubitRegister),
    qirCase("AllocMultipleQubitRegisters",
            mlir::qc::allocMultipleQubitRegisters),
    qirCase("AllocMultipleQubitRegistersWithOps",
            mlir::qc::allocMultipleQubitRegistersWithOps),
    qirCase("AllocLargeRegister", mlir::qc::allocLargeRegister),
    qirCase("StaticQubits", mlir::qc::staticQubits),
    qirCase("StaticQubitsWithOps", mlir::qc::staticQubitsWithOps),
    qirCase("StaticQubitsWithParametricOps",
            mlir::qc::staticQubitsWithParametricOps),
    qirCase("StaticQubitsWithTwoTargetOps",
            mlir::qc::staticQubitsWithTwoTargetOps),
    qirCase("StaticQubitsWithCtrl", mlir::qc::staticQubitsWithCtrl),
    qirCase("StaticQubitsWithInv", mlir::qc::staticQubitsWithInv),
    qirCase("AllocDeallocPair", mlir::qc::allocDeallocPair),
    qirCase("CtrlTwo", mlir::qc::ctrlTwo),
});

// Both profiles use the same gate patterns. Run the remaining variants once.
inline constexpr auto GATE_QIR_CASES = std::to_array<QIRConversionCase>({
    qirCase("DCX", mlir::qc::dcx, mlir::qir::QIR_DCX),
    qirCase("SingleControlledDCX", mlir::qc::singleControlledDcx,
            mlir::qir::QIR_CDCX),
    qirCase("MultipleControlledDCX", mlir::qc::multipleControlledDcx,
            mlir::qir::QIR_CCDCX),
    qirCase("ECR", mlir::qc::ecr, mlir::qir::QIR_ECR),
    qirCase("SingleControlledECR", mlir::qc::singleControlledEcr,
            mlir::qir::QIR_CECR),
    qirCase("MultipleControlledECR", mlir::qc::multipleControlledEcr,
            mlir::qir::QIR_CCECR),
    qirCase("Identity", mlir::qc::identity, mlir::qir::QIR_I),
    qirCase("SingleControlledIdentity", mlir::qc::singleControlledIdentity,
            mlir::qir::QIR_I),
    qirCase("MultipleControlledIdentity", mlir::qc::multipleControlledIdentity,
            mlir::qir::QIR_I),
    qirCase("iSWAP", mlir::qc::iswap, mlir::qir::QIR_ISWAP),
    qirCase("SingleControllediSWAP", mlir::qc::singleControlledIswap,
            mlir::qir::QIR_CISWAP),
    qirCase("MultipleControllediSWAP", mlir::qc::multipleControlledIswap,
            mlir::qir::QIR_CCISWAP),
    qirCase("P", mlir::qc::p, mlir::qir::QIR_P),
    qirCase("SingleControlledP", mlir::qc::singleControlledP,
            mlir::qir::QIR_CP),
    qirCase("MultipleControlledP", mlir::qc::multipleControlledP,
            mlir::qir::QIR_CCP),
    qirCase("SingleControlledRCCX", mlir::qc::singleControlledRccx,
            mlir::qir::QIR_CRCCX),
    qirCase("MultipleControlledRCCX", mlir::qc::multipleControlledRccx,
            mlir::qir::QIR_CCRCCX),
    qirCase("SingleControlledR", mlir::qc::singleControlledR,
            mlir::qir::QIR_CR),
    qirCase("MultipleControlledR", mlir::qc::multipleControlledR,
            mlir::qir::QIR_CCR),
    qirCase("SingleControlledRX", mlir::qc::singleControlledRx,
            mlir::qir::QIR_CRX),
    qirCase("MultipleControlledRX", mlir::qc::multipleControlledRx,
            mlir::qir::QIR_CCRX),
    qirCase("RXX", mlir::qc::rxx, mlir::qir::QIR_RXX),
    qirCase("SingleControlledRXX", mlir::qc::singleControlledRxx,
            mlir::qir::QIR_CRXX),
    qirCase("MultipleControlledRXX", mlir::qc::multipleControlledRxx,
            mlir::qir::QIR_CCRXX),
    qirCase("RY", mlir::qc::ry, mlir::qir::QIR_RY),
    qirCase("SingleControlledRY", mlir::qc::singleControlledRy,
            mlir::qir::QIR_CRY),
    qirCase("MultipleControlledRY", mlir::qc::multipleControlledRy,
            mlir::qir::QIR_CCRY),
    qirCase("RYY", mlir::qc::ryy, mlir::qir::QIR_RYY),
    qirCase("SingleControlledRYY", mlir::qc::singleControlledRyy,
            mlir::qir::QIR_CRYY),
    qirCase("MultipleControlledRYY", mlir::qc::multipleControlledRyy,
            mlir::qir::QIR_CCRYY),
    qirCase("RZ", mlir::qc::rz, mlir::qir::QIR_RZ),
    qirCase("SingleControlledRZ", mlir::qc::singleControlledRz,
            mlir::qir::QIR_CRZ),
    qirCase("MultipleControlledRZ", mlir::qc::multipleControlledRz,
            mlir::qir::QIR_CCRZ),
    qirCase("RZX", mlir::qc::rzx, mlir::qir::QIR_RZX),
    qirCase("SingleControlledRZX", mlir::qc::singleControlledRzx,
            mlir::qir::QIR_CRZX),
    qirCase("MultipleControlledRZX", mlir::qc::multipleControlledRzx,
            mlir::qir::QIR_CCRZX),
    qirCase("RZZ", mlir::qc::rzz, mlir::qir::QIR_RZZ),
    qirCase("SingleControlledRZZ", mlir::qc::singleControlledRzz,
            mlir::qir::QIR_CRZZ),
    qirCase("MultipleControlledRZZ", mlir::qc::multipleControlledRzz,
            mlir::qir::QIR_CCRZZ),
    qirCase("S", mlir::qc::s, mlir::qir::QIR_S),
    qirCase("SingleControlledS", mlir::qc::singleControlledS,
            mlir::qir::QIR_CS),
    qirCase("MultipleControlledS", mlir::qc::multipleControlledS,
            mlir::qir::QIR_CCS),
    qirCase("Sdg", mlir::qc::sdg, mlir::qir::QIR_SDG),
    qirCase("SingleControlledSdg", mlir::qc::singleControlledSdg,
            mlir::qir::QIR_CSDG),
    qirCase("MultipleControlledSdg", mlir::qc::multipleControlledSdg,
            mlir::qir::QIR_CCSDG),
    qirCase("SWAP", mlir::qc::swap, mlir::qir::QIR_SWAP),
    qirCase("SX", mlir::qc::sx, mlir::qir::QIR_SX),
    qirCase("SingleControlledSX", mlir::qc::singleControlledSx,
            mlir::qir::QIR_CSX),
    qirCase("MultipleControlledSX", mlir::qc::multipleControlledSx,
            mlir::qir::QIR_CCSX),
    qirCase("SXdg", mlir::qc::sxdg, mlir::qir::QIR_SXDG),
    qirCase("SingleControlledSXdg", mlir::qc::singleControlledSxdg,
            mlir::qir::QIR_CSXDG),
    qirCase("MultipleControlledSXdg", mlir::qc::multipleControlledSxdg,
            mlir::qir::QIR_CCSXDG),
    qirCase("T", mlir::qc::t_, mlir::qir::QIR_T),
    qirCase("SingleControlledT", mlir::qc::singleControlledT,
            mlir::qir::QIR_CT),
    qirCase("MultipleControlledT", mlir::qc::multipleControlledT,
            mlir::qir::QIR_CCT),
    qirCase("Tdg", mlir::qc::tdg, mlir::qir::QIR_TDG),
    qirCase("SingleControlledTdg", mlir::qc::singleControlledTdg,
            mlir::qir::QIR_CTDG),
    qirCase("MultipleControlledTdg", mlir::qc::multipleControlledTdg,
            mlir::qir::QIR_CCTDG),
    qirCase("U2", mlir::qc::u2, mlir::qir::QIR_U2),
    qirCase("SingleControlledU2", mlir::qc::singleControlledU2,
            mlir::qir::QIR_CU2),
    qirCase("MultipleControlledU2", mlir::qc::multipleControlledU2,
            mlir::qir::QIR_CCU2),
    qirCase("SingleControlledU", mlir::qc::singleControlledU,
            mlir::qir::QIR_CU),
    qirCase("MultipleControlledU", mlir::qc::multipleControlledU,
            mlir::qir::QIR_CCU),
    qirCase("X", mlir::qc::x, mlir::qir::QIR_X),
    qirCase("SingleControlledX", mlir::qc::singleControlledX,
            mlir::qir::QIR_CX),
    qirCase("MultipleControlledX", mlir::qc::multipleControlledX,
            mlir::qir::QIR_CCX),
    qirCase("XXMinusYY", mlir::qc::xxMinusYY, mlir::qir::QIR_XXMINUSYY),
    qirCase("SingleControlledXXMinusYY", mlir::qc::singleControlledXxMinusYY,
            mlir::qir::QIR_CXXMINUSYY),
    qirCase("MultipleControlledXXMinusYY",
            mlir::qc::multipleControlledXxMinusYY, mlir::qir::QIR_CCXXMINUSYY),
    qirCase("SingleControlledXXPlusYY", mlir::qc::singleControlledXxPlusYY,
            mlir::qir::QIR_CXXPLUSYY),
    qirCase("MultipleControlledXXPlusYY", mlir::qc::multipleControlledXxPlusYY,
            mlir::qir::QIR_CCXXPLUSYY),
    qirCase("Y", mlir::qc::y, mlir::qir::QIR_Y),
    qirCase("SingleControlledY", mlir::qc::singleControlledY,
            mlir::qir::QIR_CY),
    qirCase("MultipleControlledY", mlir::qc::multipleControlledY,
            mlir::qir::QIR_CCY),
    qirCase("Z", mlir::qc::z, mlir::qir::QIR_Z),
    qirCase("SingleControlledZ", mlir::qc::singleControlledZ,
            mlir::qir::QIR_CZ),
    qirCase("MultipleControlledZ", mlir::qc::multipleControlledZ,
            mlir::qir::QIR_CCZ),
});

inline bool verifyQIRTestStage(mlir::ModuleOp moduleOp, llvm::StringRef stage) {
  const bool valid = mlir::succeeded(mlir::verify(moduleOp));
  if (!valid || irPrintingForced()) {
    llvm::errs() << stage << ":\n";
    moduleOp.print(llvm::errs());
    llvm::errs() << '\n';
  }
  return valid;
}

/// Rotate each qubit that the entry block defines before the first
/// measurement, reset, or region operation.
///
/// Distinct angles make amplitudes and relative phases depend on the wire, so
/// controls on nonzero states, wire-order, and phase errors become observable.
inline llvm::SmallVector<llvm::StringRef>
prepareDistinctInputs(mlir::ModuleOp moduleOp) {
  llvm::SmallVector<llvm::StringRef> gates;
  auto entry = mlir::mqt::getEntryPoint(moduleOp);
  mlir::OpBuilder builder(moduleOp.getContext());
  double angle = 0.4;
  for (auto& op : llvm::make_early_inc_range(entry.front())) {
    if (mlir::isa<mlir::qc::MeasureOp, mlir::qc::ResetOp>(op) ||
        op.getNumRegions() != 0) {
      break;
    }
    if (op.getNumResults() != 1 ||
        !mlir::isa<mlir::qc::QubitType>(op.getResult(0).getType())) {
      continue;
    }
    builder.setInsertionPointAfter(&op);
    auto qubit = op.getResult(0);
    mlir::qc::RYOp::create(builder, op.getLoc(), qubit, angle);
    mlir::qc::RZOp::create(builder, op.getLoc(), qubit, angle + 0.3);
    gates.append({mlir::qir::QIR_RY, mlir::qir::QIR_RZ});
    angle += 0.5;
  }
  return gates;
}

/// Lower a QC program to QIR in the order the compiler pipeline uses.
inline mlir::LogicalResult
lowerToQIR(mlir::ModuleOp moduleOp,
           llvm::function_ref<mlir::LogicalResult(mlir::ModuleOp)> convert) {
  if (mlir::failed(::runQCCleanupPipeline(moduleOp))) {
    return mlir::failure();
  }
  mlir::PassManager modifierLowering(moduleOp.getContext());
  modifierLowering.addPass(mlir::mqt::createLowerQuantumModifiers());
  if (mlir::failed(modifierLowering.run(moduleOp))) {
    return mlir::failure();
  }
  return convert(moduleOp);
}

/// Translate converted QIR to LLVM IR text with QIR module flag widths.
inline std::string translateToLLVMIR(mlir::ModuleOp moduleOp) {
  mlir::DialectRegistry registry;
  mlir::registerBuiltinDialectTranslation(registry);
  mlir::registerLLVMDialectTranslation(registry);
  moduleOp.getContext()->appendDialectRegistry(registry);
  llvm::LLVMContext context;
  auto llvmModule = mlir::translateModuleToLLVMIR(moduleOp, context);
  if (!llvmModule) {
    return {};
  }
  mlir::qir::normalizeQIRModuleFlags(*llvmModule);
  std::string text;
  llvm::raw_string_ostream stream(text);
  llvmModule->print(stream, nullptr);
  return text;
}

/// Expect valid QIR that lowers gates to the expected QIS functions and
/// executes like the QC program.
///
/// A QCO simulation of the source program is the semantic oracle. Counts check
/// recorded results and their output order; terminal programs also compare
/// the full statevector, including global phase and wire order.
inline void expectFaithfulQIR(
    mlir::MLIRContext* context, const QIRConversionCase& testCase,
    llvm::function_ref<mlir::LogicalResult(mlir::ModuleOp)> convert) {
  SCOPED_TRACE(testCase.name);
  auto oracle = buildMLIRProgram(context, testCase.programBuilder);
  ASSERT_TRUE(oracle);
  auto expected = prepareDistinctInputs(*oracle);
  ASSERT_TRUE(verifyQIRTestStage(*oracle, "Original QC IR"));
  mlir::OwningOpRef<mlir::ModuleOp> converted(oracle->clone());
  ASSERT_TRUE(mlir::succeeded(lowerToQIR(*converted, convert)));
  ASSERT_TRUE(verifyQIRTestStage(*converted, "Converted QIR"));
  if (testCase.qisFunction != nullptr) {
    expected.push_back(testCase.qisFunction);
    llvm::SmallVector<llvm::StringRef> callees;
    converted->walk([&](mlir::LLVM::CallOp call) {
      const auto callee = call.getCallee();
      if (callee && callee->starts_with("__quantum__qis__") &&
          *callee != mlir::qir::QIR_MEASURE) {
        callees.push_back(*callee);
      }
    });
    EXPECT_TRUE(std::ranges::is_permutation(callees, expected))
        << "expected " << testCase.qisFunction
        << " in addition to the preparation gates";
  }
  const auto llvmIR = translateToLLVMIR(*converted);
  ASSERT_FALSE(llvmIR.empty());
  mlir::PassManager toQCO(context);
  toQCO.addPass(mlir::createQCToQCO());
  ASSERT_TRUE(mlir::succeeded(toQCO.run(*oracle)));
  auto entry = mlir::mqt::getEntryPoint(*oracle);
  // Without classical results, QIR records nothing while the oracle samples
  // every wire.
  if (entry.getNumResults() != 0) {
    expectQIRCountsMatchQCO(llvmIR, entry);
  }
  if (testCase.terminal) {
    expectQIRStateMatchesQCO(llvmIR, entry);
  }
}

/// Expect a failed conversion that reports the given diagnostic.
inline void expectConversionFailure(
    mlir::ModuleOp moduleOp, llvm::StringRef expected,
    llvm::function_ref<mlir::LogicalResult(mlir::ModuleOp)> convert) {
  ASSERT_TRUE(mlir::succeeded(mlir::verify(moduleOp)));
  bool diagnosed = false;
  mlir::ScopedDiagnosticHandler handler(
      moduleOp.getContext(), [&](mlir::Diagnostic& diagnostic) {
        diagnosed |= llvm::StringRef(diagnostic.str()).contains(expected);
        return mlir::success();
      });
  EXPECT_TRUE(mlir::failed(convert(moduleOp)));
  EXPECT_TRUE(diagnosed) << expected.str();
}

} // namespace mqt::test
