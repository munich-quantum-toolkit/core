/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "mqt/Dialect/QIR/Transforms/Passes.h"
#include "mqt/Dialect/QIR/Utils/QIRUtils.h"
#include "mqt/Support/Passes.h"

#include "gtest/gtest.h"

#include "mlir/Dialect/LLVMIR/LLVMAttrs.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/LLVMIR/LLVMTypes.h"
#include "mlir/IR/Block.h"
#include "mlir/IR/BlockSupport.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OperationSupport.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Target/LLVMIR/Dialect/Builtin/BuiltinToLLVMIRTranslation.h"
#include "mlir/Target/LLVMIR/Dialect/LLVMIR/LLVMToLLVMIRTranslation.h"
#include "mlir/Target/LLVMIR/Export.h"

#include "llvm/ADT/APInt.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/Metadata.h"
#include "llvm/IR/Module.h"
#include "llvm/Support/Casting.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/raw_ostream.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

using namespace mlir;
using namespace qir;

static LLVM::ModuleFlagAttr findModuleFlag(ModuleOp moduleOp,
                                           const StringRef name) {
  LLVM::ModuleFlagAttr result;
  moduleOp->walk([&](LLVM::ModuleFlagsOp flagsOp) {
    for (const auto flag :
         flagsOp.getFlags().getAsRange<LLVM::ModuleFlagAttr>()) {
      if (flag.getKey().getValue() == name) {
        result = flag;
      }
    }
  });
  return result;
}

static LogicalResult attachQIRMetadata(ModuleOp module,
                                       QIRProfile profile = QIRProfile::Base) {
  PassManager manager(module.getContext());
  manager.addPass(qir::createQIRSetAttributesAndMetadata({profile}));
  return manager.run(module);
}

namespace {

class QIRTest : public testing::Test {
protected:
  std::unique_ptr<MLIRContext> context;

  // GoogleTest requires this override name.
  // NOLINTNEXTLINE(readability-identifier-naming)
  void SetUp() override {
    DialectRegistry registry;
    registry.insert<LLVM::LLVMDialect>();
    context = std::make_unique<MLIRContext>();
    context->appendDialectRegistry(registry);
    context->loadAllAvailableDialects();
  }
};

} // namespace

TEST_F(QIRTest, CleanupPreservesCheckedQubitAllocation) {
  auto program = parseSourceString<ModuleOp>(R"mlir(
    llvm.func @__quantum__rt__qubit_array_allocate(i64, !llvm.ptr, !llvm.ptr)
    llvm.func @__quantum__rt__qubit_array_release(i64, !llvm.ptr)
    llvm.func @checked() -> i1 {
      %one = llvm.mlir.constant(1 : i64) : i64
      %array = llvm.alloca %one x !llvm.ptr : (i64) -> !llvm.ptr
      %err = llvm.alloca %one x i1 : (i64) -> !llvm.ptr
      llvm.call @__quantum__rt__qubit_array_allocate(%one, %array, %err) : (i64, !llvm.ptr, !llvm.ptr) -> ()
      llvm.call @__quantum__rt__qubit_array_release(%one, %array) : (i64, !llvm.ptr) -> ()
      %status = llvm.load %err : !llvm.ptr -> i1
      llvm.return %status : i1
    })mlir",
                                             context.get());
  ASSERT_TRUE(program);
  PassManager manager(context.get());
  manager.addPass(createQIRCleanupPass());
  ASSERT_TRUE(succeeded(manager.run(*program)));
  auto checked = program->lookupSymbol<LLVM::LLVMFuncOp>("checked");
  auto calls = llvm::to_vector(checked.front().getOps<LLVM::CallOp>());
  ASSERT_EQ(calls.size(), 2U);
  EXPECT_EQ(calls[0].getCallee(), QIR_QUBIT_ARRAY_ALLOC);
  EXPECT_EQ(calls[1].getCallee(), QIR_QUBIT_ARRAY_RELEASE);
  auto returned = cast<LLVM::ReturnOp>(checked.front().getTerminator());
  auto load = returned.getOperand(0).getDefiningOp<LLVM::LoadOp>();
  ASSERT_TRUE(load);
  EXPECT_EQ(load.getAddr(), calls[0].getOperand(2));
}

TEST_F(QIRTest, CleanupErasesUnreachableBlocks) {
  auto program = parseSourceString<ModuleOp>(R"mlir(module {
    llvm.func @__quantum__qis__x__body(!llvm.ptr)
    llvm.func @__quantum__qis__z__body(!llvm.ptr)
    llvm.func @main() attributes {passthrough = ["entry_point"]} {
      %zero = llvm.mlir.zero : !llvm.ptr
      llvm.call @__quantum__qis__x__body(%zero) : (!llvm.ptr) -> ()
      llvm.br ^exit
    ^unreachable:
      llvm.call @__quantum__qis__z__body(%zero) : (!llvm.ptr) -> ()
      llvm.br ^exit
    ^exit:
      llvm.return
    }
  })mlir",
                                             context.get());
  ASSERT_TRUE(program);
  ASSERT_TRUE(
      succeeded(runQIRCleanupPipeline(program.get(), QIRProfile::Adaptive)));
  EXPECT_TRUE(succeeded(verify(*program)));
  EXPECT_TRUE(program->lookupSymbol("__quantum__qis__x__body"));
  EXPECT_FALSE(program->lookupSymbol("__quantum__qis__z__body"));
}

TEST_F(QIRTest, CanonicalizesDuplicateStaticQubits) {
  auto program = parseSourceString<ModuleOp>(R"mlir(module {
    llvm.func @__quantum__qis__x__body(!llvm.ptr)
    llvm.func @__quantum__qis__cx__body(!llvm.ptr, !llvm.ptr)
    llvm.func @main() -> i64 attributes {passthrough = ["entry_point"]} {
      %zero = llvm.mlir.constant(0 : i64) : i64
      %zeroAgain = llvm.mlir.constant(0 : i64) : i64
      %one = llvm.mlir.constant(1 : i64) : i64
      %q0 = llvm.inttoptr %zero : i64 to !llvm.ptr
      %q1 = llvm.inttoptr %one : i64 to !llvm.ptr
      %q0Again = llvm.inttoptr %zeroAgain : i64 to !llvm.ptr
      %q1Again = llvm.inttoptr %one : i64 to !llvm.ptr
      llvm.call @__quantum__qis__x__body(%q0) : (!llvm.ptr) -> ()
      llvm.call @__quantum__qis__x__body(%q1) : (!llvm.ptr) -> ()
      llvm.call @__quantum__qis__cx__body(%q0Again, %q1Again) : (!llvm.ptr, !llvm.ptr) -> ()
      llvm.return %zero : i64
    }
  })mlir",
                                             context.get());
  ASSERT_TRUE(program);
  ASSERT_TRUE(
      succeeded(runQIRCleanupPipeline(program.get(), QIRProfile::Adaptive)));
  EXPECT_TRUE(succeeded(verify(*program)));
  size_t pointers = 0;
  program->walk([&](LLVM::IntToPtrOp) { ++pointers; });
  EXPECT_EQ(pointers, 2U);
  SmallVector<LLVM::CallOp> calls;
  program->walk([&](LLVM::CallOp call) { calls.push_back(call); });
  ASSERT_EQ(calls.size(), 3U);
  EXPECT_EQ(calls[2].getOperand(0), calls[0].getOperand(0));
  EXPECT_EQ(calls[2].getOperand(1), calls[1].getOperand(0));
  EXPECT_NE(calls[0].getOperand(0), calls[1].getOperand(0));
}

TEST_F(QIRTest, ResultLabelsAvoidConflictingSymbols) {
  auto moduleOp = parseSourceString<ModuleOp>(R"mlir(module {
    llvm.func @l1()
    llvm.mlir.global internal constant @l2("other\00")
    llvm.mlir.global internal @l3("mutable\00")
    llvm.mlir.global internal constant @l4("address_space\00") {addr_space = 1 : i32}
    llvm.mlir.global available_externally constant @l5("import\00")
    llvm.func @main() attributes {passthrough = ["entry_point"]} {
      llvm.return
    }
  })mlir",
                                              context.get());
  ASSERT_TRUE(moduleOp);
  auto main = getMainFunction(*moduleOp);
  ASSERT_TRUE(main);
  OpBuilder builder(main.front().getTerminator());
  auto value = LLVM::ConstantOp::create(builder, main.getLoc(),
                                        builder.getI64IntegerAttr(42))
                   .getResult();
  const std::array outputs{
      OutputRecord{"collision", value}, OutputRecord{"first", value},
      OutputRecord{"mutable", value},   OutputRecord{"address_space", value},
      OutputRecord{"import", value},
  };
  ASSERT_TRUE(succeeded(emitOutputRecording(builder, main, outputs)));
  ASSERT_TRUE(succeeded(verify(*moduleOp)));

  auto calls = llvm::to_vector(main.front().getOps<LLVM::CallOp>());
  ASSERT_EQ(calls.size(), outputs.size());
  for (auto [call, output] : llvm::zip_equal(calls, outputs)) {
    auto address = call.getOperand(1).getDefiningOp<LLVM::AddressOfOp>();
    ASSERT_TRUE(address);
    auto global =
        moduleOp->lookupSymbol<LLVM::GlobalOp>(address.getGlobalName());
    ASSERT_TRUE(global);
    EXPECT_TRUE(global.getConstant());
    EXPECT_EQ(global.getAddrSpace(), 0U);
    EXPECT_EQ(global.getLinkage(), LLVM::Linkage::Internal);
    EXPECT_EQ(global.getValueAttr(),
              builder.getStringAttr(output.label + '\0'));
  }
}

TEST_F(QIRTest, ReusedDeclarationsPreserveAttributesIdempotently) {
  OpBuilder builder(context.get());
  const auto location = builder.getUnknownLoc();
  OwningOpRef moduleOp = ModuleOp::create(location);
  builder.setInsertionPointToStart(moduleOp->getBody());
  const auto ptrType = LLVM::LLVMPointerType::get(context.get());
  const Type voidType = LLVM::LLVMVoidType::get(context.get());
  const auto nounwind = builder.getStringAttr("nounwind");
  const auto targetCPU = builder.getStrArrayAttr({"target-cpu", "generic"});

  for (const StringRef name : {
           StringRef(QIR_MEASURE),
           StringRef(QIR_RESET),
           StringRef(QIR_READ_RESULT),
       }) {
    SCOPED_TRACE(name.str());
    const SmallVector<Type> parameters(name == QIR_MEASURE ? 2 : 1, ptrType);
    const auto returnType =
        name == QIR_READ_RESULT ? builder.getI1Type() : voidType;
    const auto functionType =
        LLVM::LLVMFunctionType::get(returnType, parameters);
    auto declaration =
        LLVM::LLVMFuncOp::create(builder, location, name, functionType);
    declaration->setAttr("passthrough",
                         builder.getArrayAttr({nounwind, targetCPU}));

    EXPECT_EQ(
        getOrCreateFunctionDeclaration(builder, *moduleOp, name, functionType),
        declaration);
    EXPECT_EQ(
        getOrCreateFunctionDeclaration(builder, *moduleOp, name, functionType),
        declaration);

    const auto passthrough =
        declaration->getAttrOfType<ArrayAttr>("passthrough");
    ASSERT_TRUE(passthrough);
    ASSERT_EQ(passthrough.size(), name == QIR_READ_RESULT ? 2U : 3U);
    EXPECT_EQ(passthrough[0], nounwind);
    EXPECT_EQ(passthrough[1], targetCPU);
    EXPECT_EQ(llvm::count(passthrough, builder.getStringAttr("irreversible")),
              name == QIR_READ_RESULT ? 0 : 1);
    if (name == QIR_MEASURE) {
      EXPECT_TRUE(
          declaration.getArgAttr(1, LLVM::LLVMDialect::getWriteOnlyAttrName()));
    } else if (name == QIR_READ_RESULT) {
      EXPECT_TRUE(
          declaration.getArgAttr(0, LLVM::LLVMDialect::getReadonlyAttrName()));
    }
  }
}

TEST_F(QIRTest, MetadataPassRequiresExactlyOneEntryPointAtomically) {
  for (const size_t numEntryPoints : {0U, 2U}) {
    SCOPED_TRACE(testing::Message() << "numEntryPoints=" << numEntryPoints);
    OpBuilder builder(context.get());
    const auto location = builder.getUnknownLoc();
    OwningOpRef module = ModuleOp::create(location);
    builder.setInsertionPointToStart(module->getBody());
    const auto functionType =
        LLVM::LLVMFunctionType::get(LLVM::LLVMVoidType::get(context.get()), {});
    for (size_t i = 0; i < std::max<size_t>(numEntryPoints, 1); ++i) {
      auto function = LLVM::LLVMFuncOp::create(
          builder, location, "function" + std::to_string(i), functionType);
      if (i < numEntryPoints) {
        function->setAttr("passthrough",
                          builder.getStrArrayAttr({"entry_point"}));
      }
      auto* block = function.addEntryBlock(builder);
      builder.setInsertionPointToEnd(block);
      LLVM::ReturnOp::create(builder, location, ValueRange{});
      builder.setInsertionPointToEnd(module->getBody());
    }
    ASSERT_TRUE(succeeded(verify(*module)));

    OwningOpRef before = module->clone();
    EXPECT_TRUE(failed(attachQIRMetadata(*module)));
    EXPECT_TRUE(OperationEquivalence::isEquivalentTo(
        module.get(), before->getOperation(),
        OperationEquivalence::Flags::None));
  }
}

TEST_F(QIRTest, PreservesUnrelatedMetadataIdempotently) {
  OpBuilder builder(context.get());
  const auto location = builder.getUnknownLoc();
  OwningOpRef module = ModuleOp::create(location);
  builder.setInsertionPointToStart(module->getBody());
  const auto unrelated =
      LLVM::ModuleFlagAttr::get(context.get(), LLVM::ModFlagBehavior::Warning,
                                builder.getStringAttr("Debug Info Version"),
                                builder.getI32IntegerAttr(3));
  const auto staleQIR = LLVM::ModuleFlagAttr::get(
      context.get(), LLVM::ModFlagBehavior::Error,
      builder.getStringAttr("qir_major_version"), builder.getI32IntegerAttr(1));
  const auto staleWritable = LLVM::ModuleFlagAttr::get(
      context.get(), LLVM::ModFlagBehavior::Error,
      builder.getStringAttr("writable_results"), builder.getI32IntegerAttr(1));
  LLVM::ModuleFlagsOp::create(
      builder, location,
      builder.getArrayAttr({unrelated, staleQIR, staleWritable}));
  const auto functionType =
      LLVM::LLVMFunctionType::get(LLVM::LLVMVoidType::get(context.get()), {});
  auto main = LLVM::LLVMFuncOp::create(builder, location, "main", functionType);
  const auto nounwind = builder.getStringAttr("nounwind");
  const auto target = builder.getStrArrayAttr({"target-cpu", "generic"});
  const auto staleProfile =
      builder.getStrArrayAttr({"qir_profiles", "stale_profile"});
  main.setPassthroughAttr(builder.getArrayAttr(
      {builder.getStringAttr("entry_point"), nounwind, target, staleProfile}));
  auto* block = main.addEntryBlock(builder);
  builder.setInsertionPointToEnd(block);
  LLVM::ReturnOp::create(builder, location, ValueRange{});
  ASSERT_TRUE(succeeded(verify(*module)));

  ASSERT_TRUE(succeeded(attachQIRMetadata(*module)));
  const auto preserved = findModuleFlag(*module, "Debug Info Version");
  ASSERT_TRUE(preserved);
  EXPECT_EQ(preserved.getBehavior(), LLVM::ModFlagBehavior::Warning);
  EXPECT_EQ(cast<IntegerAttr>(preserved.getValue()).getInt(), 3);
  const auto qirMajor = findModuleFlag(*module, "qir_major_version");
  ASSERT_TRUE(qirMajor);
  EXPECT_EQ(cast<IntegerAttr>(qirMajor.getValue()).getInt(), 2);
  EXPECT_FALSE(findModuleFlag(*module, "writable_results"));

  const auto passthrough = main.getPassthroughAttr();
  ASSERT_TRUE(passthrough);
  EXPECT_TRUE(llvm::is_contained(passthrough, nounwind));
  EXPECT_TRUE(llvm::is_contained(passthrough, target));
  const auto baseProfile =
      builder.getStrArrayAttr({"qir_profiles", "base_profile"});
  EXPECT_EQ(llvm::count(passthrough, baseProfile), 1U);
  EXPECT_FALSE(llvm::is_contained(passthrough, staleProfile));

  OwningOpRef afterFirstRun = module->clone();
  ASSERT_TRUE(succeeded(attachQIRMetadata(*module)));
  EXPECT_TRUE(OperationEquivalence::isEquivalentTo(
      module.get(), afterFirstRun->getOperation(),
      OperationEquivalence::Flags::None));
}

TEST_F(QIRTest, BaseChecksMeasuredResultIdsInExecutionOrder) {
  const auto check = [&](StringRef first, StringRef recordedId, bool valid) {
    const auto source = llvm::formatv(R"mlir(
      llvm.func @__quantum__qis__mz__body(!llvm.ptr, !llvm.ptr)
      llvm.func @__quantum__rt__result_record_output(!llvm.ptr, !llvm.ptr)
      llvm.func @main() attributes {{passthrough = ["entry_point"]} {{
        %zero = llvm.mlir.zero : !llvm.ptr
        llvm.br ^{0}
      ^output:
        %id = {1} : i64
        %result = llvm.inttoptr %id : i64 to !llvm.ptr
        llvm.call @__quantum__rt__result_record_output(%result, %zero) : (!llvm.ptr, !llvm.ptr) -> ()
        llvm.return
      ^measure:
        llvm.call @__quantum__qis__mz__body(%zero, %zero) : (!llvm.ptr, !llvm.ptr) -> ()
        llvm.br ^output
      }
    )mlir",
                                      first, recordedId)
                            .str();
    SCOPED_TRACE(source);
    auto moduleOp = parseSourceString<ModuleOp>(source, context.get());
    ASSERT_TRUE(moduleOp);
    EXPECT_EQ(succeeded(attachQIRMetadata(*moduleOp)), valid);
  };
  check("measure", "llvm.mlir.constant(0 : i64)", true);
  check("measure", "llvm.mlir.zero", true);
  check("measure", "llvm.mlir.constant(1 : i64)", false);
  check("output", "llvm.mlir.zero", false);
}

TEST_F(QIRTest, MetadataDeclaresResourceCapacities) {
  struct CapacityCase {
    SmallVector<int64_t> indices;
    StringRef requiredCapacity;
  };
  const std::array cases{
      CapacityCase{.indices = {}, .requiredCapacity = "0"},
      CapacityCase{.indices = {0}, .requiredCapacity = "1"},
      CapacityCase{.indices = {0, 1, 0}, .requiredCapacity = "2"},
      CapacityCase{.indices = {7, 2, 7}, .requiredCapacity = "8"},
  };

  for (const auto profile : {QIRProfile::Base, QIRProfile::Adaptive}) {
    for (const auto& testCase : cases) {
      SCOPED_TRACE(testing::Message()
                   << "profile=" << static_cast<int>(profile)
                   << ", requiredCapacity=" << testCase.requiredCapacity.str());
      std::string body;
      llvm::raw_string_ostream stream(body);
      size_t gate = 0;
      for (const auto index : testCase.indices) {
        stream << llvm::formatv(R"mlir(
          %index{0} = llvm.mlir.constant({1} : i64) : i64
          %qubit{0} = llvm.inttoptr %index{0} : i64 to !llvm.ptr
          llvm.call @__quantum__qis__x__body(%qubit{0}) : (!llvm.ptr) -> ())mlir",
                                gate++, index);
      }
      for (auto index : llvm::SetVector<int64_t>(testCase.indices.begin(),
                                                 testCase.indices.end())) {
        stream << llvm::formatv(R"mlir(
          %measured{0} = llvm.mlir.constant({0} : i64) : i64
          %target{0} = llvm.inttoptr %measured{0} : i64 to !llvm.ptr
          %result{0} = llvm.inttoptr %measured{0} : i64 to !llvm.ptr
          llvm.call @__quantum__qis__mz__body(%target{0}, %result{0}) : (!llvm.ptr, !llvm.ptr) -> ()
          llvm.call @__quantum__rt__result_record_output(%result{0}, %label) : (!llvm.ptr, !llvm.ptr) -> ())mlir",
                                index);
      }
      auto moduleOp = parseSourceString<ModuleOp>(llvm::formatv(R"mlir(module {{
            llvm.func @__quantum__qis__x__body(!llvm.ptr)
            llvm.func @__quantum__qis__mz__body(!llvm.ptr, !llvm.ptr)
            llvm.func @__quantum__rt__result_record_output(!llvm.ptr, !llvm.ptr)
            llvm.func @main() -> i64 attributes {{passthrough = ["entry_point"]} {{
              %label = llvm.mlir.zero : !llvm.ptr{0}
              %zero = llvm.mlir.constant(0 : i64) : i64
              llvm.return %zero : i64
            }
          })mlir",
                                                                body)
                                                      .str(),
                                                  context.get());
      ASSERT_TRUE(moduleOp);
      ASSERT_TRUE(succeeded(attachQIRMetadata(*moduleOp, profile)));
      auto main = getMainFunction(moduleOp.get());
      ASSERT_TRUE(main);
      const auto passthrough = main.getPassthroughAttr();
      ASSERT_TRUE(passthrough);
      OpBuilder builder(context.get());
      for (const StringRef attribute :
           {"required_num_qubits", "required_num_results"}) {
        EXPECT_TRUE(llvm::is_contained(
            passthrough,
            builder.getStrArrayAttr({attribute, testCase.requiredCapacity})));
      }
    }
  }
}

TEST_F(QIRTest, MetadataCountsResourceRolesAcrossCalls) {
  struct Case {
    StringRef instruction;
    StringRef qubits;
    StringRef results;
  };
  for (const auto& testCase : {
           Case{
               .instruction =
                   "llvm.call @__quantum__qis__mz__body(%zero, %r9) : "
                   "(!llvm.ptr, !llvm.ptr) -> ()",
               .qubits = "1",
               .results = "10",
           },
           Case{
               .instruction =
                   "llvm.call @__quantum__qis__cnot__body(%q7, %zero) : "
                   "(!llvm.ptr, !llvm.ptr) -> ()",
               .qubits = "8",
               .results = "0",
           },
           Case{
               .instruction =
                   "%bit = llvm.call @__quantum__rt__read_result(%r9) : "
                   "(!llvm.ptr) -> i1",
               .qubits = "0",
               .results = "10",
           },
           Case{
               .instruction =
                   "%bit = llvm.mlir.constant(true) : i1\n"
                   "llvm.call @__quantum__rt__write_result(%bit, %r9) : "
                   "(i1, !llvm.ptr) -> ()",
               .qubits = "0",
               .results = "10",
           },
           Case{
               .instruction =
                   "llvm.call @__quantum__rt__result_record_output(%r9, %zero) "
                   ": "
                   "(!llvm.ptr, !llvm.ptr) -> ()",
               .qubits = "0",
               .results = "10",
           },
           Case{
               .instruction =
                   "llvm.call @__quantum__qis__mz__body(%zero, %zero) : "
                   "(!llvm.ptr, !llvm.ptr) -> ()",
               .qubits = "1",
               .results = "1",
           },
           Case{
               .instruction = "llvm.call @__quantum__qis__mz__body(%q, %r) : "
                              "(!llvm.ptr, !llvm.ptr) -> ()",
               .qubits = "0",
               .results = "0",
           },
           Case{
               .instruction = "llvm.call @helper(%zero, %r9) : "
                              "(!llvm.ptr, !llvm.ptr) -> ()\n"
                              "llvm.call @helper(%q7, %zero) : "
                              "(!llvm.ptr, !llvm.ptr) -> ()",
               .qubits = "8",
               .results = "10",
           },
           Case{
               .instruction =
                   "%returned = llvm.call @supply() : () -> !llvm.ptr\n"
                   "%again = llvm.call @supply() : () -> !llvm.ptr\n"
                   "llvm.call @__quantum__qis__cnot__body(%returned, %again) : "
                   "(!llvm.ptr, !llvm.ptr) -> ()",
               .qubits = "8",
               .results = "0",
           },
           Case{
               .instruction =
                   "%choice = llvm.mlir.constant(0 : i32) : i32\n"
                   "llvm.switch %choice : i32, ^merge(%zero : !llvm.ptr) "
                   "[0: ^merge(%q7 : !llvm.ptr), 1: ^merge(%r9 : !llvm.ptr)]\n"
                   "^merge(%selected: !llvm.ptr):\n"
                   "llvm.call @__quantum__qis__cnot__body(%selected, "
                   "%selected) : "
                   "(!llvm.ptr, !llvm.ptr) -> ()",
               .qubits = "10",
               .results = "0",
           },
       }) {
    SCOPED_TRACE(testCase.instruction.str());
    const std::string ir = R"mlir(module {
      llvm.func @__quantum__qis__mz__body(!llvm.ptr, !llvm.ptr)
      llvm.func @__quantum__qis__cnot__body(!llvm.ptr, !llvm.ptr)
      llvm.func @__quantum__rt__read_result(!llvm.ptr) -> i1
      llvm.func @__quantum__rt__write_result(i1, !llvm.ptr)
      llvm.func @__quantum__rt__result_record_output(!llvm.ptr, !llvm.ptr)
      llvm.func @helper(%q: !llvm.ptr, %r: !llvm.ptr) {
        llvm.call @__quantum__qis__mz__body(%q, %r) : (!llvm.ptr, !llvm.ptr) -> ()
        llvm.return
      }
      llvm.func @supply() -> !llvm.ptr {
        %seven = llvm.mlir.constant(7 : i64) : i64
        %qubit = llvm.inttoptr %seven : i64 to !llvm.ptr
        llvm.return %qubit : !llvm.ptr
      }
      llvm.func @main(%q: !llvm.ptr, %r: !llvm.ptr)
          attributes {passthrough = ["entry_point"]} {
        %seven = llvm.mlir.constant(7 : i64) : i64
        %nine = llvm.mlir.constant(9 : i64) : i64
        %zero = llvm.mlir.zero : !llvm.ptr
        %q7 = llvm.inttoptr %seven : i64 to !llvm.ptr
        %r9 = llvm.inttoptr %nine : i64 to !llvm.ptr
    )mlir" + testCase.instruction.str() +
                           R"mlir(
        llvm.return
      }
    })mlir";
    auto moduleOp = parseSourceString<ModuleOp>(ir, context.get());
    ASSERT_TRUE(moduleOp);
    ASSERT_TRUE(succeeded(attachQIRMetadata(*moduleOp, QIRProfile::Adaptive)));
    EXPECT_TRUE(succeeded(verify(*moduleOp)));
    OpBuilder builder(context.get());
    const auto attributes = getMainFunction(*moduleOp).getPassthroughAttr();
    EXPECT_TRUE(llvm::is_contained(
        attributes,
        builder.getStrArrayAttr({"required_num_qubits", testCase.qubits})));
    EXPECT_TRUE(llvm::is_contained(
        attributes,
        builder.getStrArrayAttr({"required_num_results", testCase.results})));
  }
}

TEST_F(QIRTest, MetadataClassifiesLoopDependenciesAcrossFunctions) {
  for (const auto& [condition, expected] : {
           std::pair{
               StringRef("%condition = llvm.icmp \"slt\" %next, %ten : i64"),
               1},
           std::pair{
               StringRef(
                   "%condition = llvm.call @__quantum__rt__read_result(%zero) "
                   ": (!llvm.ptr) -> i1"),
               2},
           std::pair{
               StringRef("%bit = llvm.call @__quantum__rt__read_result(%zero) "
                         ": (!llvm.ptr) -> i1\n"
                         "%wide = llvm.zext %bit : i1 to i64\n"
                         "%condition = llvm.icmp \"eq\" %wide, %ten : i64"),
               2},
           std::pair{StringRef("%condition = llvm.call @unknown() : () -> i1"),
                     3},
           std::pair{
               StringRef("%bit = llvm.call @__quantum__rt__read_result(%zero) "
                         ": (!llvm.ptr) -> i1\n"
                         "%selector = llvm.zext %bit : i1 to i32\n"
                         "llvm.switch %selector : i32, ^count [1: ^exit]\n"
                         "^count:\n"
                         "%condition = llvm.icmp \"slt\" %next, %ten : i64"),
               2},
           std::pair{
               StringRef("%bit = llvm.call @__quantum__rt__read_result(%zero) "
                         ": (!llvm.ptr) -> i1\n"
                         "llvm.cond_br %bit, ^header(%next : i64), ^check\n"
                         "^check:\n"
                         "%condition = llvm.icmp \"slt\" %next, %ten : i64"),
               2},
           std::pair{
               StringRef(
                   "llvm.br ^inner(%start : i64)\n"
                   "^inner(%j: i64):\n"
                   "%inner_next = llvm.add %j, %one : i64\n"
                   "%again = llvm.call @__quantum__rt__read_result(%zero) "
                   ": (!llvm.ptr) -> i1\n"
                   "llvm.cond_br %again, ^inner(%inner_next : i64), "
                   "^after_inner\n"
                   "^after_inner:\n"
                   "%condition = llvm.icmp \"slt\" %next, %ten : i64"),
               3},
           std::pair{StringRef(R"mlir(
                 %choose = llvm.mlir.constant(true) : i1
                 llvm.cond_br %choose, ^left(%next : i64), ^right(%next : i64)
               ^left(%local: i64):
                 %incremented = llvm.add %local, %one : i64
                 llvm.br ^right(%incremented : i64)
               ^right(%counter: i64):
                 %repeat = llvm.icmp "slt" %counter, %ten : i64
                 llvm.cond_br %repeat, ^left(%counter : i64), ^after_cycle
               ^after_cycle:
                 %condition = llvm.icmp "slt" %next, %ten : i64
               )mlir"),
                     3},
       }) {
    SCOPED_TRACE(condition.str());
    const std::string ir = R"mlir(module {
      llvm.func @__quantum__rt__read_result(!llvm.ptr) -> i1
      llvm.func @unknown() -> i1
      llvm.func @loop(%ten: i64) {
        %zero = llvm.mlir.zero : !llvm.ptr
        %start = llvm.mlir.constant(0 : i64) : i64
        %one = llvm.mlir.constant(1 : i64) : i64
        llvm.br ^header(%start : i64)
      ^header(%i: i64):
        llvm.br ^latch
      ^latch:
        %next = llvm.add %i, %one : i64
    )mlir" + condition.str() +
                           R"mlir(
        llvm.cond_br %condition, ^header(%next : i64), ^exit
      ^exit:
        llvm.return
      }
      llvm.func @main() attributes {passthrough = ["entry_point"]} {
        %ten = llvm.mlir.constant(10 : i64) : i64
        llvm.call @loop(%ten) : (i64) -> ()
        llvm.return
      }
    })mlir";
    auto moduleOp = parseSourceString<ModuleOp>(ir, context.get());
    ASSERT_TRUE(moduleOp);
    ASSERT_TRUE(succeeded(attachQIRMetadata(*moduleOp, QIRProfile::Adaptive)));
    EXPECT_TRUE(succeeded(verify(*moduleOp)));
    const auto flag = findModuleFlag(*moduleOp, "backwards_branching");
    ASSERT_TRUE(flag);
    EXPECT_EQ(cast<IntegerAttr>(flag.getValue()).getInt(), expected);
  }
}

TEST_F(QIRTest, MetadataRejectsUnrepresentableStaticResourceCapacity) {
  auto moduleOp = parseSourceString<ModuleOp>(R"mlir(module {
    llvm.func @__quantum__qis__x__body(!llvm.ptr)
    llvm.func @main() attributes {passthrough = ["entry_point"]} {
      %index = llvm.mlir.constant(-1 : i64) : i64
      %qubit = llvm.inttoptr %index : i64 to !llvm.ptr
      llvm.call @__quantum__qis__x__body(%qubit) : (!llvm.ptr) -> ()
      llvm.return
    }
  })mlir",
                                              context.get());
  ASSERT_TRUE(moduleOp);
  OwningOpRef<ModuleOp> before = moduleOp->clone();

  EXPECT_TRUE(failed(attachQIRMetadata(moduleOp.get())));
  EXPECT_TRUE(OperationEquivalence::isEquivalentTo(
      moduleOp.get(), before->getOperation(),
      OperationEquivalence::Flags::None));
}

TEST_F(QIRTest, MetadataIncludesStaticQubitsLoadedFromRegisters) {
  auto moduleOp = parseSourceString<ModuleOp>(R"mlir(module {
    llvm.func @__quantum__qis__x__body(!llvm.ptr)
    llvm.func @main(%index: i64) attributes {passthrough = ["entry_point"]} {
      %two = llvm.mlir.constant(2 : i64) : i64
      %seven = llvm.mlir.constant(7 : i64) : i64
      %other_id = llvm.mlir.constant(99 : i64) : i64
      %zero = llvm.mlir.zero : !llvm.ptr
      %qubit = llvm.inttoptr %seven : i64 to !llvm.ptr
      %other = llvm.inttoptr %other_id : i64 to !llvm.ptr
      %qubits = llvm.alloca %two x !llvm.ptr : (i64) -> !llvm.ptr
      %unrelated = llvm.alloca %two x !llvm.ptr : (i64) -> !llvm.ptr
      llvm.store %zero, %qubits {qir.qubit_store} : !llvm.ptr, !llvm.ptr
      %second = llvm.getelementptr %qubits[1] : (!llvm.ptr) -> !llvm.ptr, !llvm.ptr
      llvm.store %qubit, %second {qir.qubit_store} : !llvm.ptr, !llvm.ptr
      llvm.store %other, %unrelated : !llvm.ptr, !llvm.ptr
      %slot = llvm.getelementptr %qubits[%index] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      %selected = llvm.load %slot : !llvm.ptr -> !llvm.ptr
      llvm.call @__quantum__qis__x__body(%selected) : (!llvm.ptr) -> ()
      llvm.return
    }
  })mlir",
                                              context.get());
  ASSERT_TRUE(moduleOp);
  ASSERT_TRUE(
      succeeded(attachQIRMetadata(moduleOp.get(), QIRProfile::Adaptive)));
  auto main = getMainFunction(moduleOp.get());
  OpBuilder builder(context.get());
  EXPECT_TRUE(llvm::is_contained(
      main.getPassthroughAttr(),
      builder.getStrArrayAttr({"required_num_qubits", "8"})));
  const auto arrays = findModuleFlag(*moduleOp, "arrays");
  ASSERT_TRUE(arrays);
  EXPECT_EQ(cast<IntegerAttr>(arrays.getValue()).getInt(), 1);
  const auto dynamic = findModuleFlag(*moduleOp, "dynamic_qubit_management");
  ASSERT_TRUE(dynamic);
  EXPECT_EQ(cast<IntegerAttr>(dynamic.getValue()).getInt(), 0);
}

TEST_F(QIRTest, SelectsControlledSpecializationsByArity) {
  auto moduleOp = parseSourceString<ModuleOp>(R"mlir(module {
    llvm.func @main(%c0: !llvm.ptr, %c1: !llvm.ptr, %c2: !llvm.ptr,
                    %target: !llvm.ptr)
        attributes {passthrough = ["entry_point"]} {
      llvm.return
    }
  })mlir",
                                              context.get());
  ASSERT_TRUE(moduleOp);
  auto main = moduleOp->lookupSymbol<LLVM::LLVMFuncOp>("main");
  auto arguments = main.getArguments();
  auto* terminator = main.front().getTerminator();
  OpBuilder builder(terminator);
  const auto location = builder.getUnknownLoc();
  Value angle = LLVM::ConstantOp::create(builder, location,
                                         builder.getF64FloatAttr(0.25));
  for (size_t numControls = 1; numControls <= 3; ++numControls) {
    emitQISCall(builder, terminator, location, angle,
                arguments.take_front(numControls), arguments.back(),
                getFnNameRX(numControls));
  }
  ASSERT_TRUE(succeeded(verify(*moduleOp)));
  EXPECT_TRUE(moduleOp->lookupSymbol<LLVM::LLVMFuncOp>(QIR_CRX));
  EXPECT_TRUE(moduleOp->lookupSymbol<LLVM::LLVMFuncOp>(QIR_CCRX));
  auto controlledRx = moduleOp->lookupSymbol<LLVM::LLVMFuncOp>(QIR_RX_CTL);
  ASSERT_TRUE(controlledRx);
  const auto argumentTypes = controlledRx.getFunctionType().getParams();
  ASSERT_EQ(argumentTypes.size(), 2U);
  EXPECT_EQ(argumentTypes[0], LLVM::LLVMPointerType::get(context.get()));
  EXPECT_EQ(argumentTypes[1], LLVM::LLVMPointerType::get(context.get()));
  EXPECT_TRUE(moduleOp->lookupSymbol<LLVM::LLVMFuncOp>(QIR_ARRAY_CREATE));
  EXPECT_TRUE(moduleOp->lookupSymbol<LLVM::LLVMFuncOp>(QIR_TUPLE_CREATE));
  EXPECT_STREQ(QIR_R, "__quantum__qis__prx__body");
}

TEST_F(QIRTest, UsesTranslationCompatibleModuleFlagWidths) {
  const auto build = [&](const QIRProfile profile) {
    auto moduleOp = parseSourceString<ModuleOp>(R"mlir(module {
      llvm.func @main() -> i64 attributes {passthrough = ["entry_point"]} {
        %zero = llvm.mlir.constant(0 : i64) : i64
        llvm.return %zero : i64
      }
    })mlir",
                                                context.get());
    EXPECT_TRUE(moduleOp && succeeded(attachQIRMetadata(*moduleOp, profile)));
    return moduleOp;
  };
  auto base = build(QIRProfile::Base);
  ASSERT_TRUE(base);
  const auto baseDynamicQubits =
      findModuleFlag(base.get(), "dynamic_qubit_management");
  ASSERT_TRUE(baseDynamicQubits);
  const auto baseDynamicQubitsValue =
      dyn_cast<IntegerAttr>(baseDynamicQubits.getValue());
  ASSERT_TRUE(baseDynamicQubitsValue);
  EXPECT_EQ(baseDynamicQubitsValue.getType(),
            IntegerType::get(context.get(), 32));
  EXPECT_FALSE(findModuleFlag(base.get(), "backwards_branching"));

  auto adaptive = build(QIRProfile::Adaptive);
  ASSERT_TRUE(adaptive);
  const auto backwardsBranching =
      findModuleFlag(adaptive.get(), "backwards_branching");
  ASSERT_TRUE(backwardsBranching);
  const auto backwardsBranchingValue =
      dyn_cast<IntegerAttr>(backwardsBranching.getValue());
  ASSERT_TRUE(backwardsBranchingValue);
  EXPECT_EQ(backwardsBranchingValue.getType(),
            IntegerType::get(context.get(), 32));
  const auto arrays = findModuleFlag(adaptive.get(), "arrays");
  EXPECT_FALSE(arrays);
  EXPECT_EQ(cast<IntegerAttr>(
                findModuleFlag(adaptive.get(), "qir_minor_version").getValue())
                .getInt(),
            0);
}

TEST_F(QIRTest, ResourceRuntimeCallsRequireQIR21) {
  for (const auto* name : {
           QIR_QUBIT_RELEASE,
           QIR_RESULT_RELEASE,
           QIR_QUBIT_ARRAY_RELEASE,
           QIR_RESULT_ARRAY_RELEASE,
           QIR_RESULT_ARRAY_RECORD_OUTPUT,
       }) {
    SCOPED_TRACE(name);
    const auto array = StringRef(name).contains("array");
    const auto output = StringRef(name).ends_with("record_output");
    const auto* signature = output  ? "(i64, !llvm.ptr, !llvm.ptr)"
                            : array ? "(i64, !llvm.ptr)"
                                    : "(!llvm.ptr)";
    const auto* operands = output  ? "(%zero, %pointer, %pointer)"
                           : array ? "(%zero, %pointer)"
                                   : "(%pointer)";
    auto moduleOp =
        parseSourceString<ModuleOp>(llvm::formatv(R"mlir(module {{
          llvm.func @{0}{1}
          llvm.func @helper(%pointer: !llvm.ptr) -> i64 {{
            %zero = llvm.mlir.constant(0 : i64) : i64
            llvm.call @{0}{2} : {1} -> ()
            llvm.return %zero : i64
          }
          llvm.func @main() -> i64 attributes {{passthrough = ["entry_point"]} {{
            %zero = llvm.mlir.constant(0 : i64) : i64
            llvm.return %zero : i64
          }
        })mlir",
                                                  name, signature, operands)
                                        .str(),
                                    context.get());
    ASSERT_TRUE(moduleOp);
    ASSERT_TRUE(succeeded(attachQIRMetadata(*moduleOp, QIRProfile::Adaptive)));
    EXPECT_EQ(cast<IntegerAttr>(
                  findModuleFlag(*moduleOp, "qir_minor_version").getValue())
                  .getInt(),
              1);
    EXPECT_EQ(static_cast<bool>(findModuleFlag(*moduleOp, "arrays")), array);
  }
}

TEST_F(QIRTest, ClassicalStorageRequiresArrayAndElementCapabilities) {
  auto moduleOp = parseSourceString<ModuleOp>(R"mlir(module {
    llvm.func @__quantum__qis__mz__body(!llvm.ptr, !llvm.ptr)
    llvm.func @__quantum__rt__read_result(!llvm.ptr) -> i1
    llvm.func @main() -> i64 attributes {passthrough = ["entry_point"]} {
      %two = llvm.mlir.constant(2 : i64) : i64
      %memory = llvm.alloca %two x f64 : (i64) -> !llvm.ptr
      %resource = llvm.mlir.zero : !llvm.ptr
      llvm.call @__quantum__qis__mz__body(%resource, %resource) : (!llvm.ptr, !llvm.ptr) -> ()
      %bit = llvm.call @__quantum__rt__read_result(%resource) : (!llvm.ptr) -> i1
      %index = llvm.zext %bit : i1 to i64
      %element = llvm.getelementptr %memory[%index] : (!llvm.ptr, i64) -> !llvm.ptr, f64
      %value = llvm.mlir.constant(1.0 : f64) : f64
      llvm.store %value, %element : f64, !llvm.ptr
      %zero = llvm.mlir.constant(0 : i64) : i64
      llvm.return %zero : i64
    }
  })mlir",
                                              context.get());
  ASSERT_TRUE(moduleOp);
  ASSERT_TRUE(succeeded(attachQIRMetadata(*moduleOp, QIRProfile::Adaptive)));
  const auto arrays = findModuleFlag(*moduleOp, "arrays");
  ASSERT_TRUE(arrays);
  EXPECT_EQ(cast<IntegerAttr>(arrays.getValue()).getInt(), 1);
  const auto floating = findModuleFlag(*moduleOp, "float_computations");
  ASSERT_TRUE(floating);
  EXPECT_EQ(floating.getValue(),
            Builder(context.get()).getStrArrayAttr({"double"}));
  const auto loops = findModuleFlag(*moduleOp, "backwards_branching");
  ASSERT_TRUE(loops);
  EXPECT_EQ(cast<IntegerAttr>(loops.getValue()).getInt(), 0);
}

TEST_F(QIRTest, OutputLabelPointerDoesNotRequireArrays) {
  auto moduleOp = parseSourceString<ModuleOp>(R"mlir(module {
    llvm.mlir.global internal constant @labels("xresult\00")
    llvm.func @__quantum__rt__result_record_output(!llvm.ptr, !llvm.ptr)
    llvm.func @main() -> i64 attributes {passthrough = ["entry_point"]} {
      %labels = llvm.mlir.addressof @labels : !llvm.ptr
      %label = llvm.getelementptr inbounds %labels[0, 1] : (!llvm.ptr) -> !llvm.ptr, !llvm.array<8 x i8>
      %result = llvm.mlir.zero : !llvm.ptr
      llvm.call @__quantum__rt__result_record_output(%result, %label) : (!llvm.ptr, !llvm.ptr) -> ()
      %zero = llvm.mlir.constant(0 : i64) : i64
      llvm.return %zero : i64
    }
  })mlir",
                                              context.get());
  ASSERT_TRUE(moduleOp);
  ASSERT_TRUE(succeeded(attachQIRMetadata(*moduleOp, QIRProfile::Adaptive)));
  const auto arrays = findModuleFlag(*moduleOp, "arrays");
  EXPECT_FALSE(arrays);
  EXPECT_EQ(cast<IntegerAttr>(
                findModuleFlag(*moduleOp, "qir_minor_version").getValue())
                .getInt(),
            0);
}

TEST_F(QIRTest, IntegerOutputUsesComputationWidths) {
  auto moduleOp = parseSourceString<ModuleOp>(R"mlir(module {
    llvm.mlir.global internal constant @label("n\00")
    llvm.func @__quantum__rt__int_record_output(i64, !llvm.ptr)
    llvm.func @main() -> i64 attributes {passthrough = ["entry_point"]} {
      %label = llvm.mlir.addressof @label : !llvm.ptr
      %one = llvm.mlir.constant(1 : i32) : i32
      %sum = llvm.add %one, %one : i32
      %output = llvm.sext %sum : i32 to i64
      %zero = llvm.mlir.constant(0 : i64) : i64
      llvm.call @__quantum__rt__int_record_output(%output, %label) : (i64, !llvm.ptr) -> ()
      llvm.call @__quantum__rt__int_record_output(%zero, %label) : (i64, !llvm.ptr) -> ()
      llvm.return %zero : i64
    }
  })mlir",
                                              context.get());
  ASSERT_TRUE(moduleOp);
  ASSERT_TRUE(succeeded(attachQIRMetadata(*moduleOp, QIRProfile::Adaptive)));
  const auto flag = findModuleFlag(*moduleOp, "int_computations");
  ASSERT_TRUE(flag);
  EXPECT_EQ(flag.getValue(), Builder(context.get()).getStrArrayAttr({"i32"}));
}

TEST_F(QIRTest, DerivesAdaptiveClassicalCapabilities) {
  OpBuilder builder(context.get());
  const auto location = builder.getUnknownLoc();
  OwningOpRef moduleOp = ModuleOp::create(location);
  builder.setInsertionPointToStart(moduleOp->getBody());

  const auto mainType = LLVM::LLVMFunctionType::get(builder.getI64Type(), {});
  auto main = LLVM::LLVMFuncOp::create(builder, location, "main", mainType);
  main->setAttr("passthrough", builder.getStrArrayAttr({"entry_point"}));
  auto* mainBlock = main.addEntryBlock(builder);
  builder.setInsertionPointToEnd(mainBlock);
  Value exitCode =
      LLVM::ConstantOp::create(builder, location, builder.getI64IntegerAttr(0))
          .getResult();
  LLVM::ReturnOp::create(builder, location, exitCode);

  builder.setInsertionPointToEnd(moduleOp->getBody());
  const auto helperType = LLVM::LLVMFunctionType::get(
      builder.getF64Type(), {builder.getI8Type(), builder.getF32Type()});
  auto helper =
      LLVM::LLVMFuncOp::create(builder, location, "helper", helperType);
  auto* helperEntry = helper.addEntryBlock(builder);
  auto* defaultBlock = helper.addBlock();
  auto* caseBlock = helper.addBlock();
  builder.setInsertionPointToEnd(helperEntry);
  Value left =
      LLVM::ConstantOp::create(builder, location, builder.getI32IntegerAttr(1))
          .getResult();
  Value right =
      LLVM::ConstantOp::create(builder, location, builder.getI32IntegerAttr(2))
          .getResult();
  std::ignore = LLVM::ICmpOp::create(builder, location,
                                     LLVM::ICmpPredicate::slt, left, right);
  Value floating =
      LLVM::FPExtOp::create(builder, location, builder.getF64Type(),
                            helperEntry->getArgument(1))
          .getResult();
  Value doubled =
      LLVM::FAddOp::create(builder, location, floating, floating).getResult();
  const std::array<APInt, 1> caseValues{APInt(8, 0)};
  const std::array<Block*, 1> caseDestinations{caseBlock};
  const std::array<ValueRange, 1> caseOperands{ValueRange{}};
  LLVM::SwitchOp::create(builder, location, helperEntry->getArgument(0),
                         defaultBlock, ValueRange{}, caseValues,
                         BlockRange(caseDestinations), caseOperands);
  builder.setInsertionPointToEnd(defaultBlock);
  LLVM::ReturnOp::create(builder, location, doubled);
  builder.setInsertionPointToEnd(caseBlock);
  LLVM::ReturnOp::create(builder, location, doubled);

  ASSERT_TRUE(attachQIRMetadata(*moduleOp, QIRProfile::Adaptive).succeeded());
  const auto integerFlag = findModuleFlag(*moduleOp, "int_computations");
  ASSERT_TRUE(integerFlag);
  EXPECT_EQ(integerFlag.getBehavior(), LLVM::ModFlagBehavior::Append);
  const auto integerTypes = cast<ArrayAttr>(integerFlag.getValue());
  ASSERT_TRUE(integerTypes);
  ASSERT_EQ(integerTypes.size(), 2U);
  EXPECT_EQ(cast<StringAttr>(integerTypes[0]).getValue(), "i32");
  EXPECT_EQ(cast<StringAttr>(integerTypes[1]).getValue(), "i8");
  const auto floatingFlag = findModuleFlag(*moduleOp, "float_computations");
  ASSERT_TRUE(floatingFlag);
  EXPECT_EQ(floatingFlag.getBehavior(), LLVM::ModFlagBehavior::Append);
  const auto floatingTypes = cast<ArrayAttr>(floatingFlag.getValue());
  ASSERT_TRUE(floatingTypes);
  ASSERT_EQ(floatingTypes.size(), 2U);
  EXPECT_EQ(cast<StringAttr>(floatingTypes[0]).getValue(), "double");
  EXPECT_EQ(cast<StringAttr>(floatingTypes[1]).getValue(), "float");

  for (const auto* const flag : {
           "ir_functions",
           "multiple_target_branching",
           "multiple_return_points",
       }) {
    const auto moduleFlag = findModuleFlag(*moduleOp, flag);
    ASSERT_TRUE(moduleFlag) << flag;
    EXPECT_EQ(moduleFlag.getValue(), builder.getI32IntegerAttr(1)) << flag;
  }

  ASSERT_TRUE(attachQIRMetadata(*moduleOp).succeeded());
  EXPECT_FALSE(findModuleFlag(*moduleOp, "int_computations"));
  EXPECT_FALSE(findModuleFlag(*moduleOp, "float_computations"));
  EXPECT_FALSE(findModuleFlag(*moduleOp, "ir_functions"));
  EXPECT_FALSE(findModuleFlag(*moduleOp, "multiple_target_branching"));
  EXPECT_FALSE(findModuleFlag(*moduleOp, "multiple_return_points"));
}

TEST(QIRModuleFlagsTest, RecordsAdaptiveClassicalCapabilities) {
  MLIRContext mlirContext;
  mlirContext.loadDialect<LLVM::LLVMDialect>();
  registerBuiltinDialectTranslation(mlirContext);
  registerLLVMDialectTranslation(mlirContext);
  auto sourceModule = parseSourceString<ModuleOp>(R"mlir(
    module {
      llvm.module_flags [
        #llvm.mlir.module_flag<append, "int_computations", ["i8"]>,
        #llvm.mlir.module_flag<append, "float_computations", ["double"]>,
        #llvm.mlir.module_flag<error, "ir_functions", 1 : i32>,
        #llvm.mlir.module_flag<error, "multiple_target_branching", 1 : i32>,
        #llvm.mlir.module_flag<error, "multiple_return_points", 1 : i32>
      ]
    }
  )mlir",
                                                  &mlirContext);
  ASSERT_TRUE(sourceModule);
  llvm::LLVMContext llvmContext;
  auto translated = translateModuleToLLVMIR(*sourceModule, llvmContext);
  ASSERT_NE(translated, nullptr);
  auto& moduleOp = *translated;
  normalizeQIRModuleFlags(moduleOp);

  const auto* integerTypes =
      llvm::dyn_cast<llvm::MDNode>(moduleOp.getModuleFlag("int_computations"));
  ASSERT_NE(integerTypes, nullptr);
  ASSERT_EQ(integerTypes->getNumOperands(), 1U);
  EXPECT_EQ(
      llvm::cast<llvm::MDString>(integerTypes->getOperand(0))->getString(),
      "i8");
  const auto* floatingTypes = llvm::dyn_cast<llvm::MDNode>(
      moduleOp.getModuleFlag("float_computations"));
  ASSERT_NE(floatingTypes, nullptr);
  ASSERT_EQ(floatingTypes->getNumOperands(), 1U);
  EXPECT_EQ(
      llvm::cast<llvm::MDString>(floatingTypes->getOperand(0))->getString(),
      "double");
  for (const auto* const flag : {
           "ir_functions",
           "multiple_target_branching",
           "multiple_return_points",
       }) {
    const auto* metadata =
        llvm::dyn_cast<llvm::ConstantAsMetadata>(moduleOp.getModuleFlag(flag));
    ASSERT_NE(metadata, nullptr) << flag;
    const auto* value = llvm::dyn_cast<llvm::ConstantInt>(metadata->getValue());
    ASSERT_NE(value, nullptr) << flag;
    EXPECT_EQ(value->getBitWidth(), 1U) << flag;
    EXPECT_TRUE(value->isOne()) << flag;
  }
}
