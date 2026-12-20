/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "mqt/Target/QIR/TranslateQIRToQC.h"

#include "mqt/Dialect/QC/Builder/QCProgramBuilder.h"
#include "mqt/Dialect/QC/Translation/StandardGate.h"
#include "mqt/Dialect/QIR/QIRDefinitions.h"
#include "mqt/Dialect/QIR/Utils/QIRNames.h"

#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/Location.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/IR/Value.h"
#include "mlir/Support/LLVM.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/ADT/StringSwitch.h"
#include "llvm/ADT/Twine.h"
#include "llvm/IR/BasicBlock.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/DerivedTypes.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/GlobalVariable.h"
#include "llvm/IR/Instruction.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/Metadata.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/Value.h"
#include "llvm/IRReader/IRReader.h"
#include "llvm/Support/LogicalResult.h"
#include "llvm/Support/SourceMgr.h"
#include "llvm/Support/raw_ostream.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <tuple>
#include <utility>

namespace mlir {

namespace {
struct QISGate {
  qc::StandardGate gate;
  /// Number of leading control arguments of a direct call.
  unsigned controls = 0;
  /// Whether a runtime array packs the controls.
  bool packed = false;
};
} // namespace

/// Map a QIS symbol to its gate using the names that QIR export emits.
static std::optional<QISGate> lookupQISGate(StringRef name) {
  using Gate = qc::StandardGate;
  return llvm::StringSwitch<std::optional<QISGate>>(name)
#define MQT_GATE(KEY, NAME, GETTER, ...)                                       \
  .Case(qir::QIR_##GETTER, QISGate{.gate = Gate::KEY})                         \
      .Case(qir::QIR_C##GETTER, QISGate{.gate = Gate::KEY, .controls = 1})     \
      .Case(qir::QIR_CC##GETTER, QISGate{.gate = Gate::KEY, .controls = 2})    \
      .Case(qir::QIR_##GETTER##_CTL,                                           \
            QISGate{.gate = Gate::KEY, .packed = true})
#include "mqt/Conversion/GateTable.def"
      .Case(qir::QIR_CNOT, QISGate{.gate = Gate::X, .controls = 1})
      .Case(qir::QIR_GPHASE, QISGate{.gate = Gate::GPhase})
      .Default(std::nullopt);
}

/// Return the ID of a static qubit or result: `null` or `inttoptr (i64 N)`
/// with N below 2^63.
static std::optional<uint64_t> staticID(const llvm::Value* value) {
  if (value == nullptr) {
    return std::nullopt;
  }
  if (isa<llvm::ConstantPointerNull>(value)) {
    return 0;
  }
  const auto* cast = dyn_cast<llvm::ConstantExpr>(value);
  const auto* id =
      cast != nullptr && cast->getOpcode() == llvm::Instruction::IntToPtr
          ? dyn_cast<llvm::ConstantInt>(cast->getOperand(0))
          : nullptr;
  return id != nullptr && id->getValue().isIntN(63)
             ? std::optional(id->getZExtValue())
             : std::nullopt;
}

/// Return an output label, or an empty name for `null` and other pointers.
static StringRef outputLabel(const llvm::Value* value) {
  const auto* global =
      dyn_cast<llvm::GlobalVariable>(value->stripPointerCasts());
  const auto* data =
      global != nullptr && global->hasInitializer()
          ? dyn_cast<llvm::ConstantDataSequential>(global->getInitializer())
          : nullptr;
  return data != nullptr && data->isCString() ? data->getAsCString()
                                              : StringRef{};
}

/// Return a constant that fits a non-negative `int32_t`.
static std::optional<int64_t> constantSize(const llvm::Value* value) {
  const auto* size = dyn_cast<llvm::ConstantInt>(value);
  return size != nullptr && size->getValue().isSignedIntN(32) &&
                 !size->isNegative()
             ? std::optional(size->getSExtValue())
             : std::nullopt;
}

namespace {
class QIRImporter {
public:
  explicit QIRImporter(MLIRContext* context)
      : context_(context), builder_(context) {}

  FailureOr<OwningOpRef<ModuleOp>> run(const llvm::Function& entry) {
    if (entry.getFnAttribute("required_num_qubits")
            .getValueAsString()
            .getAsInteger(10, numQubits_) ||
        numQubits_ > std::numeric_limits<int32_t>::max()) {
      return error("QIR entry point requires a 'required_num_qubits' count "
                   "below 2^31");
    }
    // Follow the unconditional branches that connect Base Profile blocks.
    SmallVector<const llvm::Instruction*> instructions;
    llvm::SmallPtrSet<const llvm::BasicBlock*, 4> visited;
    for (const auto* block = &entry.getEntryBlock(); block != nullptr;
         block = block->getSingleSuccessor()) {
      if (!visited.insert(block).second) {
        return error("QIR loops are unsupported");
      }
      for (const auto& instruction : *block) {
        if (!isa<llvm::UncondBrInst, llvm::ReturnInst>(instruction)) {
          instructions.push_back(&instruction);
        }
      }
    }
    // Output records name the registers that measurements write, so allocate
    // the registers first.
    for (const auto* instruction : instructions) {
      if (const auto* call = directCall(*instruction);
          call != nullptr && failed(recordOutput(*call))) {
        return failure();
      }
    }
    if (pendingElements_ != 0) {
      return error("QIR output array has fewer Result records than elements");
    }
    for (const auto* instruction : instructions) {
      if (failed(translate(*instruction))) {
        return failure();
      }
    }
    return builder_.finalize(registers_);
  }

private:
  struct Bit {
    Value reg;
    int64_t index = 0;
  };

  /// A runtime array or tuple that packs the operands of a controlled gate.
  struct Aggregate {
    SmallVector<const llvm::Value*, 4> fields;
    bool array = false;
  };

  struct Field {
    const llvm::Value* aggregate = nullptr;
    uint64_t index = 0;
  };

  InFlightDiagnostic error(const Twine& message) {
    return emitError(UnknownLoc::get(context_), message);
  }

  static const llvm::CallInst*
  directCall(const llvm::Instruction& instruction) {
    const auto* call = dyn_cast<llvm::CallInst>(&instruction);
    return call != nullptr && call->getCalledFunction() != nullptr ? call
                                                                   : nullptr;
  }

  static bool isCall(const llvm::CallInst& call, StringRef name,
                     unsigned numArgs) {
    return call.getCalledFunction()->getName() == name &&
           call.arg_size() == numArgs;
  }

  Value allocRegister(int64_t size, const llvm::Value* label) {
    // Repeated labels are valid QIR, but register names are unique.
    auto name = outputLabel(label).str();
    for (size_t suffix = 0; !name.empty() && !labels_.insert(name).second;) {
      name = (outputLabel(label) + "_" + Twine(++suffix)).str();
    }
    registerSize_ = pendingElements_ = size;
    return registers_.emplace_back(
        builder_.allocClassicalBitRegister(size, name));
  }

  LogicalResult recordOutput(const llvm::CallInst& call) {
    // A tuple header only groups the records that follow it.
    const bool array = isCall(call, qir::QIR_ARRAY_RECORD_OUTPUT, 2);
    if (array || isCall(call, qir::QIR_TUPLE_RECORD_OUTPUT, 2)) {
      const auto size = constantSize(call.getArgOperand(0));
      if (pendingElements_ != 0 || !size) {
        return error("QIR output containers require a constant size and "
                     "cannot nest inside an array");
      }
      if (array && *size != 0) {
        allocRegister(*size, call.getArgOperand(1));
      }
      return success();
    }
    if (!isCall(call, qir::QIR_RECORD_OUTPUT, 2)) {
      return success();
    }
    // A Result outside an array becomes a one-bit register with its label.
    if (pendingElements_ == 0) {
      allocRegister(1, call.getArgOperand(1));
    }
    const auto result = staticID(call.getArgOperand(0));
    if (!result) {
      return error("QIR output requires static Results");
    }
    bits_[*result].push_back({
        .reg = registers_.back(),
        .index = registerSize_ - pendingElements_--,
    });
    return success();
  }

  FailureOr<Value> qubit(const llvm::Value* value) {
    const auto id = staticID(value);
    if (!id || *id >= numQubits_) {
      return error("QIR qubits must be static references below "
                   "'required_num_qubits'");
    }
    return qubit(*id);
  }

  /// Load program qubit @p id, which is below `required_num_qubits`.
  Value qubit(uint64_t id) {
    if (!qubits_) {
      qubits_ = builder_.allocQubitRegisterStorage(
          static_cast<int64_t>(numQubits_), "q");
    }
    auto& loaded = loaded_[id];
    if (!loaded) {
      loaded = builder_.loadQubit(
          qubits_, builder_.indexConstant(static_cast<int64_t>(id)));
    }
    return loaded;
  }

  LogicalResult measure(const llvm::CallInst& call) {
    auto measured = qubit(call.getArgOperand(0));
    if (failed(measured)) {
      return failure();
    }
    const auto result = staticID(call.getArgOperand(1));
    if (!result) {
      return error("QIR measurements require a static Result");
    }
    auto bit = builder_.measure(*measured);
    for (const auto& output : bits_.lookup(*result)) {
      builder_.storeClassicalBit(bit, output.reg, output.index);
    }
    return success();
  }

  LogicalResult translate(const llvm::Instruction& instruction) {
    if (const auto* call = directCall(instruction)) {
      return translate(*call);
    }
    // A store writes one array element or tuple field. Optimized programs
    // address the first tuple field through the tuple itself.
    if (const auto* store = dyn_cast<llvm::StoreInst>(&instruction)) {
      auto field = fields_.lookup(store->getPointerOperand());
      if (const auto tuple = aggregates_.find(store->getPointerOperand());
          tuple != aggregates_.end() && !tuple->second.array) {
        field.aggregate = tuple->first;
        tuple->second.fields.resize(
            std::max<size_t>(tuple->second.fields.size(), 1));
      }
      if (field.aggregate != nullptr) {
        aggregates_[field.aggregate].fields[field.index] =
            store->getValueOperand();
        return success();
      }
    } else if (const auto* address =
                   dyn_cast<llvm::GetElementPtrInst>(&instruction)) {
      const auto tuple = aggregates_.find(address->getPointerOperand());
      const auto* type =
          dyn_cast<llvm::StructType>(address->getSourceElementType());
      const auto index = address->getNumIndices() == 2
                             ? constantSize(address->getOperand(2))
                             : std::nullopt;
      if (tuple != aggregates_.end() && !tuple->second.array &&
          type != nullptr && index &&
          std::cmp_less(*index, type->getNumElements()) &&
          constantSize(address->getOperand(1)) == 0) {
        tuple->second.fields.resize(std::max<size_t>(
            tuple->second.fields.size(), type->getNumElements()));
        fields_[address] = {
            .aggregate = tuple->first,
            .index = static_cast<uint64_t>(*index),
        };
        return success();
      }
    }
    return error(Twine("unsupported '") + instruction.getOpcodeName() +
                 "' instruction; only straight-line programs with static "
                 "qubits and Results can be imported");
  }

  LogicalResult translate(const llvm::CallInst& call) {
    const auto name = call.getCalledFunction()->getName();
    if (name == qir::QIR_INITIALIZE || name == qir::QIR_RECORD_OUTPUT ||
        name == qir::QIR_ARRAY_RECORD_OUTPUT ||
        name == qir::QIR_TUPLE_RECORD_OUTPUT ||
        name == qir::QIR_ARRAY_RELEASE || name == qir::QIR_TUPLE_RELEASE) {
      return success();
    }
    if (const auto gate = lookupQISGate(name)) {
      return translateGate(call, *gate)
                 ? success()
                 : error("'" + name +
                         "' requires constant parameters and distinct static "
                         "qubits");
    }
    if (isCall(call, qir::QIR_MEASURE, 2)) {
      return measure(call);
    }
    if (isCall(call, qir::QIR_MEASURE_RESET, 2)) {
      return failed(measure(call)) ? failure() : reset(call);
    }
    if (isCall(call, qir::QIR_RESET, 1)) {
      return reset(call);
    }
    if (name == qir::QIR_BARRIER) {
      // A barrier without arguments separates all qubits.
      SmallVector<Value> qubits;
      for (uint64_t id = 0; call.arg_empty() && id < numQubits_; ++id) {
        qubits.push_back(qubit(id));
      }
      if (!call.arg_empty() &&
          !loadQubits(SmallVector<const llvm::Value*>(call.args()), qubits)) {
        return error("'" + name + "' requires distinct static qubits");
      }
      if (!qubits.empty()) {
        builder_.barrier(qubits);
      }
      return success();
    }
    if (isCall(call, qir::QIR_ARRAY_CREATE, 2)) {
      if (const auto size = constantSize(call.getArgOperand(1));
          size && std::cmp_less_equal(*size, numQubits_)) {
        auto& array = aggregates_[&call];
        array.array = true;
        array.fields.assign(static_cast<size_t>(*size), nullptr);
        return success();
      }
    } else if (isCall(call, qir::QIR_TUPLE_CREATE, 1)) {
      aggregates_[&call] = {};
      return success();
    } else if (isCall(call, qir::QIR_ARRAY_ELEMENT, 2)) {
      const auto array = aggregates_.find(call.getArgOperand(0));
      if (const auto index = constantSize(call.getArgOperand(1));
          array != aggregates_.end() && array->second.array && index &&
          std::cmp_less(*index, array->second.fields.size())) {
        fields_[&call] = {
            .aggregate = array->first,
            .index = static_cast<uint64_t>(*index),
        };
        return success();
      }
    }
    return error("unsupported QIR function or arguments: '" + name + "'");
  }

  LogicalResult reset(const llvm::CallInst& call) {
    auto target = qubit(call.getArgOperand(0));
    if (failed(target)) {
      return failure();
    }
    builder_.reset(*target);
    return success();
  }

  /// Load distinct qubits, or return false after any diagnostic.
  bool loadQubits(ArrayRef<const llvm::Value*> values,
                  SmallVectorImpl<Value>& qubits) {
    for (const auto* value : values) {
      auto loaded = qubit(value);
      if (failed(loaded) || llvm::is_contained(qubits, *loaded)) {
        return false;
      }
      qubits.push_back(*loaded);
    }
    return true;
  }

  /// Emit a gate, or return false if its arguments are unsupported.
  bool translateGate(const llvm::CallInst& call, QISGate gate) {
    // Order the operands as parameters, controls, and targets.
    SmallVector<const llvm::Value*> operands(call.args());
    const auto& descriptor = qc::getStandardGateDescriptor(gate.gate);
    const auto numParameters = descriptor.parameterCount;
    size_t numControls = gate.controls;
    if (gate.packed) {
      // The payload is one target or a tuple of parameters and targets.
      const auto controls = call.arg_size() == 2
                                ? aggregates_.find(call.getArgOperand(0))
                                : aggregates_.end();
      if (controls == aggregates_.end() || !controls->second.array) {
        return false;
      }
      const auto payload = aggregates_.find(call.getArgOperand(1));
      operands.assign(1, call.getArgOperand(1));
      if (payload != aggregates_.end()) {
        operands.assign(payload->second.fields);
      }
      numControls = controls->second.fields.size();
      operands.insert(
          operands.begin() + std::min(numParameters, operands.size()),
          controls->second.fields.begin(), controls->second.fields.end());
    }
    if (operands.size() !=
        numParameters + numControls + descriptor.targetCount) {
      return false;
    }
    SmallVector<Value> parameters;
    for (const auto* operand : ArrayRef(operands).take_front(numParameters)) {
      const auto* angle = dyn_cast_or_null<llvm::ConstantFP>(operand);
      if (angle == nullptr || !angle->getType()->isDoubleTy()) {
        return false;
      }
      parameters.push_back(
          builder_.floatConstant(angle->getValueAPF().convertToDouble()));
    }
    SmallVector<Value> qubits;
    if (!loadQubits(ArrayRef(operands).drop_front(numParameters), qubits)) {
      return false;
    }
    const auto loaded = ArrayRef(qubits);
    builder_.withGateModifiers(
        loaded.take_front(numControls), loaded.drop_front(numControls), {},
        false, [&](ValueRange targets) {
          std::ignore = qc::emitStandardGate(builder_, builder_.getLoc(),
                                             gate.gate, parameters, targets);
        });
    return true;
  }

  MLIRContext* context_;
  qc::QCProgramBuilder builder_;
  uint64_t numQubits_ = 0;
  Value qubits_;
  DenseMap<uint64_t, Value> loaded_;
  SmallVector<Value> registers_;
  llvm::StringSet<> labels_;
  DenseMap<uint64_t, SmallVector<Bit, 1>> bits_;
  int64_t registerSize_ = 0;
  int64_t pendingElements_ = 0;
  DenseMap<const llvm::Value*, Aggregate> aggregates_;
  DenseMap<const llvm::Value*, Field> fields_;
};
} // namespace

OwningOpRef<ModuleOp> qc::translateQIRToQC(llvm::SourceMgr& sourceMgr,
                                           MLIRContext* context) {
  llvm::LLVMContext llvmContext;
  llvm::SMDiagnostic diagnostic;
  const auto llvmModule =
      llvm::parseIR(*sourceMgr.getMemoryBuffer(sourceMgr.getMainFileID()),
                    diagnostic, llvmContext);
  if (!llvmModule) {
    std::string message;
    llvm::raw_string_ostream stream(message);
    diagnostic.print("qir", stream, false);
    emitError(UnknownLoc::get(context)) << message;
    return {};
  }
  // Modules without version flags predate them and use QIR 1.0 conventions.
  if (const auto* major = llvm::mdconst::dyn_extract_or_null<llvm::ConstantInt>(
          llvmModule->getModuleFlag("qir_major_version"));
      major != nullptr && !major->equalsInt(1) && !major->equalsInt(2)) {
    emitError(UnknownLoc::get(context))
        << "unsupported QIR major version " << major->getZExtValue()
        << "; expected 1 or 2";
    return {};
  }
  const llvm::Function* entry = nullptr;
  unsigned numEntries = 0;
  for (const auto& function : *llvmModule) {
    if (function.hasFnAttribute(::qir::ENTRY_POINT_ATTR)) {
      entry = &function;
      ++numEntries;
    }
  }
  if (numEntries != 1 || entry->isDeclaration() || !entry->arg_empty()) {
    emitError(UnknownLoc::get(context))
        << "QIR requires exactly one defined entry point without arguments";
    return {};
  }
  auto converted = QIRImporter(context).run(*entry);
  return succeeded(converted) ? std::move(*converted) : OwningOpRef<ModuleOp>{};
}

} // namespace mlir
