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

#include "mqt/Compiler/NativeGates.h"
#include "mqt/Dialect/QC/Builder/QCProgramBuilder.h"
#include "mqt/Dialect/QC/Translation/StandardGate.h"
#include "mqt/Dialect/QIR/QIRDefinitions.h"
#include "mqt/Dialect/QIR/Utils/QIRModule.h"
#include "mqt/Dialect/QIR/Utils/QIRNames.h"
#include "mqt/Dialect/QIR/Utils/QIRProfile.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Block.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/Location.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/OperationSupport.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/IR/Region.h"
#include "mlir/IR/Types.h"
#include "mlir/IR/Value.h"
#include "mlir/Support/LLVM.h"

#include "llvm/ADT/APInt.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/PostOrderIterator.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/ADT/StringSwitch.h"
#include "llvm/ADT/Twine.h"
#include "llvm/Analysis/TargetLibraryInfo.h"
#include "llvm/IR/BasicBlock.h"
#include "llvm/IR/CFG.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/DerivedTypes.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/InstrTypes.h"
#include "llvm/IR/Instruction.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/Intrinsics.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/Type.h"
#include "llvm/IR/Value.h"
#include "llvm/IRReader/IRReader.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/LogicalResult.h"
#include "llvm/Support/SourceMgr.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/TargetParser/Triple.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <tuple>
#include <utility>

namespace mlir {

namespace {
struct ImportedGate {
  std::optional<qir::QISGate> gate;
  std::optional<NativeGateAlias> alias = std::nullopt;
  bool adjoint = false;
  bool pauliRotation = false;
};
} // namespace

/// Map a QIS symbol to its gate.
///
/// Accept the names that QIR export emits and common names of other
/// toolchains.
// NOLINTNEXTLINE(misc-no-recursion)
static ImportedGate lookupGate(StringRef name, const llvm::FunctionType* type) {
  const auto exported = llvm::StringSwitch<StringRef>(name)
                            .Case("__quantum__qis__id__body", qir::QIR_I)
                            .Case("__quantum__qis__sdg__body", qir::QIR_SDG)
                            .Case("__quantum__qis__tdg__body", qir::QIR_TDG)
                            .Case("__quantum__qis__r1__body", qir::QIR_P)
                            .Case("__quantum__qis__phased_rx__body", qir::QIR_R)
                            .Case("__quantum__qis__u__body", qir::QIR_U)
                            .Case("__quantum__qis__ccnot__body", qir::QIR_CCX)
                            .Case("__quantum__qis__toffoli__body", qir::QIR_CCX)
                            .Default(name);
  if (const auto gate = qir::lookupQISGate(exported)) {
    return {.gate = gate};
  }
  // Any other adjoint inverts the body or the controlled specialization.
  for (const auto& [adjoint, base] :
       {std::pair{"__adj", "__body"}, std::pair{"__ctladj", "__ctl"}}) {
    if (auto stem = name; stem.consume_back(adjoint)) {
      auto gate = lookupGate((stem + base).str(), type);
      gate.adjoint = true;
      return gate;
    }
  }
  // A target can use its own spelling and omit fixed parameters.
  if (!name.consume_front(qir::QIR_QIS_PREFIX)) {
    return {};
  }
  const auto [symbol, suffix] = name.split("__");
  if (suffix != "body" && suffix != "ctl") {
    return {};
  }
  // Only the literal name r overlaps with QIR Runner's Pauli rotation.
  // The two-angle form follows the usual native gate lookup below.
  if (symbol == "r" && suffix == "body") {
    auto& context = type->getContext();
    auto* f64 = llvm::Type::getDoubleTy(context);
    auto* ptr = llvm::PointerType::getUnqual(context);
    const auto signature = [&](llvm::Type* first) {
      return llvm::FunctionType::get(llvm::Type::getVoidTy(context),
                                     {first, f64, ptr}, false);
    };
    if (type != signature(f64)) {
      return {
          .gate = std::nullopt,
          .pauliRotation = type == signature(llvm::Type::getIntNTy(context, 2)),
      };
    }
  }
  const auto canonical = canonicalOperationName(symbol);
  const auto alias = nativeGateAlias(canonical);
  // Named controls take their qubits directly. A packed specialization
  // instead carries its full control list in the first argument.
  StringRef base =
      alias ? StringRef(alias->canonicalName) : StringRef(canonical);
  uint8_t controls = 0;
  const auto* descriptor = qc::lookupStandardGateByOperationSymbol(base);
  if (descriptor == nullptr && suffix == "body" && base.consume_front("c")) {
    controls = base.consume_front("c") ? 2 : 1;
    descriptor = qc::lookupStandardGateByOperationSymbol(base);
  }
  if (descriptor == nullptr || descriptor->operationName.empty()) {
    return {};
  }
  const auto parameters =
      alias ? alias->numNativeParameters() : descriptor->parameterCount;
  return {
      .gate =
          qir::QISGate{
              .gate = descriptor->gate,
              .parameters = static_cast<uint8_t>(parameters),
              .targets = static_cast<uint8_t>(descriptor->targetCount),
              .controls = controls,
              .packed = suffix == "ctl",
          },
      .alias = alias,
  };
}

/// Recognize supported LLVM intrinsics and C math declarations.
static StringRef mathOperation(const llvm::CallInst& call) {
  auto name = call.getCalledFunction()->getName();
  if (const auto id = call.getIntrinsicID();
      id != llvm::Intrinsic::not_intrinsic) {
    name = llvm::Intrinsic::getBaseName(id);
    name.consume_front("llvm.");
  } else {
    static const llvm::TargetLibraryInfoImpl LIBRARY{llvm::Triple{}};
    llvm::LibFunc function;
    if (!llvm::TargetLibraryInfo(LIBRARY).getLibFunc(call, function)) {
      return {};
    }
  }
  return llvm::StringSwitch<StringRef>(name)
      .Case("fabs", "math.absf")
      .Case("sqrt", "math.sqrt")
      .Case("exp", "math.exp")
      .Case("log", "math.log")
      .Case("pow", "math.powf")
      .Case("sin", "math.sin")
      .Case("cos", "math.cos")
      .Case("tan", "math.tan")
      .Case("asin", "math.asin")
      .Case("acos", "math.acos")
      .Case("atan", "math.atan")
      .Case("atan2", "math.atan2")
      .Case("floor", "math.floor")
      .Case("ceil", "math.ceil")
      .Case("smin", "arith.minsi")
      .Case("smax", "arith.maxsi")
      .Case("umin", "arith.minui")
      .Case("umax", "arith.maxui")
      .Default({});
}

/// Return a static qubit or Result ID that fits a nonnegative MLIR index.
static std::optional<uint64_t> staticID(const llvm::Value* value) {
  const auto id = qir::staticResource(value);
  return id && id->isIntN(63) ? std::optional(id->getZExtValue())
                              : std::nullopt;
}

/// Return a constant that fits a non-negative `int32_t`.
static std::optional<int64_t> constantSize(const llvm::Value* value) {
  const auto* size = dyn_cast<llvm::ConstantInt>(value);
  return size != nullptr && size->getValue().isSignedIntN(32) &&
                 !size->isNegative()
             ? std::optional(size->getSExtValue())
             : std::nullopt;
}

/// Return the `arith` operation of an LLVM operator or cast, or an empty name.
static StringRef arithOperation(unsigned opcode) {
  using Op = llvm::Instruction;
  switch (opcode) {
  case Op::Add:
    return "arith.addi";
  case Op::Sub:
    return "arith.subi";
  case Op::Mul:
    return "arith.muli";
  case Op::SDiv:
    return "arith.divsi";
  case Op::UDiv:
    return "arith.divui";
  case Op::SRem:
    return "arith.remsi";
  case Op::URem:
    return "arith.remui";
  case Op::And:
    return "arith.andi";
  case Op::Or:
    return "arith.ori";
  case Op::Xor:
    return "arith.xori";
  case Op::Shl:
    return "arith.shli";
  case Op::AShr:
    return "arith.shrsi";
  case Op::LShr:
    return "arith.shrui";
  case Op::FAdd:
    return "arith.addf";
  case Op::FSub:
    return "arith.subf";
  case Op::FMul:
    return "arith.mulf";
  case Op::FDiv:
    return "arith.divf";
  case Op::FRem:
    return "arith.remf";
  case Op::FNeg:
    return "arith.negf";
  case Op::Trunc:
    return "arith.trunci";
  case Op::ZExt:
    return "arith.extui";
  case Op::SExt:
    return "arith.extsi";
  case Op::SIToFP:
    return "arith.sitofp";
  case Op::UIToFP:
    return "arith.uitofp";
  case Op::FPToSI:
    return "arith.fptosi";
  case Op::FPToUI:
    return "arith.fptoui";
  case Op::Select:
    return "arith.select";
  default:
    return {};
  }
}

namespace {
class QIRImporter {
public:
  explicit QIRImporter(MLIRContext* context)
      : context_(context), builder_(context) {
    context->loadDialect<math::MathDialect>();
  }

  FailureOr<OwningOpRef<ModuleOp>> run(const llvm::Function& entry,
                                       QIRProfile* profile) {
    // Without a declared count, the static qubits in use determine it.
    const auto count = entry.getFnAttribute("required_num_qubits");
    const bool counted = count.isValid();
    if (counted && count.getValueAsString().getAsInteger(10, numQubits_)) {
      return error("QIR attribute 'required_num_qubits' requires a count");
    }
    // Visit the reachable blocks so that values precede their uses.
    const llvm::ReversePostOrderTraversal<const llvm::Function*> order(&entry);
    Region body;
    for (const auto* block : order) {
      // A single incoming unconditional edge continues the predecessor.
      const auto* pred = block->getSinglePredecessor();
      if (pred != nullptr && isa<llvm::UncondBrInst>(pred->getTerminator())) {
        blocks_[block] = blocks_.lookup(pred);
      } else {
        auto& created = body.emplaceBlock();
        blocks_[block] = &created;
        for (const auto& phi : block->phis()) {
          const auto type = convertType(phi.getType());
          if (!type) {
            return error("QIR phi nodes require integer or double values");
          }
          values_[&phi] = created.addArgument(type, builder_.getLoc());
        }
      }
      const auto* terminator = block->getTerminator();
      if (terminator->getNumSuccessors() > 1) {
        requiresAdaptive_ = true;
      }
      const auto* ret = dyn_cast<llvm::ReturnInst>(terminator);
      if (ret == nullptr) {
        continue;
      }
      if (std::exchange(exit_, blocks_.lookup(block)) != nullptr) {
        return error("QIR with multiple return points is unsupported");
      }
      // QC cannot represent a QIR execution failure.
      if (const auto* status = ret->getReturnValue()) {
        const auto* code = dyn_cast<llvm::ConstantInt>(status);
        if (code == nullptr || !code->isZero()) {
          return error("QIR entry point must return void or constant zero");
        }
      }
    }
    // Output records and Result reads determine the classical registers.
    // Allocate them in the entry block, where they dominate all control flow.
    for (const auto* block : order) {
      for (const auto& instruction : *block) {
        current_ = &instruction;
        if (!counted) {
          countQubits(instruction);
        }
        if (const auto* call = qir::nativeCall(instruction);
            call != nullptr && failed(recordOutput(*call))) {
          return failure();
        }
      }
    }
    current_ = nullptr;
    if (numQubits_ > std::numeric_limits<int32_t>::max()) {
      return error("QIR requires fewer than 2^31 qubits");
    }
    if (pendingElements_ != 0) {
      return error("QIR output array has fewer Result records than elements");
    }
    // Reuse the last record for storage unless the Result is used again.
    SmallVector<Bit*> scratch;
    for (auto& item : bits_) {
      if (!item.second.reg) {
        scratch.push_back(&item.second);
      }
    }
    if (!scratch.empty()) {
      auto reg = builder_.allocClassicalBitRegister(
          static_cast<int64_t>(scratch.size()));
      for (auto [index, bit] : llvm::enumerate(scratch)) {
        *bit = {reg, static_cast<int64_t>(index)};
      }
    }
    // Translate each block, then lift the branches between them to SCF.
    region_ =
        scf::ExecuteRegionOp::create(builder_, builder_.getLoc(), scalarTypes_);
    region_.getRegion().takeBody(body);
    for (const auto* block : order) {
      builder_.setInsertionPointToEnd(blocks_.lookup(block));
      for (const auto& instruction : *block) {
        current_ = &instruction;
        if (failed(translate(instruction))) {
          return failure();
        }
      }
    }
    auto scalars = qc::QCProgramBuilder::liftControlFlow(builder_, region_);
    if (failed(scalars)) {
      return failure();
    }
    // Scalar outputs keep their position among the registers.
    auto* scalar = scalars->begin();
    for (auto& output : outputs_) {
      if (!output) {
        output = *scalar++;
      }
    }
    if (profile != nullptr) {
      const auto attr = entry.getFnAttribute(::qir::QIR_PROFILES_ATTR);
      const bool adaptive =
          attr.isStringAttribute() &&
          attr.getValueAsString() == StringRef(::qir::ADAPTIVE_PROFILE);
      *profile = requiresAdaptive_ || adaptive ? QIRProfile::Adaptive
                                               : QIRProfile::Base;
    }
    return builder_.finalize(outputs_);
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
    /// Stores and uses in other blocks could depend on the path taken.
    Block* block = nullptr;
  };

  struct Field {
    const llvm::Value* aggregate = nullptr;
    uint64_t index = 0;
  };

  /// Report an error and quote the instruction that caused it.
  InFlightDiagnostic error(const Twine& message) {
    auto diagnostic = emitError(UnknownLoc::get(context_), message);
    if (current_ != nullptr) {
      std::string text;
      llvm::raw_string_ostream(text) << *current_;
      diagnostic << " in '" << StringRef(text).trim() << "'";
    }
    return diagnostic;
  }

  static bool isCall(const llvm::CallInst& call, StringRef name,
                     unsigned numArgs) {
    return call.getCalledFunction()->getName() == name &&
           call.arg_size() == numArgs;
  }

  /// Return whether a call measures its first argument into its second.
  static bool isMeasurement(const llvm::CallInst& call) {
    return call.getType()->isVoidTy() &&
           (isCall(call, qir::QIR_MEASURE, 2) ||
            isCall(call, "__quantum__qis__m__body", 2) ||
            isCall(call, qir::QIR_MEASURE_RESET, 2));
  }

  /// Grow the qubit count to cover the static qubits of @p instruction.
  void countQubits(const llvm::Instruction& instruction) {
    SmallVector<const llvm::Value*> operands;
    if (const auto* call = qir::nativeCall(instruction)) {
      if (call->getCalledFunction()->getName().starts_with(
              qir::QIR_QIS_PREFIX) &&
          !isResultRead(*call)) {
        // A measurement writes its last argument, a Result.
        operands.assign(call->arg_begin(),
                        call->arg_end() - (isMeasurement(*call) ? 1 : 0));
      }
    } else if (const auto* store = dyn_cast<llvm::StoreInst>(&instruction)) {
      // A store packs an operand of a controlled gate.
      operands.push_back(store->getValueOperand());
    }
    for (const auto* operand : operands) {
      if (const auto id = staticID(operand)) {
        numQubits_ = std::max(numQubits_, *id + 1);
      }
    }
  }

  static bool isResultRead(const llvm::CallInst& call) {
    return isCall(call, qir::QIR_READ_RESULT, 1) ||
           isCall(call, qir::QIR_READ_RESULT_BODY, 1);
  }

  /// Return the MLIR type of an integer or `double`, or a null type.
  Type convertType(const llvm::Type* type) {
    if (type->isIntegerTy()) {
      return IntegerType::get(context_, type->getIntegerBitWidth());
    }
    return type->isDoubleTy() ? Type(Float64Type::get(context_)) : Type();
  }

  /// Return a translated value or constant, or null if it is unsupported.
  Value value(const llvm::Value* source) {
    if (auto known = values_.lookup(source)) {
      return known;
    }
    if (const auto* integer = dyn_cast<llvm::ConstantInt>(source)) {
      return arith::ConstantOp::create(
          builder_, builder_.getLoc(),
          builder_.getIntegerAttr(convertType(integer->getType()),
                                  integer->getValue()));
    }
    const auto* real = dyn_cast<llvm::ConstantFP>(source);
    return real != nullptr && real->getType()->isDoubleTy()
               ? builder_.floatConstant(real->getValueAPF().convertToDouble())
               : Value();
  }

  // Output labels can repeat and can also name the generated qubit register.
  std::string registerName(StringRef base) {
    auto name = base.str();
    while (!name.empty() && !labels_.try_emplace(name).second) {
      name = (base + "_" + Twine(++labels_[base])).str();
    }
    return name;
  }

  Value allocRegister(int64_t size, const llvm::Value* label) {
    const auto name =
        registerName(qir::outputLabel(label).value_or(StringRef{}));
    registerSize_ = pendingElements_ = size;
    return outputs_.emplace_back(
        builder_.allocClassicalBitRegister(size, name));
  }

  LogicalResult recordOutput(const llvm::CallInst& call) {
    const bool read = isResultRead(call);
    if (read || isMeasurement(call)) {
      const auto result = staticID(call.getArgOperand(read ? 0 : 1));
      if (!result) {
        return error("QIR requires static Results");
      }
      if (read || bits_.contains(*result)) {
        bits_[*result] = {};
      }
      return success();
    }
    const auto name = call.getCalledFunction()->getName();
    if (!qir::isOutputRecord(name)) {
      return success();
    }
    if (!call.getType()->isVoidTy() || call.arg_size() != 2 ||
        !call.getArgOperand(1)->getType()->isPointerTy()) {
      return error("unsupported QIR output record '" + name + "'");
    }
    const auto* type = call.getArgOperand(0)->getType();
    if (blocks_.lookup(call.getParent()) != exit_) {
      return error("QIR must record its output in the block that returns");
    }
    // A tuple header only groups the records that follow it.
    const bool array = name == qir::QIR_ARRAY_RECORD_OUTPUT;
    if (array || name == qir::QIR_TUPLE_RECORD_OUTPUT) {
      const auto size = constantSize(call.getArgOperand(0));
      if (pendingElements_ != 0 || !type->isIntegerTy(64) || !size) {
        return error("QIR output containers require a constant size and "
                     "cannot nest inside an array");
      }
      if (array && *size != 0) {
        allocRegister(*size, call.getArgOperand(1));
      }
      return success();
    }
    if (name != qir::QIR_RECORD_OUTPUT) {
      // A Boolean, integer, or double becomes a result of the entry point.
      const bool valid =
          (name == qir::QIR_BOOL_RECORD_OUTPUT && type->isIntegerTy(1)) ||
          (name == qir::QIR_INT_RECORD_OUTPUT && type->isIntegerTy(64)) ||
          (name == qir::QIR_DOUBLE_RECORD_OUTPUT && type->isDoubleTy());
      // A Boolean in an array is a register bit that the program computes.
      if (pendingElements_ != 0 && valid && type->isIntegerTy(1)) {
        records_[&call] = {outputs_.back(), registerSize_ - pendingElements_--};
        return success();
      }
      if (pendingElements_ != 0 || !valid) {
        return error("unsupported QIR output record '" + name + "'");
      }
      scalars_.push_back(call.getArgOperand(0));
      scalarTypes_.push_back(convertType(type));
      outputs_.emplace_back();
      return success();
    }
    // A Result outside an array becomes a one-bit register with its label.
    if (pendingElements_ == 0) {
      allocRegister(1, call.getArgOperand(1));
    }
    const auto result = staticID(call.getArgOperand(0));
    if (!result) {
      return error("QIR requires static Results");
    }
    const Bit output{outputs_.back(), registerSize_ - pendingElements_--};
    records_[&call] = output;
    bits_[*result] = output;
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
    auto& loaded = loaded_[id];
    if (!loaded) {
      // Load in the entry block so that the qubit dominates every use.
      const OpBuilder::InsertionGuard guard(builder_);
      builder_.setInsertionPoint(region_);
      if (!qubits_) {
        qubits_ = builder_.allocQubitRegisterStorage(
            static_cast<int64_t>(numQubits_), registerName("q"));
      }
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
    auto bit = builder_.measure(*measured);
    if (const auto output = bits_.lookup(*staticID(call.getArgOperand(1)));
        output.reg) {
      builder_.storeClassicalBit(bit, output.reg, output.index);
    }
    return success();
  }

  /// Return an aggregate that the current block created, or null.
  Aggregate* aggregate(const llvm::Value* source) {
    const auto found = aggregates_.find(source);
    return found != aggregates_.end() &&
                   found->second.block == builder_.getInsertionBlock()
               ? &found->second
               : nullptr;
  }

  /// Collect the phi operands for the edge to @p target, or return false.
  bool branchOperands(const llvm::BasicBlock* source,
                      const llvm::BasicBlock* target,
                      SmallVectorImpl<Value>& operands) {
    for (const auto& phi : target->phis()) {
      operands.push_back(value(phi.getIncomingValueForBlock(source)));
      if (!operands.back()) {
        return false;
      }
    }
    return true;
  }

  /// Emit a terminator or return false if a branch operand is unsupported.
  bool translateTerminator(const llvm::Instruction& terminator) {
    const auto loc = builder_.getLoc();
    if (isa<llvm::ReturnInst>(terminator)) {
      SmallVector<Value> scalars;
      for (const auto* scalar : scalars_) {
        if (!scalars.emplace_back(value(scalar))) {
          return false;
        }
      }
      scf::YieldOp::create(builder_, loc, scalars);
      return true;
    }
    // The target of the only edge into a block continues this block.
    if (isa<llvm::UncondBrInst>(terminator) &&
        terminator.getSuccessor(0)->getSinglePredecessor() != nullptr) {
      return true;
    }
    const auto numTargets = terminator.getNumSuccessors();
    SmallVector<SmallVector<Value>, 2> operands(numTargets);
    SmallVector<Block*, 2> targets;
    for (unsigned index = 0; index < numTargets; ++index) {
      const auto* target = terminator.getSuccessor(index);
      targets.push_back(blocks_.lookup(target));
      if (!branchOperands(terminator.getParent(), target, operands[index])) {
        return false;
      }
    }
    if (isa<llvm::UncondBrInst>(terminator)) {
      cf::BranchOp::create(builder_, loc, targets[0], operands[0]);
      return true;
    }
    auto condition = value(terminator.getOperand(0));
    if (!condition) {
      return false;
    }
    if (isa<llvm::CondBrInst>(terminator)) {
      cf::CondBranchOp::create(builder_, loc, condition, targets[0],
                               operands[0], targets[1], operands[1]);
      return true;
    }
    const auto& selection = cast<llvm::SwitchInst>(terminator);
    SmallVector<APInt> values;
    for (const auto& branch : selection.cases()) {
      values.push_back(branch.getCaseValue()->getValue());
    }
    const SmallVector<ValueRange> ranges(operands.begin() + 1, operands.end());
    cf::SwitchOp::create(builder_, loc, condition, targets[0], operands[0],
                         values, ArrayRef(targets).drop_front(), ranges);
    return true;
  }

  LogicalResult translate(const llvm::Instruction& instruction) {
    if (const auto* call = qir::nativeCall(instruction)) {
      return translate(*call);
    }
    const auto loc = builder_.getLoc();
    const auto resultType = convertType(instruction.getType());
    if (isa<llvm::ReturnInst, llvm::UncondBrInst, llvm::CondBrInst,
            llvm::SwitchInst>(instruction)) {
      if (translateTerminator(instruction)) {
        return success();
      }
    } else if (const auto* phi = dyn_cast<llvm::PHINode>(&instruction)) {
      // A phi of a continued block has one incoming value.
      const auto known = values_.try_emplace(phi);
      if (known.second) {
        known.first->second = value(phi->getIncomingValue(0));
      }
      if (known.first->second) {
        return success();
      }
    } else if (const auto* compare = dyn_cast<llvm::CmpInst>(&instruction)) {
      auto lhs = value(compare->getOperand(0));
      auto rhs = value(compare->getOperand(1));
      const auto predicate =
          llvm::CmpInst::getPredicateName(compare->getPredicate());
      if (const auto integer = arith::symbolizeCmpIPredicate(predicate);
          lhs && rhs && integer && compare->isIntPredicate()) {
        values_[compare] =
            arith::CmpIOp::create(builder_, loc, *integer, lhs, rhs);
        return success();
      }
      if (const auto real = arith::symbolizeCmpFPredicate(predicate);
          lhs && rhs && real && compare->isFPPredicate()) {
        values_[compare] =
            arith::CmpFOp::create(builder_, loc, *real, lhs, rhs);
        return success();
      }
    } else if (const auto* store = dyn_cast<llvm::StoreInst>(&instruction)) {
      // A store writes one array element or tuple field. Optimized programs
      // address the first tuple field through the tuple itself.
      auto field = fields_.lookup(store->getPointerOperand());
      if (auto* tuple = aggregate(store->getPointerOperand());
          tuple != nullptr && !tuple->array) {
        field.aggregate = store->getPointerOperand();
        tuple->fields.resize(std::max<size_t>(tuple->fields.size(), 1));
      }
      if (auto* target = aggregate(field.aggregate)) {
        target->fields[field.index] = store->getValueOperand();
        return success();
      }
    } else if (const auto* address =
                   dyn_cast<llvm::GetElementPtrInst>(&instruction)) {
      auto* tuple = aggregate(address->getPointerOperand());
      const auto* type =
          dyn_cast<llvm::StructType>(address->getSourceElementType());
      const auto index = address->getNumIndices() == 2
                             ? constantSize(address->getOperand(2))
                             : std::nullopt;
      if (tuple != nullptr && !tuple->array && type != nullptr && index &&
          std::cmp_less(*index, type->getNumElements()) &&
          constantSize(address->getOperand(1)) == 0) {
        tuple->fields.resize(
            std::max<size_t>(tuple->fields.size(), type->getNumElements()));
        fields_[address] = {
            .aggregate = address->getPointerOperand(),
            .index = static_cast<uint64_t>(*index),
        };
        return success();
      }
    } else if (isa<llvm::FreezeInst>(instruction)) {
      if (auto frozen = value(instruction.getOperand(0))) {
        values_[&instruction] = frozen;
        return success();
      }
    } else if (const auto name = arithOperation(instruction.getOpcode());
               !name.empty() && resultType) {
      OperationState state(loc, name);
      state.addTypes(resultType);
      for (const auto& operand : instruction.operands()) {
        state.addOperands(value(operand.get()));
      }
      if (!llvm::is_contained(state.operands, Value())) {
        values_[&instruction] = builder_.create(state)->getResult(0);
        return success();
      }
    }
    return error(Twine("unsupported '") + instruction.getOpcodeName() +
                 "' instruction; QIR import requires static qubits and "
                 "Results and integer or double values");
  }

  LogicalResult translate(const llvm::CallInst& call) {
    const auto name = call.getCalledFunction()->getName();
    // Compare the name with the gate table once per declaration.
    const auto [cached, isNew] = gates_.try_emplace(call.getCalledFunction());
    if (isNew) {
      cached->second = lookupGate(name, call.getFunctionType());
    }
    const auto& gate = cached->second;
    if (gate.gate) {
      return translateGate(call, gate)
                 ? success()
                 : error("'" + name +
                         "' requires double parameters and distinct static "
                         "qubits");
    }
    if (gate.pauliRotation) {
      return translatePauliRotation(call, gate.adjoint);
    }
    if (const auto output = records_.lookup(&call); output.reg) {
      if (name == qir::QIR_BOOL_RECORD_OUTPUT) {
        auto computed = value(call.getArgOperand(0));
        if (!computed) {
          return error("unsupported QIR output record '" + name + "'");
        }
        builder_.storeClassicalBit(computed, output.reg, output.index);
        return success();
      }
      const auto bit = bits_.lookup(*staticID(call.getArgOperand(0)));
      if (bit.reg != output.reg || bit.index != output.index) {
        builder_.storeClassicalBit(
            builder_.loadClassicalBit(bit.reg, bit.index), output.reg,
            output.index);
      }
      return success();
    }
    if (name == qir::QIR_INITIALIZE || name == qir::QIR_ARRAY_RELEASE ||
        name == qir::QIR_TUPLE_RELEASE || qir::isOutputRecord(name)) {
      return success();
    }
    if (isMeasurement(call)) {
      if (failed(measure(call))) {
        return failure();
      }
      return name == qir::QIR_MEASURE_RESET ? reset(call) : success();
    }
    if (isCall(call, qir::QIR_RESET, 1)) {
      return reset(call);
    }
    if (isResultRead(call)) {
      // A measurement may determine a gate argument without an LLVM branch.
      requiresAdaptive_ = true;
      const auto bit = bits_.lookup(*staticID(call.getArgOperand(0)));
      values_[&call] = builder_.loadClassicalBit(bit.reg, bit.index);
      return success();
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
        aggregates_[&call] = {
            .fields =
                SmallVector<const llvm::Value*, 4>(static_cast<size_t>(*size)),
            .array = true,
            .block = builder_.getInsertionBlock(),
        };
        return success();
      }
    } else if (isCall(call, qir::QIR_TUPLE_CREATE, 1)) {
      aggregates_[&call] = {.block = builder_.getInsertionBlock()};
      return success();
    } else if (isCall(call, qir::QIR_ARRAY_ELEMENT, 2)) {
      const auto* array = aggregate(call.getArgOperand(0));
      if (const auto index = constantSize(call.getArgOperand(1));
          array != nullptr && array->array && index &&
          std::cmp_less(*index, array->fields.size())) {
        fields_[&call] = {
            .aggregate = call.getArgOperand(0),
            .index = static_cast<uint64_t>(*index),
        };
        return success();
      }
    }
    if (const auto operation = mathOperation(call);
        !operation.empty() && convertType(call.getType())) {
      OperationState state(builder_.getLoc(), operation);
      state.addTypes(convertType(call.getType()));
      for (const auto& argument : call.args()) {
        state.addOperands(value(argument.get()));
      }
      if (!llvm::is_contained(state.operands, Value())) {
        values_[&call] = builder_.create(state)->getResult(0);
        return success();
      }
    }
    return error("unsupported QIR function or arguments: '" + name + "'");
  }

  LogicalResult translatePauliRotation(const llvm::CallInst& call,
                                       bool adjoint) {
    auto angle = value(call.getArgOperand(1));
    if (!angle || !angle.getType().isF64()) {
      return error("unsupported QIR rotation angle");
    }
    auto target = qubit(call.getArgOperand(2));
    if (failed(target)) {
      return failure();
    }
    if (adjoint) {
      angle = arith::NegFOp::create(builder_, angle);
    }

    // QIR Runner encodes I, X, Z, Y as unsigned two-bit values in that order.
    using enum qc::StandardGate;
    static constexpr std::array ROTATIONS{Id, RX, RZ, RY};
    const auto rotate = [&](uint64_t code) {
      if (const auto gate = ROTATIONS[code]; gate != Id) {
        std::ignore = qc::emitStandardGate(builder_, builder_.getLoc(), gate,
                                           angle, *target);
      }
    };
    if (const auto* code = dyn_cast<llvm::ConstantInt>(call.getArgOperand(0))) {
      rotate(code->getZExtValue());
      return success();
    }
    auto axis = value(call.getArgOperand(0));
    if (!axis || !axis.getType().isInteger(2)) {
      return error("unsupported QIR rotation axis");
    }
    requiresAdaptive_ = true;

    // A bit choosing between two known axes needs only those two branches.
    Value condition;
    APInt onTrue;
    APInt onFalse;
    if (matchPattern(axis, m_Op<arith::SelectOp>(matchers::m_Any(&condition),
                                                 m_ConstantInt(&onTrue),
                                                 m_ConstantInt(&onFalse)))) {
      builder_.scfIf(
          condition, [&] { rotate(onTrue.getZExtValue()); },
          [&] { rotate(onFalse.getZExtValue()); });
      return success();
    }
    Value index =
        arith::IndexCastUIOp::create(builder_, builder_.getIndexType(), axis);
    builder_.scfIndexSwitch(
        index, {1, 2, 3},
        {[&] { rotate(1); }, [&] { rotate(2); }, [&] { rotate(3); }}, [] {});
    return success();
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
  bool translateGate(const llvm::CallInst& call, const ImportedGate& imported) {
    const auto& gate = *imported.gate;
    // Order the operands as parameters, controls, and targets.
    SmallVector<const llvm::Value*> operands(call.args());
    const size_t numParameters = gate.parameters;
    size_t numControls = gate.controls;
    if (gate.packed) {
      // The payload is one target or a tuple of parameters and targets.
      const auto* controls =
          call.arg_size() == 2 ? aggregate(call.getArgOperand(0)) : nullptr;
      if (controls == nullptr || !controls->array) {
        return false;
      }
      operands.assign(1, call.getArgOperand(1));
      if (const auto* payload = aggregate(call.getArgOperand(1))) {
        operands.assign(payload->fields);
      }
      numControls = controls->fields.size();
      operands.insert(operands.begin() +
                          std::min(numParameters, operands.size()),
                      controls->fields.begin(), controls->fields.end());
    }
    if (operands.size() != numParameters + numControls + gate.targets) {
      return false;
    }
    SmallVector<Value> parameters;
    for (const auto* operand : ArrayRef(operands).take_front(numParameters)) {
      auto parameter = operand != nullptr ? value(operand) : Value();
      if (!parameter || !parameter.getType().isF64()) {
        return false;
      }
      parameters.push_back(parameter);
    }
    SmallVector<Value> qubits;
    if (!loadQubits(ArrayRef(operands).drop_front(numParameters), qubits)) {
      return false;
    }
    const auto loaded = ArrayRef(qubits);
    builder_.withGateModifiers(
        loaded.take_front(numControls), loaded.drop_front(numControls), {},
        imported.adjoint, [&](ValueRange targets) {
          if (const auto& alias = imported.alias) {
            // The phase becomes relative under control and reverses under
            // adjoint.
            if (alias->globalPhase != 0.) {
              builder_.gphase(alias->globalPhase);
            }
            parameters =
                alias->expandParameters<Value>(parameters, [&](double fixed) {
                  return builder_.floatConstant(fixed);
                });
          }
          std::ignore = qc::emitStandardGate(builder_, builder_.getLoc(),
                                             gate.gate, parameters, targets);
        });
    return true;
  }

  MLIRContext* context_;
  qc::QCProgramBuilder builder_;
  bool requiresAdaptive_ = false;
  uint64_t numQubits_ = 0;
  Value qubits_;
  DenseMap<uint64_t, Value> loaded_;
  /// Entry results in record order; scalars are null until lifting.
  SmallVector<Value> outputs_;
  SmallVector<const llvm::Value*> scalars_;
  SmallVector<Type> scalarTypes_;
  llvm::StringMap<size_t> labels_;
  llvm::MapVector<uint64_t, Bit> bits_;
  DenseMap<const llvm::CallInst*, Bit> records_;
  int64_t registerSize_ = 0;
  int64_t pendingElements_ = 0;
  DenseMap<const llvm::Function*, ImportedGate> gates_;
  DenseMap<const llvm::Value*, Aggregate> aggregates_;
  DenseMap<const llvm::Value*, Field> fields_;
  /// Holds the blocks of the entry point until their branches are lifted.
  scf::ExecuteRegionOp region_;
  Block* exit_ = nullptr;
  /// The instruction that diagnostics quote.
  const llvm::Instruction* current_ = nullptr;
  DenseMap<const llvm::BasicBlock*, Block*> blocks_;
  DenseMap<const llvm::Value*, Value> values_;
};
} // namespace

OwningOpRef<ModuleOp> qc::translateQIRToQC(llvm::SourceMgr& sourceMgr,
                                           MLIRContext* context,
                                           QIRProfile* profile) {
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
  return translateQIRToQC(*llvmModule, context, profile);
}

OwningOpRef<ModuleOp> qc::translateQIRToQC(const llvm::Module& llvmModule,
                                           MLIRContext* context,
                                           QIRProfile* profile) {
  if (auto error = qir::verifyQIRModule(llvmModule)) {
    emitError(UnknownLoc::get(context)) << llvm::toString(std::move(error));
    return {};
  }
  const llvm::Function* entry = nullptr;
  unsigned numEntries = 0;
  for (const auto& function : llvmModule) {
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
  auto converted = QIRImporter(context).run(*entry, profile);
  return succeeded(converted) ? std::move(*converted) : OwningOpRef<ModuleOp>{};
}

} // namespace mlir
