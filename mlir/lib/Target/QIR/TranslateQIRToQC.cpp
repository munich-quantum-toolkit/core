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
#include "mqt/Dialect/QIR/Utils/QIRProfile.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Block.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/Location.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OperationSupport.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/IR/Types.h"
#include "mlir/IR/Value.h"
#include "mlir/Support/LLVM.h"

#include "llvm/ADT/APInt.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/PostOrderIterator.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/ADT/StringSwitch.h"
#include "llvm/ADT/Twine.h"
#include "llvm/IR/BasicBlock.h"
#include "llvm/IR/CFG.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/DerivedTypes.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/GlobalVariable.h"
#include "llvm/IR/InstrTypes.h"
#include "llvm/IR/Instruction.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/Metadata.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/Type.h"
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

/// Return the block that receives the instructions of @p block.
///
/// A block continues its only predecessor if that one branches nowhere else.
static const llvm::BasicBlock* blockRoot(const llvm::BasicBlock* block) {
  for (const auto* predecessor = block->getSinglePredecessor();
       predecessor != nullptr &&
       isa<llvm::UncondBrInst>(predecessor->getTerminator());
       predecessor = block->getSinglePredecessor()) {
    block = predecessor;
  }
  return block;
}

namespace {
class QIRImporter {
public:
  explicit QIRImporter(MLIRContext* context)
      : context_(context), builder_(context) {}

  FailureOr<OwningOpRef<ModuleOp>> run(const llvm::Function& entry,
                                       QIRProfile* profile) {
    if (entry.getFnAttribute("required_num_qubits")
            .getValueAsString()
            .getAsInteger(10, numQubits_) ||
        numQubits_ > std::numeric_limits<int32_t>::max()) {
      return error("QIR entry point requires a 'required_num_qubits' count "
                   "below 2^31");
    }
    if (profile != nullptr) {
      const auto attr = entry.getFnAttribute(::qir::QIR_PROFILES_ATTR);
      *profile =
          attr.isStringAttribute() &&
                  attr.getValueAsString() == StringRef(::qir::ADAPTIVE_PROFILE)
              ? QIRProfile::Adaptive
              : QIRProfile::Base;
    }
    // Visit the reachable blocks so that values precede their uses.
    const llvm::ReversePostOrderTraversal<const llvm::Function*> order(&entry);
    for (const auto* block : order) {
      const auto* terminator = block->getTerminator();
      if (profile != nullptr && terminator->getNumSuccessors() > 1) {
        *profile = QIRProfile::Adaptive;
      }
      const auto* ret = dyn_cast<llvm::ReturnInst>(terminator);
      if (ret == nullptr) {
        continue;
      }
      if (std::exchange(exit_, blockRoot(block)) != nullptr) {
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
        if (const auto* call = directCall(instruction);
            call != nullptr && failed(recordOutput(*call))) {
          return failure();
        }
      }
    }
    if (pendingElements_ != 0) {
      return error("QIR output array has fewer Result records than elements");
    }
    // Results that are read but never recorded share a scratch register.
    SmallVector<uint64_t> unrecorded;
    for (auto result : reads_) {
      if (bits_.try_emplace(result).second) {
        unrecorded.push_back(result);
      }
    }
    if (!unrecorded.empty()) {
      auto scratch = builder_.allocClassicalBitRegister(
          static_cast<int64_t>(unrecorded.size()));
      for (auto [index, result] : llvm::enumerate(unrecorded)) {
        bits_[result].push_back(
            {.reg = scratch, .index = static_cast<int64_t>(index)});
      }
    }
    // Translate each block, then lift the branches between them to SCF.
    region_ =
        scf::ExecuteRegionOp::create(builder_, builder_.getLoc(), scalarTypes_);
    for (const auto* block : order) {
      if (blockRoot(block) != block) {
        continue;
      }
      SmallVector<Type> types;
      for (const auto& phi : block->phis()) {
        types.push_back(convertType(phi.getType()));
        if (!types.back()) {
          return error("QIR phi nodes require integer or double values");
        }
      }
      auto* created = builder_.createBlock(
          &region_.getRegion(), {}, types,
          SmallVector<Location>(types.size(), builder_.getLoc()));
      blocks_[block] = created;
      for (auto [phi, argument] :
           llvm::zip(block->phis(), created->getArguments())) {
        values_[&phi] = argument;
      }
    }
    for (const auto* block : order) {
      builder_.setInsertionPointToEnd(blocks_.lookup(blockRoot(block)));
      for (const auto& instruction : *block) {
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

  Value allocRegister(int64_t size, const llvm::Value* label) {
    // Repeated labels are valid QIR, but register names are unique.
    auto name = outputLabel(label).str();
    for (size_t suffix = 0; !name.empty() && !labels_.insert(name).second;) {
      name = (outputLabel(label) + "_" + Twine(++suffix)).str();
    }
    registerSize_ = pendingElements_ = size;
    return outputs_.emplace_back(
        builder_.allocClassicalBitRegister(size, name));
  }

  LogicalResult recordOutput(const llvm::CallInst& call) {
    if (isResultRead(call)) {
      const auto result = staticID(call.getArgOperand(0));
      if (!result) {
        return error("QIR requires static Results");
      }
      reads_.push_back(*result);
      return success();
    }
    const auto name = call.getCalledFunction()->getName();
    if (!name.starts_with("__quantum__rt__") ||
        !name.ends_with("_record_output") || call.arg_size() != 2) {
      return success();
    }
    if (blockRoot(call.getParent()) != exit_) {
      return error("QIR must record its output in the block that returns");
    }
    // A tuple header only groups the records that follow it.
    const bool array = name == qir::QIR_ARRAY_RECORD_OUTPUT;
    if (array || name == qir::QIR_TUPLE_RECORD_OUTPUT) {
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
    if (name != qir::QIR_RECORD_OUTPUT) {
      // A Boolean, integer, or double becomes a result of the entry point.
      const auto type = convertType(call.getArgOperand(0)->getType());
      if (pendingElements_ != 0 || !type) {
        return error("unsupported QIR output record '" + name + "'");
      }
      scalars_.push_back(call.getArgOperand(0));
      scalarTypes_.push_back(type);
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
    bits_[*result].push_back({
        .reg = outputs_.back(),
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
    auto& loaded = loaded_[id];
    if (!loaded) {
      // Load in the entry block so that the qubit dominates every use.
      const OpBuilder::InsertionGuard guard(builder_);
      builder_.setInsertionPoint(region_);
      if (!qubits_) {
        qubits_ = builder_.allocQubitRegisterStorage(
            static_cast<int64_t>(numQubits_), "q");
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
    const auto result = staticID(call.getArgOperand(1));
    if (!result) {
      return error("QIR requires static Results");
    }
    auto bit = builder_.measure(*measured);
    for (const auto& output : bits_.lookup(*result)) {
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
        blockRoot(terminator.getSuccessor(0)) != terminator.getSuccessor(0)) {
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
    if (const auto* call = directCall(instruction)) {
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
      cached->second = lookupQISGate(name);
    }
    if (const auto gate = cached->second) {
      return translateGate(call, *gate)
                 ? success()
                 : error("'" + name +
                         "' requires double parameters and distinct static "
                         "qubits");
    }
    if (name == qir::QIR_INITIALIZE || name == qir::QIR_ARRAY_RELEASE ||
        name == qir::QIR_TUPLE_RELEASE || name.ends_with("_record_output")) {
      return success();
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
    if (isResultRead(call)) {
      const auto& bit = bits_.find(*staticID(call.getArgOperand(0)))->second;
      values_[&call] =
          builder_.loadClassicalBit(bit.front().reg, bit.front().index);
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
    if (operands.size() !=
        numParameters + numControls + descriptor.targetCount) {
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
  /// Entry results in record order; scalars are null until lifting.
  SmallVector<Value> outputs_;
  SmallVector<const llvm::Value*> scalars_;
  SmallVector<Type> scalarTypes_;
  llvm::StringSet<> labels_;
  /// Register bits that hold each Result; the first one serves reads.
  DenseMap<uint64_t, SmallVector<Bit, 1>> bits_;
  SmallVector<uint64_t> reads_;
  int64_t registerSize_ = 0;
  int64_t pendingElements_ = 0;
  DenseMap<const llvm::Function*, std::optional<QISGate>> gates_;
  DenseMap<const llvm::Value*, Aggregate> aggregates_;
  DenseMap<const llvm::Value*, Field> fields_;
  /// Holds the blocks of the entry point until their branches are lifted.
  scf::ExecuteRegionOp region_;
  const llvm::BasicBlock* exit_ = nullptr;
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
  // Modules without version flags predate them and use QIR 1.0 conventions.
  if (const auto* major = llvm::mdconst::dyn_extract_or_null<llvm::ConstantInt>(
          llvmModule.getModuleFlag("qir_major_version"));
      major != nullptr && !major->equalsInt(1) && !major->equalsInt(2)) {
    emitError(UnknownLoc::get(context))
        << "unsupported QIR major version " << major->getZExtValue()
        << "; expected 1 or 2";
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
