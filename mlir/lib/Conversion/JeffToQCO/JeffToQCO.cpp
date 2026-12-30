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

#include "mqt/Conversion/ConversionUtils.h"
#include "mqt/Dialect/CBit/IR/CBitAttributes.h"
#include "mqt/Dialect/CBit/IR/CBitDialect.h"
#include "mqt/Dialect/CBit/IR/CBitOps.h"
#include "mqt/Dialect/MQT/IR/MQTDialect.h"
#include "mqt/Dialect/MQT/IR/QubitLayout.h"
#include "mqt/Dialect/QCO/IR/QCODialect.h"
#include "mqt/Dialect/QCO/IR/QCOInterfaces.h"
#include "mqt/Dialect/QCO/IR/QCOOps.h"
#include "mqt/Dialect/QCO/Transforms/Passes.h"
#include "mqt/Dialect/QTensor/IR/QTensorDialect.h"
#include "mqt/Dialect/QTensor/IR/QTensorOps.h"
#include "mqt/Support/ControlFlow.h"

#include "jeff/Conversion/JeffToNative/JeffToNative.h"
#include "jeff/IR/JeffDialect.h"
#include "jeff/IR/JeffOps.h"
#include "jeff/Translation/Metadata.hpp"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Func/Transforms/FuncConversions.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypeInterfaces.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/OperationSupport.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/Region.h"
#include "mlir/IR/Types.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/Interfaces/ControlFlowInterfaces.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"
#include "mlir/Transforms/DialectConversion.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/SaveAndRestore.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <type_traits>
#include <utility>

namespace mlir {

using namespace qco;

#define GEN_PASS_DEF_JEFFTOQCO
#include "mqt/Conversion/JeffToQCO/JeffToQCO.h.inc"

/// Layout indices are exact nonnegative i64 integers in both representations.
static std::optional<int64_t> layoutIndex(const llvm::json::Value& value) {
  auto index = value.getAsUINT64();
  if (!index || !std::in_range<int64_t>(*index)) {
    return std::nullopt;
  }
  return static_cast<int64_t>(*index);
}

static FailureOr<DictionaryAttr> decodeLayout(ModuleOp moduleOp,
                                              StringRef text) {
  auto parsed = llvm::json::parse(text);
  if (!parsed) {
    return moduleOp.emitError()
           << "invalid mqt.layout JSON: " << llvm::toString(parsed.takeError());
  }
  const auto* object = parsed->getAsObject();
  if (object == nullptr) {
    return moduleOp.emitError("mqt.layout requires a JSON object");
  }
  Builder builder(moduleOp.getContext());
  NamedAttrList fields;
  for (const auto& [key, value] : *object) {
    if (key == "input_count") {
      auto count = layoutIndex(value);
      if (!count) {
        return moduleOp.emitError(
            "mqt.layout input_count requires a nonnegative i64");
      }
      fields.set(key, builder.getI64IntegerAttr(*count));
      continue;
    }
    const auto* array = value.getAsArray();
    if (array == nullptr ||
        (key != "initial" && key != "routing" && key != "sites")) {
      return moduleOp.emitError()
             << "invalid mqt.layout field: " << StringRef(key);
    }
    SmallVector<int64_t> indices;
    for (const auto& element : *array) {
      auto index = layoutIndex(element);
      if (!index) {
        return moduleOp.emitError() << "mqt.layout " << StringRef(key)
                                    << " requires nonnegative i64 entries";
      }
      indices.push_back(*index);
    }
    fields.set(key, builder.getDenseI64ArrayAttr(indices));
  }
  auto attr = fields.getDictionary(moduleOp.getContext());
  if (failed(mqt::QubitLayout::fromAttr(
          attr, [&] { return moduleOp.emitError(); }))) {
    return failure();
  }
  return attr;
}

/// Consume layout metadata so a later exchange cannot restore an obsolete
/// layout.
static LogicalResult deserializeLayout(ModuleOp moduleOp, bool discardLayout) {
  auto metadata = jeff::getMetadata(moduleOp.getOperation());
  if (failed(metadata)) {
    return failure();
  }
  if (!*metadata) {
    return success();
  }
  DictionaryAttr layout;
  SmallVector<Attribute> other;
  for (auto entry : *metadata) {
    auto fields = cast<DictionaryAttr>(entry);
    if (fields.getAs<StringAttr>("name").getValue() != mqt::kLayoutAttr) {
      other.push_back(entry);
      continue;
    }
    if (layout) {
      return moduleOp.emitError("duplicate mqt.layout metadata");
    }
    auto text = jeff::deserializeTextMetadata(
        moduleOp.getLoc(), fields.getAs<DenseI8ArrayAttr>("value"));
    if (failed(text)) {
      return failure();
    }
    auto decoded = decodeLayout(moduleOp, text->getValue());
    if (failed(decoded)) {
      return failure();
    }
    layout = *decoded;
  }
  if (layout) {
    if (!discardLayout) {
      moduleOp->setAttr(mqt::kLayoutAttr, layout);
    }
    return jeff::setMetadata(moduleOp.getOperation(),
                             ArrayAttr::get(moduleOp.getContext(), other));
  }
  return success();
}

/// Restore input names from `jeff` text metadata.
static LogicalResult deserializeInputNames(func::FuncOp function) {
  const auto key = mqt::MQTDialect::InputNameAttrHelper::getNameStr();
  for (auto argument : function.getArguments()) {
    auto metadata = jeff::getMetadata(argument);
    if (failed(metadata)) {
      return failure();
    }
    if (!*metadata) {
      continue;
    }
    for (auto entry : *metadata) {
      auto fields = cast<DictionaryAttr>(entry);
      if (fields.getAs<StringAttr>("name").getValue() != key) {
        continue;
      }
      auto name = jeff::deserializeTextMetadata(
          argument.getLoc(), fields.getAs<DenseI8ArrayAttr>("value"));
      if (failed(name)) {
        return failure();
      }
      function.setArgAttr(argument.getArgNumber(), key, *name);
    }
  }
  return success();
}

/// Lower an allocation in place, preserving a physical site when present.
static LogicalResult importAllocation(IRRewriter& rewriter,
                                      jeff::QubitAllocOp op, Block& entryBlock,
                                      DenseSet<int64_t>& claimedSites) {
  auto metadata = jeff::getMetadata(op.getOperation());
  if (failed(metadata)) {
    return failure();
  }
  std::optional<int64_t> site;
  if (*metadata) {
    for (auto entry : *metadata) {
      auto fields = cast<DictionaryAttr>(entry);
      if (fields.getAs<StringAttr>("name").getValue() != "mqt.static_site") {
        continue;
      }
      if (op->getBlock() != &entryBlock) {
        return op.emitError(
            "static sites require an allocation in the program entry block");
      }
      auto text = jeff::deserializeTextMetadata(
          op.getLoc(), fields.getAs<DenseI8ArrayAttr>("value"));
      if (failed(text)) {
        return failure();
      }
      int64_t id = 0;
      if (text->getValue().getAsInteger(10, id) || id < 0) {
        return op.emitError(
            "mqt.static_site requires a nonnegative decimal i64");
      }
      if (site) {
        return op.emitError(
            "multiple mqt.static_site entries on one allocation");
      }
      if (!claimedSites.insert(id).second) {
        return op.emitError() << "duplicate static site " << id;
      }
      site = id;
    }
  }
  if (site) {
    rewriter.replaceOpWithNewOp<StaticOp>(op, *site);
  } else {
    rewriter.replaceOpWithNewOp<AllocOp>(op);
  }
  return success();
}

/// Build the ordinary gate directly or wrap it in QCO's canonical
/// ctrl { pow { inv { ... } } } order.
static LogicalResult replaceGate(IRRewriter& rewriter, Operation* op,
                                 StringRef name, ValueRange targets,
                                 ValueRange params, ValueRange controls,
                                 bool adjoint, uint8_t power,
                                 bool reverse = false) {
  auto loc = op->getLoc();
  auto build = [&](ValueRange qubits) {
    OperationState state(loc, name);
    state.addOperands(qubits);
    state.addOperands(params);
    state.addTypes(qubits.getTypes());
    return rewriter.create(state)->getResults();
  };
  if (!reverse && !adjoint && power == 1 && controls.empty()) {
    rewriter.replaceOp(op, build(targets));
    return success();
  }
  auto inverted = [&](ValueRange qubits) -> SmallVector<Value> {
    if (!adjoint) {
      return build(qubits);
    }
    return InvOp::create(rewriter, loc, qubits, build).getQubitsOut();
  };
  auto raised = [&](ValueRange qubits) -> SmallVector<Value> {
    if (power == 1) {
      return inverted(qubits);
    }
    return PowOp::create(rewriter, loc, qubits, static_cast<double>(power),
                         inverted)
        .getQubitsOut();
  };
  auto controlled = [&](ValueRange qubits) {
    if (controls.empty()) {
      return raised(qubits);
    }
    auto ctrl = CtrlOp::create(rewriter, loc, controls, qubits, raised);
    // jeff returns the targets first. QCO returns the controls first.
    SmallVector<Value> results(ctrl.getTargetsOut());
    llvm::append_range(results, ctrl.getControlsOut());
    return results;
  };
  if (reverse) {
    // Reverse the target pair outside any modifiers, keeping controls in order.
    auto results = controlled({targets[1], targets[0]});
    std::swap(results[0], results[1]);
    rewriter.replaceOp(op, results);
  } else {
    rewriter.replaceOp(op, controlled(targets));
  }
  return success();
}

template <typename Gate, typename JeffOp>
static LogicalResult importGate(IRRewriter& rewriter, JeffOp op,
                                bool reverse = false) {
  constexpr auto numTargets = Gate::getNumTargets();
  constexpr auto numParams = Gate::getNumParams();
  if constexpr (std::is_same_v<JeffOp, jeff::CustomOp>) {
    if (op.getNumTargets() != numTargets || op.getNumParams() != numParams) {
      return op.emitOpError(
          "custom gate has the wrong number of targets or parameters");
    }
  }
  auto operands = op->getOperands();
  // Custom and Pauli gates encode parameters after the controls.
  auto params = (std::is_same_v<JeffOp, jeff::CustomOp> ||
                 std::is_same_v<JeffOp, jeff::PPROp>)
                    ? operands.take_back(numParams)
                    : operands.slice(numTargets, numParams);
  return replaceGate(
      rewriter, op, Gate::getOperationName(), operands.take_front(numTargets),
      params, op.getInCtrlQubits(), op.getIsAdjoint(), op.getPower(), reverse);
}

/// Scalar qubits already follow SSA use-def chains in both dialects.
static LogicalResult importQubitOp(IRRewriter& rewriter, Operation* op) {
  if (isa<jeff::QubitFreeOp, jeff::QubitFreeZeroOp>(op)) {
    rewriter.replaceOpWithNewOp<SinkOp>(op, op->getOperand(0));
  } else if (isa<jeff::QubitMeasureOp>(op)) {
    auto measure = MeasureOp::create(rewriter, op->getLoc(), op->getOperand(0));
    SinkOp::create(rewriter, op->getLoc(), measure.getQubitOut());
    rewriter.replaceOp(op, measure.getResult());
  } else if (isa<jeff::QubitMeasureNDOp>(op)) {
    rewriter.replaceOpWithNewOp<MeasureOp>(op, op->getOperand(0));
  } else if (isa<jeff::QubitResetOp>(op)) {
    rewriter.replaceOpWithNewOp<ResetOp>(op, op->getOperand(0));
  } else {
    auto custom = dyn_cast<jeff::CustomOp>(op);
    if (custom && custom.getName() == "barrier" && custom.getParams().empty()) {
      return replaceGate(rewriter, op, BarrierOp::getOperationName(),
                         custom.getInTargetQubits(), {},
                         custom.getInCtrlQubits(), custom.getIsAdjoint(),
                         custom.getPower());
    }
    auto ppr = dyn_cast<jeff::PPROp>(op);
#define JEFF_GATE(QCO, JEFF)                                                   \
  if (auto gate = dyn_cast<jeff::JEFF##Op>(op)) {                              \
    return importGate<QCO##Op>(rewriter, gate);                                \
  }
#define JEFF_CUSTOM(QCO)                                                       \
  if (custom && custom.getName() == QCO##Op::getBaseSymbol()) {                \
    return importGate<QCO##Op>(rewriter, custom);                              \
  }
#define JEFF_PPR(QCO, P, Q)                                                    \
  if (ppr && ppr.getPauliGates() == ArrayRef<int32_t>({P, Q})) {               \
    return importGate<QCO##Op>(rewriter, ppr);                                 \
  }                                                                            \
  if ((P) != (Q) && ppr && ppr.getPauliGates() == ArrayRef<int32_t>({Q, P})) { \
    return importGate<QCO##Op>(rewriter, ppr, /*reverse=*/true);               \
  }
#include "mqt/Conversion/JeffGates.def"
    return op->emitOpError("unsupported jeff gate");
  }
  return success();
}

/// Reuse the induction variable of an imported `jeff.for` for indexing.
///
/// The loop bounds fit in i32, so converting through i32 preserves the value.
static Value toIndex(Location loc, Value value,
                     ConversionPatternRewriter& rewriter) {
  if (auto cast = value.getDefiningOp<UnrealizedConversionCastOp>();
      cast && cast.getNumOperands() == 1 && value.getType().isInteger(32)) {
    auto input = cast.getOperand(0);
    if (input.getType().isIndex() && scf::getForInductionVarOwner(input)) {
      return input;
    }
  }
  return rewriter.createOrFold<arith::IndexCastOp>(loc, rewriter.getIndexType(),
                                                   value);
}

/// Resolve the entry point by its index in the function table.
static FailureOr<func::FuncOp> getEntryPoint(ModuleOp moduleOp) {
  auto entryPointAttr = moduleOp->getAttrOfType<IntegerAttr>("jeff.entrypoint");
  if (!entryPointAttr || !entryPointAttr.getType().isUnsignedInteger()) {
    return moduleOp.emitError(
        "requires an unsigned integer 'jeff.entrypoint' attribute");
  }
  auto entryPoint = entryPointAttr.getUInt();

  for (auto [index, function] :
       llvm::enumerate(moduleOp.getOps<func::FuncOp>())) {
    if (index == entryPoint) {
      return function;
    }
  }
  return moduleOp.emitError(
      "'jeff.entrypoint' function index is out of bounds");
}

/// Checks if a type is a linear type
static bool isLinearType(Type t) {
  return isa<QubitType, jeff::QubitType, jeff::QuregType>(t);
}

/// QCO returns borrowed wires last. Preserve the relative order of both
/// classical and quantum results, including their attributes and call uses.
template <typename Op>
static void normalizeResults(Op op, IRRewriter& rewriter) {
  auto types = op.getResultTypes();
  const auto classical = [](Type type) { return !isLinearType(type); };
  if (std::is_partitioned(types.begin(), types.end(), classical)) {
    return;
  }
  auto order = llvm::to_vector(llvm::seq(op.getNumResults()));
  std::ranges::stable_partition(
      order, [&](unsigned i) { return classical(types[i]); });
  const auto reorder = [&](auto values) {
    return llvm::map_to_vector(order, [&](unsigned i) { return values[i]; });
  };
  if (auto attrs = op.getResAttrsAttr()) {
    op.setResAttrsAttr(rewriter.getArrayAttr(reorder(attrs)));
  }
  if constexpr (std::is_same_v<Op, func::FuncOp>) {
    op.setType(rewriter.getFunctionType(op.getArgumentTypes(), reorder(types)));
    op.walk([&](func::ReturnOp ret) {
      ret->setOperands(reorder(ret.getOperands()));
    });
  } else {
    rewriter.setInsertionPoint(op);
    auto* call = rewriter.clone(*op);
    SmallVector<Value> results(order.size());
    for (auto [result, index] : llvm::zip_equal(call->getResults(), order)) {
      result.setType(types[index]);
      results[index] = result;
    }
    rewriter.replaceOp(op, results);
  }
}

/// Returns the CBit type represented by a static one-dimensional i1 tensor.
static cbit::RegisterType getCBitType(Type type) {
  const auto tensorType = dyn_cast<RankedTensorType>(type);
  if (!tensorType || tensorType.getRank() != 1 || tensorType.isDynamicDim(0) ||
      tensorType.getShape()[0] <= 0 ||
      !tensorType.getElementType().isInteger(1)) {
    return {};
  }
  return cbit::RegisterType::get(type.getContext(), tensorType.getShape()[0]);
}

/// Classical arrays use reference storage internally, not implicit outputs.
static Type getClassicalStorageType(Type type) {
  if (auto reg = getCBitType(type)) {
    return reg;
  }
  auto tensor = dyn_cast<RankedTensorType>(type);
  if (tensor && tensor.getRank() == 1 && tensor.hasStaticShape() &&
      (isa<IntegerType>(tensor.getElementType()) ||
       tensor.getElementType().isF32() || tensor.getElementType().isF64())) {
    return MemRefType::get(tensor.getShape(), tensor.getElementType());
  }
  return {};
}

/// Value-based function interfaces retain tensors throughout the conversion.
static Type getClassicalStorageType(Type type, const TypeConverter* converter) {
  auto converted = converter->convertType(type);
  return isa_and_nonnull<cbit::RegisterType, MemRefType>(converted) ? converted
                                                                    : Type{};
}

/// Earlier reads and static length queries need no snapshot.
///
/// Follow the array through region arguments and results. A read of a
/// forwarded value must also precede the update.
static bool needsArrayCopy(OpOperand& operand, Operation* update) {
  if (operand.get().hasOneUse()) {
    return false;
  }
  // Reads may intervene between forwarding and writing in the same block.
  // Across regions and on backedges, stop at the local transfer.
  auto* boundary = operand.getOwner();
  if (boundary->getBlock() == update->getBlock() &&
      boundary->isBeforeInBlock(update)) {
    boundary = update;
  }
  llvm::SmallSetVector<Value, 8> pending;
  pending.insert(operand.get());
  for (size_t i = 0; i < pending.size(); ++i) {
    for (auto& use : pending[i].getUses()) {
      auto* user = use.getOwner();
      if (&use == &operand ||
          isa<jeff::IntArrayLengthOp, jeff::FloatArrayLengthOp>(user)) {
        continue;
      }
      auto* ancestor = boundary->getBlock()->findAncestorOpInBlock(*user);
      if (ancestor == nullptr || !ancestor->isBeforeInBlock(boundary)) {
        return true;
      }
      if (isa<jeff::IntArrayGetIndexOp, jeff::FloatArrayGetIndexOp>(user)) {
        continue;
      }
      auto successors = mqt::forwardedSuccessors(use);
      if (successors.empty()) {
        return true;
      }
      pending.insert_range(successors);
    }
  }
  return false;
}

/// Recreate an immutable initializer instead of copying its mutable storage.
static bool rematerializeArrayLiteral(OpOperand& operand) {
  auto* literal = operand.get().getDefiningOp();
  if (isa_and_nonnull<jeff::IntArrayConst1Op>(literal)) {
    // A standalone update can copy the entire register with a read and
    // write. Rebuilding the literal would emit a store for every set bit.
    if (isa<jeff::IntArraySetIndexOp>(operand.getOwner())) {
      return false;
    }
  } else if (!isa_and_nonnull<jeff::IntArrayZeroOp, jeff::FloatArrayZeroOp,
                              jeff::IntArrayConst8Op, jeff::IntArrayConst16Op,
                              jeff::IntArrayConst32Op, jeff::IntArrayConst64Op,
                              jeff::FloatArrayConst32Op,
                              jeff::FloatArrayConst64Op>(literal)) {
    return false;
  }
  OpBuilder builder(literal);
  operand.set(builder.clone(*literal)->getResult(0));
  return true;
}

/// Move the body and keep only the operands required by the new terminator.
template <typename YieldOpType>
static void moveBody(Block* oldBlock, Block* newBlock, ValueRange args,
                     ArrayRef<unsigned> yieldIndices,
                     ConversionPatternRewriter& rewriter) {
  auto* oldTerminator = oldBlock->getTerminator();
  rewriter.mergeBlocks(oldBlock, newBlock, args);
  rewriter.setInsertionPoint(oldTerminator);
  auto yields = llvm::map_to_vector(yieldIndices, [&](unsigned index) {
    return rewriter.getRemappedValue(oldTerminator->getOperand(index));
  });

  if constexpr (std::is_same_v<YieldOpType, scf::ConditionOp>) {
    auto condition = rewriter.getRemappedValue(oldTerminator->getOperand(0));
    rewriter.replaceOpWithNewOp<YieldOpType>(oldTerminator, condition, yields);
  } else {
    rewriter.replaceOpWithNewOp<YieldOpType>(oldTerminator, yields);
  }
}

/// Moves a region from a `jeff` operation to a QCO/SCF operation
template <typename YieldOpType>
static void moveRegion(Region& source, Region& dest,
                       ConversionPatternRewriter& rewriter,
                       const TypeConverter* typeConverter, ValueRange inValues,
                       ArrayRef<unsigned> yieldIndices,
                       ArrayRef<bool> capturedArguments = {}) {
  auto* oldBlock = &source.back();
  auto* newBlock = &dest.emplaceBlock();
  SmallVector<Value> args;
  args.reserve(inValues.size());
  for (auto [oldArg, adapted] :
       llvm::zip_equal(oldBlock->getArguments(), inValues)) {
    if (isLinearType(oldArg.getType()) ||
        (!capturedArguments.empty() &&
         !getClassicalStorageType(oldArg.getType(), typeConverter) &&
         !capturedArguments[oldArg.getArgNumber()])) {
      auto newArg = newBlock->addArgument(
          typeConverter->convertType(oldArg.getType()), oldArg.getLoc());
      args.push_back(newArg);
    } else {
      args.push_back(adapted);
    }
  }

  moveBody<YieldOpType>(oldBlock, newBlock, args, yieldIndices, rewriter);
}

using ArrayWorklist = llvm::SmallSetVector<OpOperand*, 8>;

/// Trace a single array through the incoming edges of `jeff` control flow.
static bool addArraySources(Value value, ArrayWorklist& pending) {
  auto arg = dyn_cast<BlockArgument>(value);
  auto* owner = arg ? arg.getOwner()->getParentOp() : value.getDefiningOp();
  auto branch = dyn_cast<RegionBranchOpInterface>(owner);
  if (!branch) {
    return false;
  }
  auto dest =
      arg ? RegionSuccessor(arg.getParentRegion()) : RegionSuccessor(owner);
  const auto index =
      mqt::getForwardedIndex(value, branch.getSuccessorInputs(dest));
  if (!index) {
    return false;
  }
  SmallVector<RegionBranchPoint> predecessors;
  branch.getPredecessors(dest, predecessors);
  for (auto point : predecessors) {
    auto operands = branch.getSuccessorOperands(point, dest);
    pending.insert(operands.slice(*index, 1).getBase());
  }
  return !predecessors.empty();
}

/// Stop at earlier writes, which already have their own copy if needed.
static OpOperand* findSharedArrayUse(OpOperand& update) {
  ArrayWorklist pending;
  pending.insert(&update);
  for (size_t i = 0; i < pending.size(); ++i) {
    auto& use = *pending[i];
    if (needsArrayCopy(use, update.getOwner())) {
      if (use.getOwner()->isAncestor(update.getOwner()) &&
          rematerializeArrayLiteral(use)) {
        continue;
      }
      return &use;
    }
    addArraySources(use.get(), pending);
  }
  return nullptr;
}

/// Resolve the reference represented by a forwarded or updated classical array.
static Value forwardedRegister(Block& block, unsigned index, ValueRange inputs,
                               ConversionPatternRewriter& rewriter) {
  // Every path must reach the same storage.
  ArrayWorklist pending;
  pending.insert(&block.getTerminator()->getOpOperand(index));
  Value storage;
  for (size_t i = 0; i < pending.size(); ++i) {
    auto current = pending[i]->get();
    auto arg = dyn_cast<BlockArgument>(current);
    Value reference;
    if (arg && arg.getOwner() == &block) {
      reference = inputs[arg.getArgNumber()];
    } else if (auto* update = current.getDefiningOp();
               isa_and_nonnull<jeff::IntArraySetIndexOp,
                               jeff::FloatArraySetIndexOp>(update)) {
      pending.insert(&update->getOpOperand(0));
      continue;
    } else if (addArraySources(current, pending)) {
      continue;
    } else if (!arg) {
      reference = rewriter.getRemappedValue(current);
    }
    if (!reference ||
        !isa<cbit::RegisterType, MemRefType>(reference.getType()) ||
        (storage && storage != reference)) {
      return {};
    }
    storage = reference;
  }
  return storage;
}

/// Keep the entire initializer so export can recover a literal or zero array.
static void materializeArray(Operation* op, MemRefType type,
                             DenseElementsAttr elements,
                             ConversionPatternRewriter& rewriter) {
  auto array = memref::AllocaOp::create(rewriter, op->getLoc(), type);
  auto constant = arith::ConstantOp::create(rewriter, op->getLoc(), elements);
  bufferization::MaterializeInDestinationOp::create(
      rewriter, op->getLoc(), Type{}, constant, array,
      /*restrict=*/false, /*writable=*/true);
  rewriter.replaceOp(op, array);
}

namespace {

/// Converts jeff.int_array_const1 to cbit.alloc + cbit.store
struct ConvertJeffIntArrayConst1OpToCBit final
    : OpConversionPattern<jeff::IntArrayConst1Op> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(jeff::IntArrayConst1Op op, OpAdaptor /*adaptor*/,
                  ConversionPatternRewriter& rewriter) const override {
    const auto registerType = getCBitType(op.getType());
    if (!registerType) {
      return failure();
    }
    auto reg = cbit::AllocOp::create(rewriter, op.getLoc(), registerType,
                                     cbit::Initialization::Zero);
    Value trueValue;
    for (const auto [i, bit] : llvm::enumerate(op.getInArray())) {
      if (!bit) {
        continue;
      }
      if (!trueValue) {
        trueValue = arith::ConstantIntOp::create(rewriter, op.getLoc(), 1, 1);
      }
      auto index = arith::ConstantIndexOp::create(rewriter, op.getLoc(),
                                                  static_cast<int64_t>(i));
      cbit::StoreOp::create(rewriter, op.getLoc(), trueValue, reg, index);
    }
    rewriter.replaceOp(op, reg);
    return success();
  }
};

/// Materialize numeric literals in local storage.
template <typename ConstOp>
struct ConvertJeffArrayConst final : OpConversionPattern<ConstOp> {
  using OpConversionPattern<ConstOp>::OpConversionPattern;
  using typename OpConversionPattern<ConstOp>::OpAdaptor;

  LogicalResult
  matchAndRewrite(ConstOp op, OpAdaptor,
                  ConversionPatternRewriter& rewriter) const override {
    auto type = dyn_cast_or_null<MemRefType>(
        this->getTypeConverter()->convertType(op.getType()));
    if (!type) {
      return failure();
    }
    materializeArray(
        op, type,
        DenseElementsAttr::get(op.getType(), op.getInArrayAttr().asArrayRef()),
        rewriter);
    return success();
  }
};

template <typename CreateOp>
struct ConvertJeffArrayCreate final : OpConversionPattern<CreateOp> {
  using OpConversionPattern<CreateOp>::OpConversionPattern;
  using typename OpConversionPattern<CreateOp>::OpAdaptor;

  LogicalResult
  matchAndRewrite(CreateOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter& rewriter) const override {
    auto type = getClassicalStorageType(op.getType(), this->getTypeConverter());
    if (!type || op.getType().getDimSize(0) !=
                     static_cast<int64_t>(adaptor.getInArray().size())) {
      return failure();
    }
    Value array;
    if (auto reg = dyn_cast<cbit::RegisterType>(type)) {
      array = cbit::AllocOp::create(rewriter, op.getLoc(), reg,
                                    cbit::Initialization::Zero);
    } else {
      array = memref::AllocaOp::create(rewriter, op.getLoc(),
                                       cast<MemRefType>(type));
    }
    for (auto [index, value] : llvm::enumerate(adaptor.getInArray())) {
      if (isa<cbit::RegisterType>(type) && getConstantIntValue(value) == 0) {
        continue;
      }
      auto offset =
          arith::ConstantIndexOp::create(rewriter, op.getLoc(), index);
      if (isa<cbit::RegisterType>(type)) {
        cbit::StoreOp::create(rewriter, op.getLoc(), value, array, offset);
      } else {
        memref::StoreOp::create(rewriter, op.getLoc(), value, array,
                                offset.getResult());
      }
    }
    rewriter.replaceOp(op, array);
    return success();
  }
};

template <typename LengthOp>
struct ConvertJeffArrayLength final : OpConversionPattern<LengthOp> {
  using OpConversionPattern<LengthOp>::OpConversionPattern;
  using typename OpConversionPattern<LengthOp>::OpAdaptor;

  LogicalResult
  matchAndRewrite(LengthOp op, OpAdaptor,
                  ConversionPatternRewriter& rewriter) const override {
    auto type = cast<RankedTensorType>(op.getInArray().getType());
    if (!type.hasStaticShape()) {
      return failure();
    }
    rewriter.replaceOpWithNewOp<arith::ConstantIntOp>(op, type.getDimSize(0),
                                                      32);
    return success();
  }
};

/// Convert zero-initialized arrays to classical storage.
template <typename ZeroOp>
struct ConvertJeffArrayZero final : OpConversionPattern<ZeroOp> {
  using OpConversionPattern<ZeroOp>::OpConversionPattern;
  using typename OpConversionPattern<ZeroOp>::OpAdaptor;

  LogicalResult
  matchAndRewrite(ZeroOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter& rewriter) const override {
    auto storageType =
        getClassicalStorageType(op.getType(), this->getTypeConverter());
    if (!storageType && !op.getType().hasStaticShape()) {
      return failure();
    }
    const auto length = getConstantIntValue(adaptor.getLength());
    if (!length || *length != op.getType().getDimSize(0)) {
      return rewriter.notifyMatchFailure(
          op, "array length must match its static result width");
    }
    if (auto reg = dyn_cast_or_null<cbit::RegisterType>(storageType)) {
      rewriter.replaceOpWithNewOp<cbit::AllocOp>(op, reg,
                                                 cbit::Initialization::Zero);
      return success();
    }
    auto elements = DenseElementsAttr::get(
        op.getType(), rewriter.getZeroAttr(op.getType().getElementType()));
    if (auto type = dyn_cast_or_null<MemRefType>(storageType)) {
      materializeArray(op, type, elements, rewriter);
    } else {
      rewriter.replaceOpWithNewOp<arith::ConstantOp>(op, elements);
    }
    return success();
  }
};

/// Convert array updates in place unless the old SSA value remains live.
template <typename SetOp>
struct ConvertJeffArraySet final : OpConversionPattern<SetOp> {
  using typename OpConversionPattern<SetOp>::OpAdaptor;
  ConvertJeffArraySet(TypeConverter& converter, MLIRContext* context,
                      const DenseSet<Operation*>& shared)
      : OpConversionPattern<SetOp>(converter, context, PatternBenefit(2)),
        shared(shared) {}
  const DenseSet<Operation*>& shared;

  LogicalResult
  matchAndRewrite(SetOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter& rewriter) const override {
    auto reg = adaptor.getInArray();
    if (!isa<cbit::RegisterType, MemRefType>(reg.getType())) {
      return failure();
    }
    auto index = toIndex(op.getLoc(), adaptor.getIndex(), rewriter);
    if (auto type = dyn_cast<MemRefType>(reg.getType())) {
      if (shared.contains(op)) {
        auto snapshot = memref::AllocaOp::create(rewriter, op.getLoc(), type);
        memref::CopyOp::create(rewriter, op.getLoc(), reg, snapshot);
        reg = snapshot;
      }
      memref::StoreOp::create(rewriter, op.getLoc(), adaptor.getValue(), reg,
                              index);
      rewriter.replaceOp(op, reg);
      return success();
    }
    if (shared.contains(op)) {
      auto type = cast<cbit::RegisterType>(reg.getType());
      auto snapshot = cbit::ReadOp::create(
          rewriter, op.getLoc(),
          rewriter.getIntegerType(static_cast<unsigned>(type.getWidth())), reg);
      reg = cbit::AllocOp::create(rewriter, op.getLoc(), type,
                                  cbit::Initialization::Zero);
      cbit::WriteOp::create(rewriter, op.getLoc(), snapshot, reg);
    }
    cbit::StoreOp::create(rewriter, op.getLoc(), adaptor.getValue(), reg,
                          index);
    rewriter.replaceOp(op, reg);
    return success();
  }
};

/// The schema's right shift is logical, independently of operand signedness.
struct ConvertJeffLogicalShift final : OpConversionPattern<jeff::IntBinaryOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(jeff::IntBinaryOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter& rewriter) const override {
    if (op.getOp() != jeff::IntBinaryOperation::_shr) {
      return failure();
    }
    rewriter.replaceOpWithNewOp<arith::ShRUIOp>(op, adaptor.getA(),
                                                adaptor.getB());
    return success();
  }
};

/// Convert array accesses to classical loads.
template <typename GetOp>
struct ConvertJeffArrayGet final : OpConversionPattern<GetOp> {
  using OpConversionPattern<GetOp>::OpConversionPattern;
  using typename OpConversionPattern<GetOp>::OpAdaptor;

  LogicalResult
  matchAndRewrite(GetOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter& rewriter) const override {
    auto reg = adaptor.getInArray();
    if (!isa<cbit::RegisterType, MemRefType>(reg.getType())) {
      return failure();
    }
    auto index = toIndex(op.getLoc(), adaptor.getIndex(), rewriter);
    if (isa<MemRefType>(reg.getType())) {
      rewriter.replaceOpWithNewOp<memref::LoadOp>(op, reg, index);
    } else {
      rewriter.replaceOpWithNewOp<cbit::LoadOp>(op, op.getType(), reg, index);
    }
    return success();
  }
};

/// Represent the occupied runs on either side of a slice by linear registers.
/// A hole retains its original coordinates until it is filled again.
struct RegisterSlices {
  struct Hole {
    Value start;
    Value length;
    Value prefix;
  };
  DenseMap<Value, SmallVector<Hole>> pending;

  static std::optional<int64_t> sliceConstant(Value value) {
    if (auto literal = value.getDefiningOp<jeff::IntConst32Op>()) {
      return literal.getValAttr().getInt();
    }
    return getConstantIntValue(value);
  }

  // Keep ordinary positional borrows as scalar operations. Only accesses
  // with simultaneously open holes need to agree on using slices.
  struct Group {
    size_t first;
    unsigned open;
  };
  struct Access {
    Operation* op;
    size_t first;
    bool useSlices = false;
  };
  DenseMap<Value, Group> groups;
  SmallVector<Access> accesses;

  static Value lastWire(jeff::QuregExtractIndexOp extract) {
    Value wire = extract->getResult(1);
    while (wire.hasOneUse()) {
      auto gate = dyn_cast<WireOpInterface>(*wire.user_begin());
      if (!gate) {
        break;
      }
      wire = gate.getOutputForInput(wire);
    }
    return wire;
  }

  /// A fresh qubit that refills the hole of a discarded one is a reset of
  /// the discarded wire. This keeps the register a single allocation.
  bool resetInPlace(jeff::QuregInsertIndexOp insert, AllocOp fresh,
                    size_t first, IRRewriter& rewriter) {
    const auto index = sliceConstant(insert.getIndex());
    // Match the latest extraction in this register, even if accesses
    // interleave.
    for (auto access : llvm::reverse(llvm::drop_begin(accesses, first))) {
      if (access.first != first) {
        continue;
      }
      auto source = dyn_cast<jeff::QuregExtractIndexOp>(access.op);
      if (!source || (source.getIndex() != insert.getIndex() &&
                      (!index || index != sliceConstant(source.getIndex())))) {
        continue;
      }
      Value wire = lastWire(source);
      auto* def = wire.getDefiningOp();
      if (!wire.hasOneUse() || !isa<SinkOp>(*wire.user_begin()) ||
          def == nullptr || def->getBlock() != fresh->getBlock() ||
          !def->isBeforeInBlock(fresh)) {
        return false;
      }
      rewriter.eraseOp(*wire.user_begin());
      rewriter.setInsertionPoint(fresh);
      rewriter.replaceOpWithNewOp<ResetOp>(fresh, wire);
      return true;
    }
    return false;
  }

  void collect(Operation* op, IRRewriter& rewriter) {
    auto group = groups.lookup(op->getOperand(0));
    if (group.open == 0) {
      group.first = accesses.size();
    }
    accesses.push_back({.op = op, .first = group.first});
    if (auto insert = dyn_cast<jeff::QuregInsertIndexOp>(op)) {
      auto wire = op->getOperand(2);
      while (auto gate = wire.getDefiningOp<WireOpInterface>()) {
        wire = gate.getInputForOutput(wire);
      }
      if (auto source = wire.getDefiningOp<jeff::QuregExtractIndexOp>()) {
        const auto from = groups.lookup(source.getOutQreg()).first;
        const auto src = sliceConstant(source.getIndex());
        const auto dst = sliceConstant(insert.getIndex());
        if (from != group.first || (src && dst && *src != *dst)) {
          accesses[from].useSlices = true;
          accesses[group.first].useSlices = true;
        }
      } else if (auto fresh = wire.getDefiningOp<AllocOp>();
                 fresh && !resetInPlace(insert, fresh, group.first, rewriter)) {
        accesses[group.first].useSlices = true;
      }
    } else if (!isa<jeff::QuregExtractIndexOp>(op)) {
      accesses[group.first].useSlices = true;
    }
    if (isa<jeff::QuregExtractIndexOp, jeff::QuregExtractSliceOp>(op)) {
      ++group.open;
    } else if (group.open != 0) {
      --group.open;
    }
    groups[op->getResult(0)] = group;
  }

  // A moved qubit stays in its own one-element view. Only expose the
  // scalar when the program actually operates on it.
  static LogicalResult moveWire(jeff::QuregExtractIndexOp extract, Value part,
                                IRRewriter& rewriter) {
    Value wire = lastWire(extract);
    if (!wire.hasOneUse() ||
        !isa<SinkOp, jeff::QuregInsertIndexOp>(*wire.user_begin())) {
      return extract.emitOpError(
          "expected a single insertion or release of the moved qubit");
    }
    auto* user = *wire.user_begin();
    auto loc = extract.getLoc();
    if (wire != extract->getResult(1)) {
      auto zero = arith::ConstantIntOp::create(rewriter, loc, 0, 32);
      auto read = jeff::QuregExtractIndexOp::create(
          rewriter, loc, part.getType(), wire.getType(), part, zero);
      rewriter.replaceAllUsesWith(extract->getResult(1), read->getResult(1));
      rewriter.setInsertionPoint(user);
      part = jeff::QuregInsertIndexOp::create(rewriter, user->getLoc(),
                                              part.getType(), read.getOutQreg(),
                                              zero, wire);
    }
    if (isa<SinkOp>(user)) {
      rewriter.replaceOpWithNewOp<jeff::QuregFreeOp>(user, part);
    } else {
      user->setOperand(2, part);
    }
    return success();
  }

  LogicalResult lower(IRRewriter& rewriter) {
    for (auto access : accesses) {
      if (accesses[access.first].useSlices &&
          failed(lower(access.op, rewriter))) {
        return failure();
      }
    }
    return success();
  }

  LogicalResult lower(Operation* op, IRRewriter& rewriter) {
    auto dynamic =
        jeff::QuregType::get(rewriter.getContext(), ShapedType::kDynamic);
    auto loc = op->getLoc();
    rewriter.setInsertionPoint(op);
    auto tail = op->getOperand(0);
    SmallVector<Hole> holes;
    if (auto it = pending.find(tail); it != pending.end()) {
      holes = std::move(it->second);
      pending.erase(it);
    }
    auto start = op->getOperand(1);
    const auto offset = sliceConstant(start);
    auto one = jeff::QuregType::get(rewriter.getContext(), 1);
    auto type = cast<jeff::QuregType>(op->getResult(0).getType());
    if (isa<jeff::QuregExtractIndexOp, jeff::QuregExtractSliceOp>(op)) {
      auto extract = dyn_cast<jeff::QuregExtractSliceOp>(op);
      Value size =
          extract
              ? op->getOperand(2)
              : arith::ConstantIntOp::create(rewriter, loc, 1, 32).getResult();
      const auto length = sliceConstant(size);
      const auto end = type.getLength();
      if ((offset && *offset < 0) || (length && *length < 0) ||
          (end >= 0 && offset && length && *offset + *length > end)) {
        return op->emitOpError("slice out of range");
      }
      int64_t base = 0;
      auto* pos = holes.begin();
      for (; pos != holes.end(); ++pos) {
        const auto prev = sliceConstant(pos->start);
        const auto width = sliceConstant(pos->length);
        if (!offset || !length || !prev || !width) {
          return op->emitOpError("simultaneous slices require constant bounds");
        }
        if (*offset + *length <= *prev) {
          break;
        }
        base = *prev + *width;
        if (*offset < base) {
          return op->emitOpError("overlapping register slices");
        }
      }
      Value& run = pos == holes.end() ? tail : pos->prefix;
      auto cut = start;
      if (base != 0) {
        cut = arith::ConstantIntOp::create(rewriter, loc, *offset - base, 32);
      }
      auto left =
          jeff::QuregSplitOp::create(rewriter, loc, dynamic, dynamic, run, cut);
      auto right = jeff::QuregSplitOp::create(
          rewriter, loc, extract ? extract.getNewQreg().getType() : one,
          dynamic, left.getOutQregTwo(), size);
      run = right.getOutQregTwo();
      holes.insert(pos, {start, size, left.getOutQregOne()});
      if (extract) {
        rewriter.replaceAllUsesWith(extract.getNewQreg(),
                                    right.getOutQregOne());
      } else if (failed(moveWire(cast<jeff::QuregExtractIndexOp>(op),
                                 right.getOutQregOne(), rewriter))) {
        return failure();
      }
    } else {
      auto* pos = llvm::find_if(holes, [&](const Hole& hole) {
        return start == hole.start ||
               (offset && offset == sliceConstant(hole.start));
      });
      if (pos == holes.end()) {
        return op->emitOpError(
            "expected an empty slice at the insertion position");
      }
      auto slice = op->getOperand(2);
      if (isa<QubitType>(slice.getType())) {
        slice =
            jeff::QuregCreateOp::create(rewriter, loc, one, ValueRange{slice});
      }
      const auto length = sliceConstant(pos->length);
      auto width = cast<jeff::QuregType>(slice.getType()).getLength();
      if (auto split = slice.getDefiningOp<jeff::QuregSplitOp>();
          split && split.getOutQregOne() == slice) {
        width = sliceConstant(split.getIndex()).value_or(width);
      }
      if (length && width >= 0 && *length != width) {
        return op->emitOpError("inserted slice has the wrong length");
      }
      auto prefix =
          jeff::QuregJoinOp::create(rewriter, loc, dynamic, pos->prefix, slice);
      auto* next = holes.erase(pos);
      Value& run = next == holes.end() ? tail : next->prefix;
      run = jeff::QuregJoinOp::create(
          rewriter, loc, holes.empty() ? type : dynamic, prefix, run);
    }
    auto result = op->getResult(0);
    if (!holes.empty()) {
      if (!result.hasOneUse() || result.use_begin()->getOperandNumber() != 0) {
        return op->emitOpError(
            "expected a single continuation for the partial register");
      }
      auto* next = *result.user_begin();
      if (isa<jeff::QuregFreeOp, jeff::QuregFreeZeroOp>(next)) {
        rewriter.setInsertionPoint(next);
        for (auto hole : holes) {
          rewriter.clone(*next)->setOperand(0, hole.prefix);
        }
      } else if (isa<jeff::QuregExtractSliceOp, jeff::QuregInsertSliceOp,
                     jeff::QuregExtractIndexOp, jeff::QuregInsertIndexOp>(
                     next)) {
        pending[tail] = std::move(holes);
      } else {
        return next->emitOpError(
            "restore empty slices before using the register");
      }
    }
    rewriter.replaceAllUsesWith(result, tail);
    rewriter.eraseOp(op);
    return success();
  }
};

/// Converts jeff.qureg_alloc to qtensor.alloc
struct ConvertJeffQuregAllocOpToQCO final
    : OpConversionPattern<jeff::QuregAllocOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(jeff::QuregAllocOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter& rewriter) const override {
    auto sizeValue = getConstantIntValue(adaptor.getNumQubits());
    auto tensorType =
        cast<RankedTensorType>(getTypeConverter()->convertType(op.getType()));
    Value size;
    if (sizeValue.has_value()) {
      size = arith::ConstantOp::create(rewriter, op.getLoc(),
                                       rewriter.getIndexAttr(*sizeValue))
                 .getResult();
    } else {
      size = toIndex(op.getLoc(), adaptor.getNumQubits(), rewriter);
    }
    rewriter.replaceOpWithNewOp<qtensor::AllocOp>(op, tensorType, size);
    return success();
  }
};

/// Register length is a read. Resolve the temporary dimension before checking
/// linearity.
struct ConvertJeffLength final : OpConversionPattern<jeff::QuregLengthOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(jeff::QuregLengthOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter& rewriter) const override {
    auto reg = adaptor.getInQreg();
    auto size = rewriter.createOrFold<tensor::DimOp>(op.getLoc(), reg, 0);
    auto length = rewriter.createOrFold<arith::IndexCastOp>(
        op.getLoc(), rewriter.getI32Type(), size);
    rewriter.replaceOp(op, {reg, length});
    return success();
  }
};

/// Converts jeff.qureg_extract_index to qtensor.extract
struct ConvertJeffQuregExtractIndexOpToQCO final
    : OpConversionPattern<jeff::QuregExtractIndexOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(jeff::QuregExtractIndexOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter& rewriter) const override {
    auto index = toIndex(op.getLoc(), adaptor.getIndex(), rewriter);
    rewriter.replaceOpWithNewOp<qtensor::ExtractOp>(op, adaptor.getInQreg(),
                                                    index);
    return success();
  }
};

/// Converts jeff.qureg_insert_index to qtensor.insert
struct ConvertJeffQuregInsertIndexOpToQCO final
    : OpConversionPattern<jeff::QuregInsertIndexOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(jeff::QuregInsertIndexOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter& rewriter) const override {
    auto index = toIndex(op.getLoc(), adaptor.getIndex(), rewriter);
    rewriter.replaceOpWithNewOp<qtensor::InsertOp>(op, adaptor.getInQubit(),
                                                   adaptor.getInQreg(), index);
    return success();
  }
};

/// The `jeff` split position is an i32, whereas QTensor uses index.
struct ConvertJeffSplit final : OpConversionPattern<jeff::QuregSplitOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(jeff::QuregSplitOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter& rewriter) const override {
    rewriter.replaceOpWithNewOp<qtensor::SplitOp>(
        op, getTypeConverter()->convertType(op.getOutQregOne().getType()),
        getTypeConverter()->convertType(op.getOutQregTwo().getType()),
        adaptor.getInQreg(),
        toIndex(op.getLoc(), adaptor.getIndex(), rewriter));
    return success();
  }
};

/// Map Boolean cases 0 and 1 to else and then. QCO groups classical
/// results before linear ones and captures enclosing storage by reference.
struct ConvertJeffSwitchOpToQCO final : OpConversionPattern<jeff::SwitchOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(jeff::SwitchOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter& rewriter) const override {
    auto cases = op.getBranches();
    if (!op.getSelection().getType().isInteger(1) || cases.empty() ||
        cases.size() > 2) {
      return rewriter.notifyMatchFailure(op, "expected a Boolean switch");
    }
    auto& onFalse = cases.front();
    auto& onTrue = cases.size() == 1 ? op.getDefault() : cases[1];
    if (onFalse.empty() || onTrue.empty()) {
      return rewriter.notifyMatchFailure(op,
                                         "expected a complete Boolean switch");
    }
    auto inValues = adaptor.getInValues();

    SmallVector<Value> qubits;
    for (auto [argument, adapted] :
         llvm::zip_equal(onFalse.getArguments(), inValues)) {
      if (isLinearType(argument.getType())) {
        qubits.push_back(adapted);
      }
    }
    SmallVector<Type> classicalTypes, linearTypes;
    SmallVector<unsigned> classicalIndices, linearIndices;
    SmallVector<Value> results(op.getNumResults());
    for (auto [index, type] : llvm::enumerate(op.getResultTypes())) {
      if (isLinearType(type)) {
        linearTypes.push_back(typeConverter->convertType(type));
        linearIndices.push_back(index);
      } else if (getClassicalStorageType(type, typeConverter)) {
        for (auto* region : {&onFalse, &onTrue}) {
          auto reference =
              forwardedRegister(region->front(), index, inValues, rewriter);
          if (!reference || (results[index] && results[index] != reference)) {
            return rewriter.notifyMatchFailure(
                op,
                "conditional array results must refer to the same enclosing "
                "storage");
          }
          results[index] = reference;
        }
      } else {
        classicalTypes.push_back(typeConverter->convertType(type));
        classicalIndices.push_back(index);
      }
    }
    if (linearTypes.size() != qubits.size()) {
      return rewriter.notifyMatchFailure(op,
                                         "conditional quantum allocations and "
                                         "deallocations are not supported");
    }
    auto qcoIf = IfOp::create(rewriter, op.getLoc(), classicalTypes,
                              linearTypes, adaptor.getSelection(), qubits);
    SmallVector<unsigned> yielded = classicalIndices;
    llvm::append_range(yielded, linearIndices);
    moveRegion<YieldOp>(onFalse, qcoIf.getElseRegion(), rewriter, typeConverter,
                        inValues, yielded);
    moveRegion<YieldOp>(onTrue, qcoIf.getThenRegion(), rewriter, typeConverter,
                        inValues, yielded);
    for (auto [index, result] : llvm::zip_equal(yielded, qcoIf.getResults())) {
      results[index] = result;
    }
    rewriter.replaceOp(op, results);

    return success();
  }
};

/// Capture unchanged classical inputs directly.
///
/// Quantum wires remain explicit even when the body forwards them unchanged.
struct ConvertJeffForOpToQCO final : OpConversionPattern<jeff::ForOp> {
  ConvertJeffForOpToQCO(TypeConverter& converter, MLIRContext* context,
                        Value& inductionVar)
      : OpConversionPattern(converter, context), inductionVar_(inductionVar) {}
  Value& inductionVar_;

  LogicalResult
  matchAndRewrite(jeff::ForOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter& rewriter) const override {
    auto& body = op.getBody().front();
    // Account for the induction variable when mapping body arguments.
    SmallVector<Value> inputs(1);
    llvm::append_range(inputs, adaptor.getInValues());
    SmallVector<Value> inits;
    SmallVector<unsigned> carried;
    for (auto [index, input, arg, yielded] : llvm::enumerate(
             adaptor.getInValues(), body.getArguments().drop_front(),
             body.getTerminator()->getOperands())) {
      if (yielded == arg && !isLinearType(arg.getType())) {
        continue;
      }
      if (isa<MemRefType>(input.getType())) {
        if (forwardedRegister(body, index, inputs, rewriter) != input) {
          return rewriter.notifyMatchFailure(
              op, "for array results must update the same enclosing storage");
        }
        continue;
      }
      inits.push_back(input);
      carried.push_back(index);
    }
    const auto setCarried = [&](ValueRange values) {
      for (auto [index, value] : llvm::zip_equal(carried, values)) {
        inputs[index + 1] = value;
      }
    };
    auto loc = op.getLoc();

    auto start = toIndex(loc, adaptor.getStart(), rewriter);
    auto stop = toIndex(loc, adaptor.getStop(), rewriter);
    auto step = toIndex(loc, adaptor.getStep(), rewriter);

    auto scfFor = scf::ForOp::create(
        rewriter, loc, start, stop, step, inits,
        [&](OpBuilder& builder, Location, Value iv, ValueRange iterArgs) {
          auto arg = body.getArgument(0);
          if (arg.use_empty()) {
            inputs.front() = iv;
          } else if (arg.getType().isInteger(32)) {
            llvm::SaveAndRestore guard(inductionVar_, iv);
            inputs.front() = rewriter.getRemappedValue(iv);
          } else {
            inputs.front() =
                arith::IndexCastOp::create(builder, loc, arg.getType(), iv);
          }
          setCarried(iterArgs);
          moveBody<scf::YieldOp>(&body, builder.getInsertionBlock(), inputs,
                                 carried, rewriter);
        });
    setCarried(scfFor.getResults());
    rewriter.replaceOp(op, ArrayRef(inputs).drop_front());
    return success();
  }
};

/// Drop invariant captures from the loop signature. The condition and
/// backedge can forward different tuples, so track their indices separately.
struct ConvertJeffWhileOpToQCO final : OpConversionPattern<jeff::WhileOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(jeff::WhileOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter& rewriter) const override {
    auto inValues = adaptor.getInValues();

    SmallVector<Value> inits;
    SmallVector<unsigned> yieldIndices, conditionIndices;
    auto& before = op.getBefore().front();
    auto& after = op.getAfter().front();
    SmallVector<bool> capturedInputs(inValues.size(), false);
    SmallVector<bool> capturedOutputs(op.getNumResults(), false);
    SmallVector<Value> results(op.getNumResults());
    for (auto [index, input] : llvm::enumerate(before.getArguments())) {
      if (isLinearType(input.getType()) ||
          getClassicalStorageType(input.getType(), typeConverter)) {
        continue;
      }
      auto afterArgument =
          dyn_cast<BlockArgument>(after.getTerminator()->getOperand(index));
      if (!afterArgument || afterArgument.getOwner() != &after) {
        continue;
      }
      const auto output = afterArgument.getArgNumber();
      if (before.getTerminator()->getOperand(output + 1) == input) {
        capturedInputs[index] = true;
        capturedOutputs[output] = true;
        results[output] = inValues[index];
      }
    }
    for (auto [index, argument, adapted] :
         llvm::enumerate(before.getArguments(), inValues)) {
      if (!getClassicalStorageType(argument.getType(), typeConverter) &&
          !capturedInputs[index]) {
        inits.push_back(adapted);
        yieldIndices.push_back(index);
      }
    }
    SmallVector<Type> outTypes;
    for (auto [index, type] : llvm::enumerate(op.getResultTypes())) {
      if (getClassicalStorageType(type, typeConverter)) {
        results[index] =
            forwardedRegister(before, index + 1, inValues, rewriter);
        if (!results[index]) {
          return rewriter.notifyMatchFailure(
              op, "while array exit value must refer to enclosing storage");
        }
      } else if (!capturedOutputs[index]) {
        outTypes.push_back(typeConverter->convertType(type));
        conditionIndices.push_back(index + 1);
      }
    }
    for (auto [index, input] : llvm::enumerate(before.getArguments())) {
      if (getClassicalStorageType(input.getType(), typeConverter) &&
          forwardedRegister(after, index, results, rewriter) !=
              inValues[index]) {
        return rewriter.notifyMatchFailure(
            op, "while array backedge must update the same enclosing storage");
      }
    }
    auto scfWhile =
        scf::WhileOp::create(rewriter, op.getLoc(), outTypes, inits);
    for (auto [index, result] :
         llvm::zip_equal(conditionIndices, scfWhile.getResults())) {
      results[index - 1] = result;
    }
    // Each region has its own argument tuple; storage references remain
    // captures.
    moveRegion<scf::ConditionOp>(op.getBefore(), scfWhile.getBefore(), rewriter,
                                 typeConverter, inValues, conditionIndices,
                                 capturedInputs);
    moveRegion<scf::YieldOp>(op.getAfter(), scfWhile.getAfter(), rewriter,
                             typeConverter, results, yieldIndices,
                             capturedOutputs);
    rewriter.replaceOp(op, results);

    return success();
  }
};

/// Convert types from `jeff` to QCO.
///
/// Converts `!jeff.qubit` to `!qco.qubit` and `!jeff.qureg` to
/// `!tensor<?x!qco.qubit>`.
class JeffToQCOTypeConverter final : public TypeConverter {
public:
  explicit JeffToQCOTypeConverter(MLIRContext* ctx, bool preserveArrayValues) {
    addConversion([](Type type) { return type; });

    addConversion([ctx](jeff::QubitType /*type*/) -> Type {
      return QubitType::get(ctx);
    });

    addConversion([ctx](jeff::QuregType type) -> Type {
      return RankedTensorType::get({type.getLength()}, QubitType::get(ctx));
    });

    addConversion([preserveArrayValues](RankedTensorType type) -> Type {
      if (preserveArrayValues && !getCBitType(type)) {
        return type;
      }
      if (const auto registerType = getClassicalStorageType(type)) {
        return registerType;
      }
      return type;
    });
  }
};

/// Pass for converting `jeff` operations to QCO operations
struct JeffToQCO final : impl::JeffToQCOBase<JeffToQCO> {
  using JeffToQCOBase::JeffToQCOBase;

protected:
  void runOnOperation() override {
    MLIRContext* context = &getContext();
    auto moduleOp = getOperation();
    auto entryPoint = getEntryPoint(moduleOp);
    if (failed(entryPoint)) {
      signalPassFailure();
      return;
    }

    if (!llvm::hasSingleElement(entryPoint->getBody()) ||
        !isa<func::ReturnOp>(entryPoint->getBody().front().getTerminator())) {
      entryPoint->emitError("jeff-to-QCO conversion requires a single-block "
                            "entry function ending in func.return");
      signalPassFailure();
      return;
    }

    // Arrays crossing function boundaries must not expose stack storage.
    const bool preserveArrayValues = llvm::any_of(
        moduleOp.getOps<func::FuncOp>(), [](func::FuncOp function) {
          const auto isArrayValue = [](Type type) {
            return isa<RankedTensorType>(type) && !getCBitType(type);
          };
          return llvm::any_of(function.getArgumentTypes(), isArrayValue) ||
                 llvm::any_of(function.getResultTypes(), isArrayValue);
        });
    JeffToQCOTypeConverter typeConverter(context, preserveArrayValues);
    DenseSet<Operation*> sharedArrayUpdates;
    DenseSet<int64_t> claimedSites;
    size_t quantumAllocations = 0;
    bool hasRegisterLength = false;
    RegisterSlices slices;
    IRRewriter rewriter(context);
    auto sourceQubit = jeff::QubitType::get(context);
    auto qubit = QubitType::get(context);
    // Lower scalar wires in SSA order while checking array ownership.
    const auto convert = [&](Operation* operation) -> WalkResult {
      if (isa<jeff::QubitOperation>(operation)) {
        rewriter.setInsertionPoint(operation);
        if (auto alloc = dyn_cast<jeff::QubitAllocOp>(operation)) {
          ++quantumAllocations;
          if (failed(importAllocation(rewriter, alloc,
                                      entryPoint->getBody().front(),
                                      claimedSites))) {
            return WalkResult::interrupt();
          }
        } else if (failed(importQubitOp(rewriter, operation))) {
          return WalkResult::interrupt();
        }
        return WalkResult::skip();
      }
      if (isa<jeff::QuregExtractSliceOp, jeff::QuregInsertSliceOp,
              jeff::QuregExtractIndexOp, jeff::QuregInsertIndexOp>(operation)) {
        slices.collect(operation, rewriter);
      }
      hasRegisterLength |= isa<jeff::QuregLengthOp>(operation);
      if (isa<jeff::QuregAllocOp>(operation)) {
        ++quantumAllocations;
      }
      if (isa<func::FuncOp, func::CallOp, jeff::QuregExtractIndexOp,
              jeff::SwitchOp, jeff::ForOp, jeff::WhileOp>(operation)) {
        convertBoundaryTypes(operation, sourceQubit, qubit);
        if (auto call = dyn_cast<func::CallOp>(operation)) {
          normalizeResults(call, rewriter);
          return WalkResult::skip();
        }
      } else if (!isa<jeff::QuregInsertIndexOp, jeff::QuregCreateOp,
                      jeff::YieldOp, func::ReturnOp>(operation) &&
                 (llvm::is_contained(operation->getOperandTypes(), qubit) ||
                  llvm::any_of(operation->getResultTypes(),
                               llvm::IsaPred<jeff::QubitType>))) {
        operation->emitOpError("unsupported operation on a jeff qubit");
        return WalkResult::interrupt();
      }
      const auto hasDeclaredLength =
          TypeSwitch<Operation*, bool>(operation)
              .Case<jeff::IntArrayConst1Op, jeff::IntArrayConst8Op,
                    jeff::IntArrayConst16Op, jeff::IntArrayConst32Op,
                    jeff::IntArrayConst64Op, jeff::FloatArrayConst32Op,
                    jeff::FloatArrayConst64Op>([](auto constant) {
                return std::cmp_equal(constant.getInArray().size(),
                                      constant.getType().getDimSize(0));
              })
              .Default(true);
      if (!hasDeclaredLength) {
        operation->emitError(
            "array element count must match its static result width");
        return WalkResult::interrupt();
      }
      if (auto create = dyn_cast<jeff::IntArrayCreateOp>(operation);
          create && getCBitType(create.getType())) {
        if (llvm::any_of(create.getInArray().getTypes(),
                         [](Type type) { return !type.isInteger(1); })) {
          create.emitError("CBit arrays require i1 elements");
          return WalkResult::interrupt();
        }
        if (std::cmp_not_equal(create.getInArray().size(),
                               create.getType().getDimSize(0))) {
          create.emitError("CBit array element count must match its static "
                           "result width");
          return WalkResult::interrupt();
        }
      }
      if (!isa<jeff::IntArraySetIndexOp, jeff::FloatArraySetIndexOp>(
              operation)) {
        return WalkResult::advance();
      }
      auto& array = operation->getOpOperand(0);
      auto storage =
          getClassicalStorageType(array.get().getType(), &typeConverter);
      auto* shared = storage ? findSharedArrayUse(array) : nullptr;
      if (!shared) {
        return WalkResult::advance();
      }
      auto loop = operation->getParentOfType<jeff::ForOp>();
      if (loop && !loop->isProperAncestor(shared->getOwner())) {
        return operation->emitError(
            "live old array values across jeff control flow are not supported");
      }
      if (operation->getParentOfType<jeff::SwitchOp, jeff::WhileOp>() ||
          (loop && isa<MemRefType>(storage))) {
        return operation->emitError("live old array values inside this jeff "
                                    "control-flow region are not supported");
      }
      sharedArrayUpdates.insert(operation);
      return WalkResult::advance();
    };
    if (moduleOp->walk<WalkOrder::PreOrder>(convert).wasInterrupted() ||
        failed(slices.lower(rewriter))) {
      return signalPassFailure();
    }
    if (!claimedSites.empty() && claimedSites.size() != quantumAllocations) {
      moduleOp.emitError("cannot mix static and dynamic qubit allocations");
      signalPassFailure();
      return;
    }
    ConversionTarget target(*context);
    RewritePatternSet patterns(context);

    for (auto function : moduleOp.getOps<func::FuncOp>()) {
      if (failed(deserializeInputNames(function))) {
        signalPassFailure();
        return;
      }
      if (function == *entryPoint) {
        function.setPublic();
        mqt::setEntryPoint(function);
        continue;
      }
      if (llvm::any_of(function.getArgumentTypes(), [&](Type type) {
            return isa<cbit::RegisterType, MemRefType>(
                typeConverter.convertType(type));
          })) {
        function.emitError("classical register arguments in helper functions "
                           "are not supported");
        signalPassFailure();
        return;
      }
      // A jeff module is a complete program with one external entry point.
      function.setPrivate();
      normalizeResults(function, rewriter);
    }

    target.addIllegalDialect<jeff::JeffDialect>();
    target.addLegalDialect<cbit::CBitDialect, QCODialect,
                           qtensor::QTensorDialect, arith::ArithDialect,
                           bufferization::BufferizationDialect,
                           math::MathDialect, tensor::TensorDialect,
                           scf::SCFDialect, memref::MemRefDialect>();

    target.addDynamicallyLegalOp<func::FuncOp>([&](func::FuncOp op) {
      return typeConverter.isSignatureLegal(op.getFunctionType()) &&
             typeConverter.isLegal(&op.getBody());
    });
    target.addDynamicallyLegalOp<func::CallOp, func::ReturnOp>(
        [&](Operation* op) { return typeConverter.isLegal(op); });

    // Only the new induction variable needs an i32 view. Loop-carried
    // indices retain their type, even if they come from an enclosing loop.
    Value inductionVar;
    TypeConverter loopConverter = typeConverter;
    loopConverter.addConversion(
        [&inductionVar, context](Value value) -> std::optional<Type> {
          if (value != inductionVar) {
            return std::nullopt;
          }
          return IntegerType::get(context, 32);
        });
    loopConverter.addTargetMaterialization(
        [](OpBuilder& builder, IntegerType type, ValueRange inputs,
           Location loc) -> Value {
          if (inputs.size() != 1 || !inputs.front().getType().isIndex()) {
            return {};
          }
          return arith::IndexCastOp::create(builder, loc, type, inputs.front());
        });
    patterns.add<ConvertJeffForOpToQCO>(loopConverter, context, inductionVar);
    jeff::populateJeffToNativeConversionPatterns(patterns);
    populateFunctionOpInterfaceTypeConversionPattern<func::FuncOp>(
        patterns, typeConverter);
    populateReturnOpTypeConversionPattern(patterns, typeConverter);
    populateCallOpTypeConversionPattern(patterns, typeConverter);
    patterns.add<ConvertJeffArraySet<jeff::IntArraySetIndexOp>,
                 ConvertJeffArraySet<jeff::FloatArraySetIndexOp>>(
        typeConverter, context, sharedArrayUpdates);
    patterns.add<ConvertJeffIntArrayConst1OpToCBit>(typeConverter, context,
                                                    PatternBenefit(3));
    patterns.add<ConvertJeffArrayZero<jeff::IntArrayZeroOp>,
                 ConvertJeffArrayZero<jeff::FloatArrayZeroOp>,
                 ConvertJeffLogicalShift,
                 ConvertJeffArrayGet<jeff::IntArrayGetIndexOp>,
                 ConvertJeffArrayGet<jeff::FloatArrayGetIndexOp>,
                 ConvertJeffArrayConst<jeff::IntArrayConst1Op>,
                 ConvertJeffArrayConst<jeff::IntArrayConst8Op>,
                 ConvertJeffArrayConst<jeff::IntArrayConst16Op>,
                 ConvertJeffArrayConst<jeff::IntArrayConst32Op>,
                 ConvertJeffArrayConst<jeff::IntArrayConst64Op>,
                 ConvertJeffArrayConst<jeff::FloatArrayConst32Op>,
                 ConvertJeffArrayConst<jeff::FloatArrayConst64Op>,
                 ConvertJeffArrayCreate<jeff::IntArrayCreateOp>,
                 ConvertJeffArrayCreate<jeff::FloatArrayCreateOp>,
                 ConvertJeffArrayLength<jeff::IntArrayLengthOp>,
                 ConvertJeffArrayLength<jeff::FloatArrayLengthOp>>(
        typeConverter, context, PatternBenefit(2));
    patterns.add<
        ConvertJeffQuregAllocOpToQCO, ConvertJeffQuregExtractIndexOpToQCO,
        ConvertJeffQuregInsertIndexOpToQCO, ConvertJeffSplit, ConvertJeffLength,
        ConvertRegisterOp<jeff::QuregCreateOp, qtensor::FromElementsOp>,
        ConvertRegisterOp<jeff::QuregJoinOp, qtensor::JoinOp>,
        ConvertRegisterOp<jeff::QuregFreeZeroOp, qtensor::DeallocOp>,
        ConvertRegisterOp<jeff::QuregFreeOp, qtensor::DeallocOp>,
        ConvertJeffSwitchOpToQCO, ConvertJeffWhileOpToQCO>(typeConverter,
                                                           context);

    if (applyPartialConversion(moduleOp, target, std::move(patterns))
            .failed()) {
      signalPassFailure();
      return;
    }

    if (failed(deserializeLayout(moduleOp, discardLayout)) ||
        ((hasRegisterLength ||
          !llvm::hasSingleElement(moduleOp.getOps<func::FuncOp>())) &&
         failed(qco::normalizeQuantumReturns(moduleOp)))) {
      return signalPassFailure();
    }
    moduleOp->removeAttr("jeff.entrypoint");
    moduleOp->removeAttr("jeff.strings");
    moduleOp->removeAttr("jeff.tool");
    moduleOp->removeAttr("jeff.toolVersion");
    moduleOp->removeAttr("jeff.version");
    moduleOp->removeAttr("jeff.versionMinor");
    moduleOp->removeAttr("jeff.versionPatch");
  }
};

} // namespace

} // namespace mlir
