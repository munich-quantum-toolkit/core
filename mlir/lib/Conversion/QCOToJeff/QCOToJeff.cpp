/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "mqt/Conversion/QCOToJeff/QCOToJeff.h"

#include "mqt/Conversion/ConversionUtils.h"
#include "mqt/Dialect/CBit/IR/CBitDialect.h"
#include "mqt/Dialect/CBit/IR/CBitOps.h"
#include "mqt/Dialect/MQT/IR/MQTDialect.h"
#include "mqt/Dialect/MQT/IR/QubitLayout.h"
#include "mqt/Dialect/MQT/Transforms/GlobalPhaseNormalization.h"
#include "mqt/Dialect/MQT/Transforms/Passes.h"
#include "mqt/Dialect/MQT/Utils/GatePowering.h"
#include "mqt/Dialect/MQT/Utils/Modifiers.h"
#include "mqt/Dialect/QCO/IR/QCODialect.h"
#include "mqt/Dialect/QCO/IR/QCOOps.h"
#include "mqt/Dialect/QCO/Transforms/Passes.h"
#include "mqt/Dialect/QTensor/IR/QTensorDialect.h"
#include "mqt/Dialect/QTensor/IR/QTensorOps.h"
#include "mqt/Support/IntegerExpressions.h"
#include "mqt/Support/Passes.h"

#include "jeff/Conversion/NativeToJeff/NativeToJeff.h"
#include "jeff/IR/JeffDialect.h"
#include "jeff/IR/JeffOps.h"
#include "jeff/Translation/Metadata.hpp"

#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/Func/Extensions/InlinerExtension.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Func/Transforms/FuncConversions.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypeInterfaces.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/Region.h"
#include "mlir/IR/Types.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"
#include "mlir/Transforms/DialectConversion.h"
#include "mlir/Transforms/FoldUtils.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "mlir/Transforms/RegionUtils.h"

#include "llvm/ADT/APInt.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallBitVector.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/ADT/StringSwitch.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/raw_ostream.h"

#include <cstddef>
#include <cstdint>
#include <iterator>
#include <limits>
#include <numbers>
#include <optional>
#include <string>
#include <type_traits>
#include <utility>

namespace mlir {

using namespace qco;

#define GEN_PASS_DEF_QCOTOJEFF
#include "mqt/Conversion/QCOToJeff/QCOToJeff.h.inc"

constexpr size_t MAX_JEFF_CONTROLS = std::numeric_limits<uint8_t>::max();

/// Fixed contiguous storage can be flattened into jeff's one-dimensional
/// arrays.
static std::optional<int64_t> arraySize(MemRefType type) {
  if (!type.hasStaticShape() || !type.getLayout().isIdentity() ||
      type.getMemorySpace() ||
      !(isa<IntegerType>(type.getElementType()) ||
        type.getElementType().isF32() || type.getElementType().isF64())) {
    return std::nullopt;
  }
  int64_t size = llvm::is_contained(type.getShape(), 0) ? 0 : 1;
  for (auto dimension : type.getShape()) {
    if (dimension > std::numeric_limits<int32_t>::max() ||
        (dimension != 0 &&
         size > std::numeric_limits<int32_t>::max() / dimension)) {
      return std::nullopt;
    }
    size *= dimension;
  }
  return size;
}

/// Create a named `jeff` text metadata entry.
static FailureOr<DictionaryAttr>
createTextMetadata(Location loc, StringRef name, StringRef text) {
  auto payload = jeff::serializeTextMetadata(loc, text);
  if (failed(payload)) {
    return failure();
  }
  Builder builder(loc.getContext());
  return builder.getDictionaryAttr({
      builder.getNamedAttr("name", builder.getStringAttr(name)),
      builder.getNamedAttr("value", *payload),
  });
}

/// Preserve unrelated metadata when replacing a named text entry.
template <typename Owner>
static LogicalResult setTextMetadata(Owner owner, Location loc, StringRef key,
                                     StringRef text) {
  auto existing = jeff::getMetadata(owner);
  if (failed(existing)) {
    return failure();
  }
  auto replacement = createTextMetadata(loc, key, text);
  if (failed(replacement)) {
    return failure();
  }
  SmallVector<Attribute> entries;
  if (*existing) {
    llvm::copy_if(*existing, std::back_inserter(entries), [&](Attribute entry) {
      return cast<DictionaryAttr>(entry).getAs<StringAttr>("name").getValue() !=
             key;
    });
  }
  entries.push_back(*replacement);
  return jeff::setMetadata(owner, ArrayAttr::get(loc.getContext(), entries));
}

/// Store the module layout as JSON in a Cap'n Proto Text payload.
static LogicalResult serializeLayout(ModuleOp moduleOp) {
  auto attr = moduleOp->getAttr(mqt::kLayoutAttr);
  if (!attr) {
    return success();
  }
  auto layout =
      mqt::QubitLayout::fromAttr(attr, [&] { return moduleOp.emitError(); });
  if (failed(layout)) {
    return failure();
  }
  llvm::json::Object object{
      {"initial", layout->initial},
      {"input_count", layout->inputCount},
  };
  if (layout->routing) {
    object["routing"] = *layout->routing;
  }
  if (layout->sites) {
    object["sites"] = *layout->sites;
  }
  std::string text;
  llvm::raw_string_ostream(text) << llvm::json::Value(std::move(object));
  if (failed(setTextMetadata(moduleOp.getOperation(), moduleOp.getLoc(),
                             mqt::kLayoutAttr, text))) {
    return failure();
  }
  moduleOp->removeAttr(mqt::kLayoutAttr);
  return success();
}

/// Encode input names as jeff text metadata.
static LogicalResult serializeInputNames(func::FuncOp function) {
  const auto key = mqt::MQTDialect::InputNameAttrHelper::getNameStr();
  for (auto argument : function.getArguments()) {
    auto name =
        function.getArgAttrOfType<StringAttr>(argument.getArgNumber(), key);
    if (!name) {
      continue;
    }
    if (failed(setTextMetadata(argument, argument.getLoc(), key,
                               name.getValue()))) {
      return failure();
    }
  }
  return success();
}

namespace {

/// Each mutable allocation or captured block argument owns its current array.
/// Region exits return the final array for each mutable capture.
struct ExportState {
  DenseMap<Value, Value> arrays;
  DenseMap<Value, Value> loopStorage;
  DenseMap<Operation*, SmallVector<Value>> captures;

  static bool isStorage(Value value) {
    return isa<cbit::RegisterType, MemRefType>(value.getType());
  }

  static bool readsStorage(Operation* user) {
    return isa<cbit::ReadOp, cbit::LoadOp, memref::LoadOp, func::ReturnOp>(
        user);
  }

  // A dynamic exchange can keep both references live if the loop and all
  // subsequent uses only observe their contents. An unknown use can write
  // through either alias, which value-based arrays cannot represent.
  static bool readOnlyExchange(Operation* op) {
    for (auto& region : op->getRegions()) {
      auto& body = region.front();
      auto* terminator = body.getTerminator();
      // A reference from outside the carried tuple could have other writers.
      if (llvm::any_of(terminator->getOperands(), [&](Value value) {
            auto arg = dyn_cast<BlockArgument>(value);
            return isStorage(value) && (!arg || arg.getOwner() != &body);
          })) {
        return false;
      }
      if (llvm::any_of(body.getArguments(), [&](Value arg) {
            return isStorage(arg) &&
                   llvm::any_of(arg.getUsers(), [&](Operation* user) {
                     return user != terminator && !readsStorage(user);
                   });
          })) {
        return false;
      }
    }
    return llvm::all_of(op->getResults(), [](Value result) {
      return !isStorage(result) ||
             llvm::all_of(result.getUsers(), readsStorage);
    });
  }

  /// A loop can exchange mutable references. Track which result contains
  /// each original allocation so all subsequent uses see its last update.
  LogicalResult trackStorage(Operation* op, ValueRange inputs,
                             const std::optional<APInt>& trips,
                             IRRewriter& rewriter) {
    llvm::SmallDenseSet<Value> storage;
    bool liveAfter = false;
    bool readOnlyAfter = true;
    for (auto input : inputs) {
      if (!isStorage(input)) {
        continue;
      }
      if (!storage.insert(input).second) {
        return op->emitError("jeff cannot carry the same storage twice");
      }
      for (auto* user : input.getUsers()) {
        if (op->isProperAncestor(user)) {
          return op->emitError("jeff cannot capture loop-carried storage");
        }
        auto* owner = op->getBlock()->findAncestorOpInBlock(*user);
        if (owner != nullptr && owner != op && op->isBeforeInBlock(owner)) {
          liveAfter = true;
          readOnlyAfter = readOnlyAfter && readsStorage(user);
        }
      }
    }
    if (storage.empty()) {
      return success();
    }
    if (!trips) {
      if (readOnlyAfter && readOnlyExchange(op)) {
        // Reads can use the returned array directly even when its original
        // allocation depends on the number of iterations.
        for (auto result : op->getResults()) {
          if (isStorage(result)) {
            loopStorage[result] = result;
          }
        }
      } else if (liveAfter) {
        return op->emitError("jeff cannot resolve storage aliases after a "
                             "dynamic loop");
      }
      return success();
    }

    // Follow each cycle once, independent of the number of iterations.
    auto loop = cast<scf::ForOp>(op);
    llvm::SmallBitVector seen(loop.getNumResults());
    SmallVector<unsigned> cycle;
    auto yielded = loop.getBody()->getTerminator()->getOperands();
    for (auto result : loop.getResults()) {
      auto index = result.getResultNumber();
      if (seen.test(index) || !storage.contains(inputs[index])) {
        continue;
      }
      cycle.clear();
      do {
        if (seen.test(index)) {
          return loop.emitError("jeff requires distinct loop-carried storage");
        }
        seen.set(index);
        cycle.push_back(index);
        auto arg = dyn_cast<BlockArgument>(yielded[index]);
        if (!arg || arg.getOwner() != loop.getBody()) {
          return loop.emitError("jeff requires a permutation of loop-carried "
                                "storage");
        }
        index = arg.getArgNumber() - 1;
      } while (index != result.getResultNumber());
      const auto shift = trips->urem(cycle.size());
      for (auto [i, position] : llvm::enumerate(cycle)) {
        auto output = loop.getResult(position);
        auto input = inputs[cycle[(i + shift) % cycle.size()]];
        loopStorage[output] = input;
        rewriter.replaceAllUsesWith(output, input);
      }
    }
    return success();
  }

  /// Make the implicit captures into trailing arguments shared by all
  /// branches. Do this before dialect conversion can detach source blocks.
  void capture(Operation* op, ArrayRef<Region*> regions) {
    auto& inputs = captures[op];
    DenseMap<Value, unsigned> indices;
    for (auto* region : regions) {
      if (region->empty()) {
        continue;
      }
      visitUsedValuesDefinedAbove(*region, *region, [&](OpOperand* use) {
        auto value = use->get();
        auto [it, inserted] = indices.try_emplace(value, inputs.size());
        if (inserted) {
          inputs.push_back(value);
          for (auto* branch : regions) {
            if (!branch->empty()) {
              branch->front().addArgument(value.getType(), value.getLoc());
            }
          }
        }
        use->set(region->front().getArguments().take_back(
            inputs.size())[it->second]);
      });
    }
    for (auto* region : regions) {
      if (!region->empty()) {
        auto& block = region->front();
        auto* terminator = block.getTerminator();
        terminator->insertOperands(
            terminator->getNumOperands(),
            block.getArguments().take_back(inputs.size()));
      }
    }
  }
};

/// Conversion patterns that need the current value of mutable storage.
template <typename OpType>
class StatefulOpConversionPattern : public OpConversionPattern<OpType> {

public:
  StatefulOpConversionPattern(TypeConverter& typeConverter,
                              MLIRContext* context, ExportState* state)
      : OpConversionPattern<OpType>(typeConverter, context), state_(state) {}

  /// Returns the shared lowering state object
  [[nodiscard]] ExportState& getState() const { return *state_; }

private:
  ExportState* state_;
};

} // namespace

/// Encode the whole normalized ctrl/pow/inv chain in one jeff gate.
/// The modifier verifier guarantees positional yields and regionless,
/// memory-effect-free classical support operations.
static LogicalResult exportGate(IRRewriter& rewriter, UnitaryOpInterface root) {
  auto controls = root.getInputControls();
  auto targets = root.getInputTargets();
  if (controls.size() > MAX_JEFF_CONTROLS) {
    return root.emitOpError(
        "control count exceeds the binary jeff gate limit of 255");
  }
  auto gate = root;
  auto unwrap = [&] {
    auto& body = gate->getRegion(0).front();
    gate = mqt::getSoleBodyUnitary<UnitaryOpInterface>(body);
    if (!gate) {
      return failure();
    }
    mqt::hoistSupportingOpsBefore(body, gate, root, rewriter);
    return success();
  };
  if (isa<CtrlOp>(gate) && failed(unwrap())) {
    return root.emitOpError("expected one controlled operation");
  }
  uint8_t power = 1;
  if (auto pow = dyn_cast<PowOp>(gate.getOperation())) {
    const auto exponent = pow.getExponentValue();
    if (!exponent || !mqt::isIntegerExponent(*exponent) || *exponent < 0 ||
        *exponent > std::numeric_limits<uint8_t>::max()) {
      return pow.emitOpError("jeff requires an integer exponent from 0 to 255");
    }
    power = static_cast<uint8_t>(*exponent);
    if (failed(unwrap())) {
      return root.emitOpError("expected one powered operation");
    }
  }
  const bool inverse = isa<InvOp>(gate);
  if (inverse && failed(unwrap())) {
    return root.emitOpError("expected one inverted operation");
  }
  auto loc = gate.getLoc();
  auto params = gate.getParameters();
  const auto count = static_cast<uint8_t>(controls.size());
  auto custom = [&](StringRef name, bool adjoint) -> Operation* {
    return jeff::CustomOp::create(rewriter, loc, targets, controls, params,
                                  count, adjoint, power, name, targets.size(),
                                  params.size());
  };
  auto build = [&]() -> Operation* {
    // Normalize adjoints and U2 to their canonical binary encodings.
    if (isa<SdgOp>(gate)) {
      return jeff::SOp::create(rewriter, loc, targets.front(), controls, count,
                               !inverse, power);
    }
    if (isa<TdgOp>(gate)) {
      return jeff::TOp::create(rewriter, loc, targets.front(), controls, count,
                               !inverse, power);
    }
    if (isa<SXdgOp>(gate)) {
      return custom(SXOp::getBaseSymbol(), !inverse);
    }
    if (isa<U2Op>(gate)) {
      auto theta = jeff::FloatConst64Op::create(
          rewriter, loc, rewriter.getF64FloatAttr(std::numbers::pi / 2));
      return jeff::UOp::create(rewriter, loc, targets.front(), theta, params[0],
                               params[1], controls, count, inverse, power);
    }
    if (isa<BarrierOp>(gate)) {
      return custom("barrier", inverse);
    }
    auto standard = [&]<typename Jeff, size_t... T, size_t... P>(
                        std::index_sequence<T...>,
                        std::index_sequence<P...>) -> Operation* {
      return Jeff::create(rewriter, loc, targets[T]..., params[P]..., controls,
                          count, inverse, power);
    };
#define JEFF_GATE(QCO, JEFF)                                                   \
  if (isa<QCO##Op>(gate)) {                                                    \
    return standard.operator()<jeff::JEFF##Op>(                                \
        std::make_index_sequence<QCO##Op::getNumTargets()>{},                  \
        std::make_index_sequence<QCO##Op::getNumParams()>{});                  \
  }
#define JEFF_CUSTOM(QCO)                                                       \
  if (isa<QCO##Op>(gate)) {                                                    \
    return custom(QCO##Op::getBaseSymbol(), inverse);                          \
  }
#define JEFF_PPR(QCO, P, Q)                                                    \
  if (isa<QCO##Op>(gate)) {                                                    \
    return jeff::PPROp::create(rewriter, loc, targets, controls,               \
                               params.front(), count, inverse, power,          \
                               rewriter.getDenseI32ArrayAttr({P, Q}));         \
  }
#include "mqt/Conversion/JeffGates.def"
    return nullptr;
  };
  auto* result = build();
  if (result == nullptr) {
    return gate.emitOpError(
        "expected a supported gate with normalized modifiers");
  }
  if (controls.empty()) {
    rewriter.replaceOp(root, result->getResults());
  } else {
    SmallVector<Value> ordered(result->getResults().take_back(count));
    llvm::append_range(ordered, result->getResults().drop_back(count));
    rewriter.replaceOp(root, ordered);
  }
  return success();
}

static LogicalResult exportQubits(ModuleOp moduleOp, ExportState& state) {
  IRRewriter rewriter(moduleOp.getContext());
  auto sourceQubit = QubitType::get(moduleOp.getContext());
  auto qubit = jeff::QubitType::get(moduleOp.getContext());
  SmallVector<std::pair<Operation*, std::optional<APInt>>> structuredOps;
  auto result = moduleOp->walk<WalkOrder::PreOrder>([&](Operation* op)
                                                        -> WalkResult {
    rewriter.setInsertionPoint(op);
    if (auto gate = dyn_cast<UnitaryOpInterface>(op);
        gate && !isa<qco::CallOp>(op)) {
      if (failed(exportGate(rewriter, gate))) {
        return WalkResult::interrupt();
      }
    } else if (isa<AllocOp>(op)) {
      rewriter.replaceOpWithNewOp<jeff::QubitAllocOp>(op);
    } else if (auto site = dyn_cast<StaticOp>(op)) {
      auto alloc = jeff::QubitAllocOp::create(rewriter, site.getLoc());
      if (failed(setTextMetadata(alloc.getOperation(), site.getLoc(),
                                 "mqt.static_site",
                                 std::to_string(site.getIndex())))) {
        return WalkResult::interrupt();
      }
      rewriter.replaceOp(op, alloc.getOutQubit());
    } else if (isa<SinkOp>(op)) {
      auto wire = op->getOperand(0);
      if (auto measure = wire.getDefiningOp<jeff::QubitMeasureNDOp>();
          measure && wire.hasOneUse() &&
          measure->getBlock() == op->getBlock()) {
        // Keep the measurement in place. Its classical result may already
        // feed operations between the measurement and the sink.
        rewriter.setInsertionPoint(measure);
        auto result = jeff::QubitMeasureOp::create(rewriter, measure.getLoc(),
                                                   measure.getInQubit());
        rewriter.replaceAllUsesWith(measure.getResult(), result.getResult());
        rewriter.eraseOp(op);
        rewriter.eraseOp(measure);
      } else if (isa_and_nonnull<jeff::QubitResetOp, jeff::QubitAllocOp>(
                     wire.getDefiningOp())) {
        rewriter.replaceOpWithNewOp<jeff::QubitFreeZeroOp>(op, wire);
      } else {
        rewriter.replaceOpWithNewOp<jeff::QubitFreeOp>(op, wire);
      }
    } else if (isa<MeasureOp>(op)) {
      rewriter.replaceOpWithNewOp<jeff::QubitMeasureNDOp>(op,
                                                          op->getOperand(0));
    } else if (isa<ResetOp>(op)) {
      rewriter.replaceOpWithNewOp<jeff::QubitResetOp>(op, op->getOperand(0));
    } else if (isa<func::FuncOp, func::CallOp, qco::CallOp, qtensor::ExtractOp,
                   IfOp, scf::IfOp, scf::ForOp, scf::WhileOp>(op)) {
      if (isa<IfOp, scf::IfOp, scf::ForOp, scf::WhileOp>(op)) {
        // An enclosing capture will replace constant bounds with block
        // arguments. Record the trip count while they are still visible.
        auto loop = dyn_cast<scf::ForOp>(op);
        structuredOps.emplace_back(
            op, loop && llvm::any_of(loop.getInitArgs(), ExportState::isStorage)
                    ? loop.getStaticTripCount()
                    : std::nullopt);
      }
      convertBoundaryTypes(op, sourceQubit, qubit);
      return WalkResult::advance();
    } else {
      return WalkResult::advance();
    }
    return WalkResult::skip();
  });
  if (result.wasInterrupted()) {
    return failure();
  }
  // A later sink can replace a measurement whose bit is used in a region.
  // Collect captures in preorder once all such replacements are complete.
  for (auto& [op, trips] : structuredOps) {
    if (isa<IfOp, scf::IfOp>(op)) {
      state.capture(op, {&op->getRegion(1), &op->getRegion(0)});
    } else if (auto loop = dyn_cast<scf::ForOp>(op)) {
      if (failed(state.trackStorage(op, loop.getInitArgs(), trips, rewriter))) {
        return failure();
      }
      state.capture(op, {&op->getRegion(0)});
    } else {
      if (failed(state.trackStorage(op, cast<scf::WhileOp>(op).getInits(),
                                    trips, rewriter))) {
        return failure();
      }
      state.capture(op, {&op->getRegion(0), &op->getRegion(1)});
    }
  }
  return success();
}

/// Collect the final writes to a bit array if no intermediate value escapes.
///
/// Bound temporary storage by the number of writes even for very wide arrays.
static void compactBits(jeff::IntArraySetIndexOp last) {
  auto type = last.getOutArray().getType();
  if (!type.getElementType().isInteger(1) || !type.hasStaticShape() ||
      (last->hasOneUse() &&
       isa<jeff::IntArraySetIndexOp>(*last->user_begin()))) {
    return;
  }
  const auto width = static_cast<size_t>(type.getDimSize(0));
  SmallVector<jeff::IntArraySetIndexOp> writes;
  Value array = last.getOutArray();
  bool constant = true;
  while (auto set = array.getDefiningOp<jeff::IntArraySetIndexOp>()) {
    auto index = set.getIndex().getDefiningOp<jeff::IntConst32Op>();
    if (!index || index.getVal() >= width ||
        set->getBlock() != last->getBlock() ||
        (set != last && !array.hasOneUse())) {
      return;
    }
    constant &=
        static_cast<bool>(set.getValue().getDefiningOp<jeff::IntConst1Op>());
    writes.push_back(set);
    array = set.getInArray();
  }
  if (!array.getDefiningOp<jeff::IntArrayZeroOp>()) {
    return;
  }
  const auto indexOf = [](jeff::IntArraySetIndexOp op) {
    return op.getIndex().getDefiningOp<jeff::IntConst32Op>().getVal();
  };
  OpBuilder builder(last);
  Value result;
  // Budget 64 bytes per indexed update before building a packed literal.
  if (constant && width <= 512 * writes.size()) {
    SmallVector<bool> bits(width);
    for (auto set : llvm::reverse(writes)) {
      bits[indexOf(set)] =
          set.getValue().getDefiningOp<jeff::IntConst1Op>().getVal();
    }
    result = jeff::IntArrayConst1Op::create(builder, last.getLoc(), type, bits);
  } else if (writes.size() >= width) {
    SmallVector<Value> bits(width);
    for (auto set : llvm::reverse(writes)) {
      bits[indexOf(set)] = set.getValue();
    }
    if (llvm::is_contained(bits, Value{})) {
      return;
    }
    result = jeff::IntArrayCreateOp::create(builder, last.getLoc(), type, bits);
  } else {
    return;
  }
  last.getOutArray().replaceAllUsesWith(result);
  for (auto set : writes) {
    set.erase();
  }
}

/// Populate the binary string and function tables in program order.
static LogicalResult cleanUp(ModuleOp moduleOp, StringRef entryPointName) {
  // Collect names in binary order. A jeff switch visits its false case first.
  SmallVector<StringRef> strings;
  moduleOp.walk([&](jeff::CustomOp op) {
    if (!llvm::is_contained(strings, op.getName())) {
      strings.push_back(op.getName());
    }
  });

  std::optional<uint16_t> entryPoint;
  for (auto [index, function] :
       llvm::enumerate(moduleOp.getOps<func::FuncOp>())) {
    if (index > std::numeric_limits<uint16_t>::max()) {
      return moduleOp.emitError(
          "too many functions for the jeff function table");
    }
    strings.emplace_back(function.getSymName());
    if (function.getSymName() == entryPointName) {
      entryPoint = static_cast<uint16_t>(index);
    }
  }
  if (!entryPoint) {
    return failure();
  }
  if (strings.size() > size_t{std::numeric_limits<uint16_t>::max()} + 1) {
    return moduleOp.emitError("too many strings for the jeff string table");
  }

  OpBuilder builder(moduleOp.getContext());
  auto uint16Type = builder.getIntegerType(16, false);

  moduleOp->setAttr("jeff.entrypoint",
                    builder.getIntegerAttr(uint16Type, *entryPoint));

  moduleOp->setAttr("jeff.strings", builder.getStrArrayAttr(strings));

  moduleOp->setAttr("jeff.tool", builder.getStringAttr("mqt-core"));
  moduleOp->setAttr("jeff.toolVersion",
                    builder.getStringAttr(MQT_CORE_VERSION));

  moduleOp->setAttr("jeff.version", builder.getIntegerAttr(uint16Type, 0));
  moduleOp->setAttr("jeff.versionMinor", builder.getIntegerAttr(uint16Type, 3));
  moduleOp->setAttr("jeff.versionPatch", builder.getIntegerAttr(uint16Type, 0));

  return success();
}

namespace {

/// jeff threads captures through a structured operation as additional inputs
/// and results. The explicit operands and results always come first.
struct RegionValues {
  ExportState& state;
  ConversionPatternRewriter& rewriter;
  const TypeConverter& converter;
  ArrayRef<Value> captures;
  SmallVector<Value> inputs;
  SmallVector<Type> types;

  RegionValues(ExportState& state, ConversionPatternRewriter& rewriter,
               const TypeConverter& converter, Operation* op)
      : state(state), rewriter(rewriter), converter(converter),
        captures(state.captures[op]) {}

  LogicalResult prepare(Operation* op, ValueRange initial) {
    if (failed(converter.convertTypes(op->getResultTypes(), types))) {
      return failure();
    }
    // Explicit loop inputs, like captures, need the latest stored array.
    llvm::append_range(inputs, initial);
    llvm::append_range(inputs, captures);
    for (auto& input : inputs) {
      auto current = state.arrays.lookup(input);
      input = current ? current : rewriter.getRemappedValue(input);
      if (!input) {
        return rewriter.notifyMatchFailure(op, "unknown region input");
      }
    }
    llvm::append_range(
        types, ValueRange(inputs).drop_front(initial.size()).getTypes());
    return success();
  }

  void move(Region& source, Region& dest) const {
    auto& block = dest.emplaceBlock();
    if (source.empty()) {
      for (auto value : ArrayRef(inputs).take_back(captures.size())) {
        block.addArgument(value.getType(), value.getLoc());
      }
      rewriter.setInsertionPointToEnd(&block);
      jeff::YieldOp::create(rewriter, dest.getLoc(), block.getArguments());
      return;
    }
    auto& old = source.front();
    SmallVector<Value> args;
    args.reserve(old.getNumArguments());
    for (auto arg : old.getArguments()) {
      auto converted =
          block.addArgument(converter.convertType(arg.getType()), arg.getLoc());
      args.push_back(converted);
      if (isa<cbit::RegisterType, MemRefType>(arg.getType())) {
        state.arrays[arg] = converted;
      }
    }
    rewriter.mergeBlocks(&old, &block, args);
  }

  void replace(Operation* op, ResultRange results) const {
    for (auto [value, result] :
         llvm::zip_equal(captures, results.take_back(captures.size()))) {
      if (auto found = state.arrays.find(value); found != state.arrays.end()) {
        found->second = result;
      }
    }
    auto explicitResults = results.take_front(op->getNumResults());
    for (auto [value, result] :
         llvm::zip_equal(op->getResults(), explicitResults)) {
      if (auto storage = state.loopStorage.lookup(value)) {
        state.arrays[storage] = result;
      }
    }
    rewriter.replaceOp(op, explicitResults);
  }
};

/// Replace whole-array initialization with the corresponding immutable value.
struct ConvertArrayInitialization final
    : StatefulOpConversionPattern<bufferization::MaterializeInDestinationOp> {
  using StatefulOpConversionPattern::StatefulOpConversionPattern;

  LogicalResult
  matchAndRewrite(bufferization::MaterializeInDestinationOp op,
                  OpAdaptor adaptor,
                  ConversionPatternRewriter& rewriter) const override {
    auto& state = getState();
    auto reg = op.getDest();
    auto type = dyn_cast_or_null<RankedTensorType>(
        getTypeConverter()->convertType(reg.getType()));
    if (!type || adaptor.getSource().getType() != type) {
      return rewriter.notifyMatchFailure(op, "unsupported array initializer");
    }
    state.arrays[reg] = adaptor.getSource();
    rewriter.eraseOp(op);
    return success();
  }
};

/// Read the immutable jeff value at the point where the tensor is formed.
struct ConvertArrayView final
    : StatefulOpConversionPattern<bufferization::ToTensorOp> {
  using StatefulOpConversionPattern::StatefulOpConversionPattern;

  LogicalResult
  matchAndRewrite(bufferization::ToTensorOp op, OpAdaptor,
                  ConversionPatternRewriter& rewriter) const override {
    auto& state = getState();
    auto reg = op.getBuffer();
    auto array = state.arrays.lookup(reg);
    auto type = dyn_cast<RankedTensorType>(op.getResult().getType());
    // jeff flattens local arrays and interprets i1 arrays as bit registers.
    if (!array || !type || type != array.getType() ||
        type.getElementType().isInteger(1)) {
      return op.emitError(
          "jeff array outputs require a one-dimensional array of native-width "
          "integers or floats, excluding bit registers");
    }
    rewriter.replaceOp(op, rewriter.getRemappedValue(array));
    return success();
  }
};

/// jeff array updates produce new values, so a tensor copy needs no storage.
struct ConvertTensorCopy final
    : OpConversionPattern<bufferization::AllocTensorOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(bufferization::AllocTensorOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter& rewriter) const override {
    if (!adaptor.getCopy()) {
      return failure();
    }
    rewriter.replaceOp(op, adaptor.getCopy());
    return success();
  }
};

/// Use the same compact zero array for fresh storage and zero splats.
template <typename AllocOp>
struct ConvertZeroArray final : StatefulOpConversionPattern<AllocOp> {
  using StatefulOpConversionPattern<AllocOp>::StatefulOpConversionPattern;
  using typename StatefulOpConversionPattern<AllocOp>::OpAdaptor;

  LogicalResult
  matchAndRewrite(AllocOp op, OpAdaptor /*adaptor*/,
                  ConversionPatternRewriter& rewriter) const override {
    if constexpr (std::is_same_v<AllocOp, arith::ConstantOp>) {
      auto tensor = dyn_cast<RankedTensorType>(op.getType());
      if (!tensor || !isa<DenseElementsAttr>(op.getValue()) ||
          !(matchPattern(op.getValue(), m_Zero()) ||
            matchPattern(op.getValue(), m_PosZeroFloat()))) {
        return failure();
      }
    }
    auto arrayType = dyn_cast_or_null<RankedTensorType>(
        this->getTypeConverter()->convertType(op.getResult()));
    if (!arrayType || arrayType.getRank() != 1 || !arrayType.hasStaticShape()) {
      return rewriter.notifyMatchFailure(op, "unsupported classical storage");
    }
    auto element = arrayType.getElementType();
    if (!(element.isF32() || element.isF64() || element.isSignlessInteger(1) ||
          element.isSignlessInteger(8) || element.isSignlessInteger(16) ||
          element.isSignlessInteger(32) || element.isSignlessInteger(64))) {
      return failure();
    }
    const auto sizeValue = arrayType.getDimSize(0);
    if (!std::in_range<int32_t>(sizeValue)) {
      return op.emitError("classical array size exceeds the jeff i32 limit");
    }
    auto size = jeff::IntConst32Op::create(
        rewriter, op.getLoc(),
        rewriter.getI32IntegerAttr(static_cast<int32_t>(sizeValue)));
    Value array;
    if (isa<FloatType>(arrayType.getElementType())) {
      array = jeff::FloatArrayZeroOp::create(rewriter, op.getLoc(), arrayType,
                                             size);
    } else {
      array =
          jeff::IntArrayZeroOp::create(rewriter, op.getLoc(), arrayType, size);
    }
    if constexpr (!std::is_same_v<AllocOp, arith::ConstantOp>) {
      this->getState().arrays[op.getResult()] = array;
    }
    rewriter.replaceOp(op, array);
    return success();
  }
};

} // namespace

/// Flatten an access to the original contiguous allocation in row-major order.
static Value arrayIndex(Value reg, ValueRange indices, Location loc,
                        ConversionPatternRewriter& rewriter) {
  if (isa<cbit::RegisterType>(reg.getType())) {
    return indices.front();
  }
  auto type = cast<MemRefType>(reg.getType());
  if (indices.empty()) {
    return {jeff::IntConst32Op::create(rewriter, loc,
                                       rewriter.getI32IntegerAttr(0))};
  }
  Value index = indices.front();
  for (auto [dimension, component] : llvm::enumerate(indices.drop_front())) {
    auto stride = jeff::IntConst32Op::create(
        rewriter, loc,
        rewriter.getI32IntegerAttr(
            static_cast<int32_t>(type.getDimSize(dimension + 1))));
    index = jeff::IntBinaryOp::create(rewriter, loc, index, stride,
                                      jeff::IntBinaryOperation::_mul);
    index = jeff::IntBinaryOp::create(rewriter, loc, index, component,
                                      jeff::IntBinaryOperation::_add);
  }
  return index;
}

namespace {

/// Convert classical stores to jeff array updates.
template <typename StoreOp>
struct ConvertClassicalStoreToJeff final
    : StatefulOpConversionPattern<StoreOp> {
  using StatefulOpConversionPattern<StoreOp>::StatefulOpConversionPattern;
  using typename StatefulOpConversionPattern<StoreOp>::OpAdaptor;

  LogicalResult
  matchAndRewrite(StoreOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter& rewriter) const override {
    auto& state = this->getState();
    auto reg = op->getOperand(1);
    auto array = state.arrays.lookup(reg);
    if (!array) {
      return rewriter.notifyMatchFailure(op, "unknown classical register");
    }
    array = rewriter.getRemappedValue(array);
    auto index = arrayIndex(reg, adaptor.getOperands().drop_front(2),
                            op.getLoc(), rewriter);
    Value updated;
    if (isa<FloatType>(adaptor.getValue().getType())) {
      updated = jeff::FloatArraySetIndexOp::create(rewriter, op.getLoc(),
                                                   array.getType(), array,
                                                   index, adaptor.getValue());
    } else {
      updated = jeff::IntArraySetIndexOp::create(rewriter, op.getLoc(),
                                                 array.getType(), array, index,
                                                 adaptor.getValue());
    }
    state.arrays[reg] = updated;
    rewriter.eraseOp(op);
    return success();
  }
};

/// Convert classical loads to jeff array accesses.
template <typename LoadOp>
struct ConvertClassicalLoadToJeff final : StatefulOpConversionPattern<LoadOp> {
  using StatefulOpConversionPattern<LoadOp>::StatefulOpConversionPattern;
  using typename StatefulOpConversionPattern<LoadOp>::OpAdaptor;

  LogicalResult
  matchAndRewrite(LoadOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter& rewriter) const override {
    auto& state = this->getState();
    auto reg = op->getOperand(0);
    auto array = state.arrays.lookup(reg);
    if (!array) {
      return rewriter.notifyMatchFailure(op, "unknown classical register");
    }
    array = rewriter.getRemappedValue(array);
    auto index = arrayIndex(reg, adaptor.getOperands().drop_front(),
                            op.getLoc(), rewriter);
    auto type = this->getTypeConverter()->convertType(op.getType());
    if (isa<FloatType>(type)) {
      rewriter.replaceOpWithNewOp<jeff::FloatArrayGetIndexOp>(op, type, array,
                                                              index);
    } else {
      rewriter.replaceOpWithNewOp<jeff::IntArrayGetIndexOp>(op, type, array,
                                                            index);
    }
    return success();
  }
};

/// jeff represents ordered greater-than comparisons with swapped operands.
struct ConvertFloatGreaterComparison final
    : OpConversionPattern<arith::CmpFOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(arith::CmpFOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter& rewriter) const override {
    if (op.getPredicate() != arith::CmpFPredicate::OGT &&
        op.getPredicate() != arith::CmpFPredicate::OGE) {
      return failure();
    }
    rewriter.replaceOpWithNewOp<jeff::FloatComparisonOp>(
        op, adaptor.getRhs(), adaptor.getLhs(),
        op.getPredicate() == arith::CmpFPredicate::OGT
            ? jeff::FloatComparisonOperation::_lt
            : jeff::FloatComparisonOperation::_lte);
    return success();
  }
};

} // namespace

/// Integer representation limits belong to this backend, not QC/QCO.
static unsigned nativeIntegerWidth(unsigned width) {
  for (const unsigned candidate : {1U, 8U, 16U, 32U, 64U}) {
    if (width <= candidate) {
      return candidate;
    }
  }
  return 0;
}

static Value integerConstant(OpBuilder& builder, Location loc, IntegerType type,
                             const APInt& value) {
  auto attribute =
      builder.getIntegerAttr(type, value.zextOrTrunc(type.getWidth()));
  switch (type.getWidth()) {
  case 1:
    return jeff::IntConst1Op::create(builder, loc, attribute).getResult();
  case 8:
    return jeff::IntConst8Op::create(builder, loc, attribute).getResult();
  case 16:
    return jeff::IntConst16Op::create(builder, loc, attribute).getResult();
  case 32:
    return jeff::IntConst32Op::create(builder, loc, attribute).getResult();
  case 64:
    return jeff::IntConst64Op::create(builder, loc, attribute).getResult();
  default:
    llvm_unreachable("unsupported jeff integer width");
  }
}

static Value maskInteger(OpBuilder& builder, Location loc, Value value,
                         unsigned width) {
  auto type = cast<IntegerType>(value.getType());
  if (width == type.getWidth()) {
    return value;
  }
  auto mask = integerConstant(builder, loc, type,
                              APInt::getLowBitsSet(type.getWidth(), width));
  return jeff::IntBinaryOp::create(builder, loc, value, mask,
                                   jeff::IntBinaryOperation::_and);
}

/// Extend the sign bit in a promoted representation using (x xor sign) - sign.
static Value signedInteger(OpBuilder& builder, Location loc, Value value,
                           unsigned width) {
  auto type = cast<IntegerType>(value.getType());
  if (width == type.getWidth()) {
    return value;
  }
  auto sign = integerConstant(builder, loc, type,
                              APInt::getOneBitSet(type.getWidth(), width - 1));
  auto biased = jeff::IntBinaryOp::create(builder, loc, value, sign,
                                          jeff::IntBinaryOperation::_xor);
  return jeff::IntBinaryOp::create(builder, loc, biased, sign,
                                   jeff::IntBinaryOperation::_sub);
}

/// Keep reconstructed integers shallow enough for expression-based exporters.
static Value joinBits(OpBuilder& builder, Location loc,
                      SmallVector<Value> bits) {
  while (bits.size() > 1) {
    size_t output = 0;
    for (size_t input = 0; input < bits.size(); input += 2) {
      bits[output++] = input + 1 == bits.size()
                           ? bits[input]
                           : jeff::IntBinaryOp::create(
                                 builder, loc, bits[input], bits[input + 1],
                                 jeff::IntBinaryOperation::_or)
                                 .getResult();
    }
    bits.resize(output);
  }
  return bits.front();
}

/// Cast between native widths and preserve the original integer's sign and
/// mask.
static Value castInteger(OpBuilder& builder, Location loc, Value value,
                         unsigned sourceWidth, IntegerType targetType,
                         unsigned targetWidth, bool signExtend) {
  auto sourceType = cast<IntegerType>(value.getType());
  Value result = value;
  if (signExtend && targetWidth > sourceWidth) {
    result = signedInteger(builder, loc, result, sourceWidth);
  }
  if (sourceType.getWidth() < targetType.getWidth()) {
    if (signExtend) {
      result = jeff::IntExtSOp::create(builder, loc, targetType, result);
    } else if (sourceWidth == 1) {
      // Express a Boolean as 0 or 1 for readers without unsigned extension.
      auto one = integerConstant(builder, loc, targetType, APInt(1, 1));
      auto zero = integerConstant(builder, loc, targetType, APInt(1, 0));
      return jeff::IntSelectOp::create(builder, loc, targetType, value, one,
                                       zero);
    } else {
      result = jeff::IntExtUOp::create(builder, loc, targetType, result);
    }
  } else if (sourceType.getWidth() > targetType.getWidth()) {
    result = jeff::IntTruncOp::create(builder, loc, targetType, result);
  }
  return maskInteger(builder, loc, result, targetWidth);
}

namespace {

struct ConvertCBitReadOpToJeff final
    : StatefulOpConversionPattern<cbit::ReadOp> {
  using StatefulOpConversionPattern::StatefulOpConversionPattern;
  LogicalResult
  matchAndRewrite(cbit::ReadOp op, OpAdaptor,
                  ConversionPatternRewriter& rewriter) const override {
    const auto width = op.getType().getWidth();
    if (width > 64) {
      return op.emitError(
          "jeff supports general integer expressions only up to 64 bits");
    }
    auto& state = getState();
    auto reg = op->getOperand(0);
    auto array = state.arrays.lookup(reg);
    if (!array) {
      return rewriter.notifyMatchFailure(op, "unknown classical register");
    }
    array = rewriter.getRemappedValue(array);
    auto type =
        cast<IntegerType>(getTypeConverter()->convertType(op.getType()));
    auto zero =
        integerConstant(rewriter, op.getLoc(), type, APInt(type.getWidth(), 0));
    SmallVector<Value> bits;
    for (unsigned bit = 0; bit < width; ++bit) {
      auto index = integerConstant(rewriter, op.getLoc(), rewriter.getI32Type(),
                                   APInt(32, bit));
      auto value = jeff::IntArrayGetIndexOp::create(
          rewriter, op.getLoc(), rewriter.getI1Type(), array, index);
      Value selected = value;
      if (width != 1) {
        auto mask = integerConstant(rewriter, op.getLoc(), type,
                                    APInt::getOneBitSet(type.getWidth(), bit));
        selected = jeff::IntSelectOp::create(rewriter, op.getLoc(), type, value,
                                             mask, zero);
      }
      bits.push_back(selected);
    }
    rewriter.replaceOp(op, joinBits(rewriter, op.getLoc(), std::move(bits)));
    return success();
  }
};

struct ConvertCBitWriteOpToJeff final
    : StatefulOpConversionPattern<cbit::WriteOp> {
  using StatefulOpConversionPattern::StatefulOpConversionPattern;
  LogicalResult
  matchAndRewrite(cbit::WriteOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter& rewriter) const override {
    auto& state = getState();
    auto reg = op->getOperand(1);
    auto array = state.arrays.lookup(reg);
    if (!array) {
      return rewriter.notifyMatchFailure(op, "unknown classical register");
    }
    array = rewriter.getRemappedValue(array);
    // Captured scalar operands may already have their promoted jeff width.
    const auto width = static_cast<uint64_t>(
        cast<RankedTensorType>(array.getType()).getDimSize(0));
    if (width > 64) {
      return op.emitError(
          "jeff supports general integer expressions only up to 64 bits");
    }
    auto value = adaptor.getValue();
    auto type = cast<IntegerType>(value.getType());
    auto zero =
        integerConstant(rewriter, op.getLoc(), type, APInt(type.getWidth(), 0));
    for (unsigned bit = 0; bit < width; ++bit) {
      auto mask = integerConstant(rewriter, op.getLoc(), type,
                                  APInt::getOneBitSet(type.getWidth(), bit));
      auto masked = jeff::IntBinaryOp::create(
          rewriter, op.getLoc(), value, mask, jeff::IntBinaryOperation::_and);
      auto isZero =
          jeff::IntComparisonOp::create(rewriter, op.getLoc(), masked, zero,
                                        jeff::IntComparisonOperation::_eq);
      auto one = integerConstant(rewriter, op.getLoc(), rewriter.getI1Type(),
                                 APInt(1, 1));
      auto selected = jeff::IntBinaryOp::create(
          rewriter, op.getLoc(), isZero, one, jeff::IntBinaryOperation::_xor);
      auto index = integerConstant(rewriter, op.getLoc(), rewriter.getI32Type(),
                                   APInt(32, bit));
      array = jeff::IntArraySetIndexOp::create(
          rewriter, op.getLoc(), array.getType(), array, index, selected);
    }
    state.arrays[reg] = array;
    rewriter.eraseOp(op);
    return success();
  }
};

struct ConvertNegFOp final : OpConversionPattern<arith::NegFOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(arith::NegFOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter& rewriter) const override {
    const auto type = op.getType();
    Value minusOne;
    if (type.isF32()) {
      minusOne = jeff::FloatConst32Op::create(rewriter, op.getLoc(),
                                              rewriter.getF32FloatAttr(-1.0));
    } else if (type.isF64()) {
      minusOne = jeff::FloatConst64Op::create(rewriter, op.getLoc(),
                                              rewriter.getF64FloatAttr(-1.0));
    } else {
      return rewriter.notifyMatchFailure(op, "expected scalar f32 or f64");
    }
    // Multiplication flips both signed zeros; subtraction from +0 does not.
    rewriter.replaceOpWithNewOp<jeff::FloatBinaryOp>(
        op, adaptor.getOperand(), minusOne, jeff::FloatBinaryOperation::_mul);
    return success();
  }
};

/// Preserve promoted integer widths and cover gaps in native conversions.
struct ConvertIntegerExpression final : ConversionPattern {
  ConvertIntegerExpression(TypeConverter& converter, MLIRContext* context)
      : ConversionPattern(converter, MatchAnyOpTypeTag(), 10, context) {}
  LogicalResult
  matchAndRewrite(Operation* op, ArrayRef<Value> operands,
                  ConversionPatternRewriter& rewriter) const override {
    if (op->getName().getDialectNamespace() != "arith") {
      return failure();
    }
    if (isa<arith::IndexCastOp, arith::IndexCastUIOp>(op)) {
      auto source = op->getOperand(0).getType();
      auto target = op->getResult(0).getType();
      if (!isa<IntegerType, IndexType>(source) ||
          !isa<IntegerType, IndexType>(target)) {
        return rewriter.notifyMatchFailure(op, "expected scalar index cast");
      }
      auto sourceInteger = dyn_cast<IntegerType>(source);
      auto targetInteger = dyn_cast<IntegerType>(target);
      const auto sourceWidth = sourceInteger ? sourceInteger.getWidth() : 32U;
      const auto targetWidth = targetInteger ? targetInteger.getWidth() : 32U;
      auto targetType =
          cast<IntegerType>(getTypeConverter()->convertType(target));
      // jeff indices are i32; preserve casts to other integer widths.
      rewriter.replaceOp(op, castInteger(rewriter, op->getLoc(), operands[0],
                                         sourceWidth, targetType, targetWidth,
                                         isa<arith::IndexCastOp>(op)));
      return success();
    }
    if (getTypeConverter()->isLegal(op) &&
        !isa<arith::CmpIOp, arith::ExtUIOp, arith::ShRUIOp, arith::ShRSIOp>(
            op)) {
      return failure();
    }
    if (isa<arith::SIToFPOp>(op)) {
      auto sourceType = dyn_cast<IntegerType>(op->getOperand(0).getType());
      if (!sourceType) {
        return failure();
      }
      const auto width = sourceType.getWidth();
      if (width > 64) {
        return op->emitError(
            "jeff supports general integer expressions only up to 64 bits");
      }
      auto value = signedInteger(rewriter, op->getLoc(), operands[0], width);
      rewriter.replaceOpWithNewOp<jeff::IntToFloatSOp>(
          op, op->getResult(0).getType(), value);
      return success();
    }
    if (isa<arith::SelectOp>(op) && isa<IntegerType>(operands[1].getType())) {
      rewriter.replaceOpWithNewOp<jeff::IntSelectOp>(
          op, operands[1].getType(), operands[0], operands[1], operands[2]);
      return success();
    }
    if (op->getNumResults() != 1 ||
        !isa<IntegerType>(op->getResult(0).getType())) {
      return failure();
    }
    auto originalType = cast<IntegerType>(op->getResult(0).getType());
    auto width = originalType.getWidth();
    if (width > 64) {
      return op->emitError(
          "jeff supports general integer expressions only up to 64 bits");
    }
    auto type =
        cast<IntegerType>(getTypeConverter()->convertType(originalType));
    auto loc = op->getLoc();
    if (auto constant = dyn_cast<arith::ConstantOp>(op)) {
      rewriter.replaceOp(
          op,
          integerConstant(rewriter, loc, type,
                          cast<IntegerAttr>(constant.getValue()).getValue()));
      return success();
    }
    if (isa<arith::ExtUIOp, arith::ExtSIOp, arith::TruncIOp>(op)) {
      const auto sourceWidth =
          cast<IntegerType>(op->getOperand(0).getType()).getWidth();
      rewriter.replaceOp(op,
                         castInteger(rewriter, loc, operands[0], sourceWidth,
                                     type, width, isa<arith::ExtSIOp>(op)));
      return success();
    }
    if (isa<arith::FPToSIOp, arith::FPToUIOp>(op)) {
      Value result =
          isa<arith::FPToSIOp>(op)
              ? jeff::FloatToSIntOp::create(rewriter, loc, type, operands[0])
                    .getResult()
              : jeff::FloatToUIntOp::create(rewriter, loc, type, operands[0])
                    .getResult();
      rewriter.replaceOp(op, maskInteger(rewriter, loc, result, width));
      return success();
    }
    if (auto comparison = dyn_cast<arith::CmpIOp>(op)) {
      auto lhs = operands[0];
      auto rhs = operands[1];
      auto predicate = comparison.getPredicate();
      // Zero-extension preserves equality and unsigned ordering. Signed
      // comparisons need adjustment only when the operands were promoted.
      auto sourceType = dyn_cast<IntegerType>(comparison.getLhs().getType());
      using Pred = arith::CmpIPredicate;
      if (predicate == Pred::eq || predicate == Pred::ult ||
          predicate == Pred::ule) {
        return failure();
      }
      const auto unsignedPredicate = mqt::unsignedPredicate(predicate);
      if (unsignedPredicate != predicate) {
        if (!sourceType || nativeIntegerWidth(sourceType.getWidth()) ==
                               sourceType.getWidth()) {
          if (predicate == Pred::slt || predicate == Pred::sle) {
            return failure();
          }
          rewriter.replaceOpWithNewOp<jeff::IntComparisonOp>(
              op, rhs, lhs,
              predicate == Pred::sgt ? jeff::IntComparisonOperation::_ltS
                                     : jeff::IntComparisonOperation::_lteS);
          return success();
        }
        auto operandType = cast<IntegerType>(lhs.getType());
        auto sign =
            integerConstant(rewriter, loc, operandType,
                            APInt::getOneBitSet(operandType.getWidth(),
                                                sourceType.getWidth() - 1));
        lhs = jeff::IntBinaryOp::create(rewriter, loc, lhs, sign,
                                        jeff::IntBinaryOperation::_xor);
        rhs = jeff::IntBinaryOp::create(rewriter, loc, rhs, sign,
                                        jeff::IntBinaryOperation::_xor);
      }
      predicate = unsignedPredicate;
      if (predicate == Pred::ugt || predicate == Pred::uge) {
        std::swap(lhs, rhs);
      }
      auto operation = predicate == Pred::ne ? jeff::IntComparisonOperation::_eq
                       : predicate == Pred::ult || predicate == Pred::ugt
                           ? jeff::IntComparisonOperation::_ltU
                           : jeff::IntComparisonOperation::_lteU;
      Value result =
          jeff::IntComparisonOp::create(rewriter, loc, lhs, rhs, operation);
      if (predicate == Pred::ne) {
        result = jeff::IntBinaryOp::create(
            rewriter, loc, result,
            integerConstant(rewriter, loc, type, APInt(1, 1)),
            jeff::IntBinaryOperation::_xor);
      }
      rewriter.replaceOp(op, result);
      return success();
    }
    auto operation =
        llvm::StringSwitch<std::optional<jeff::IntBinaryOperation>>(
            op->getName().getStringRef())
            .Case("arith.addi", jeff::IntBinaryOperation::_add)
            .Case("arith.subi", jeff::IntBinaryOperation::_sub)
            .Case("arith.muli", jeff::IntBinaryOperation::_mul)
            .Case("arith.divsi", jeff::IntBinaryOperation::_divS)
            .Case("arith.remsi", jeff::IntBinaryOperation::_remS)
            .Case("arith.minsi", jeff::IntBinaryOperation::_minS)
            .Case("arith.maxsi", jeff::IntBinaryOperation::_maxS)
            .Case("arith.shli", jeff::IntBinaryOperation::_shl)
            .Cases({"arith.shrui", "arith.shrsi"},
                   jeff::IntBinaryOperation::_shr)
            .Default(std::nullopt);
    if (!operation) {
      return failure();
    }
    auto lhs = operands[0];
    auto rhs = operands[1];
    if (isa<arith::DivSIOp, arith::RemSIOp, arith::MinSIOp, arith::MaxSIOp>(
            op)) {
      lhs = signedInteger(rewriter, loc, lhs, width);
      rhs = signedInteger(rewriter, loc, rhs, width);
    }
    Value result =
        jeff::IntBinaryOp::create(rewriter, loc, lhs, rhs, *operation);
    if (isa<arith::ShRSIOp>(op)) {
      auto sign = integerConstant(
          rewriter, loc, type, APInt::getOneBitSet(type.getWidth(), width - 1));
      auto signBit = jeff::IntBinaryOp::create(rewriter, loc, lhs, sign,
                                               jeff::IntBinaryOperation::_and);
      auto zero =
          integerConstant(rewriter, loc, type, APInt(type.getWidth(), 0));
      auto nonnegative = jeff::IntComparisonOp::create(
          rewriter, loc, signBit, zero, jeff::IntComparisonOperation::_eq);
      auto ones = integerConstant(rewriter, loc, type,
                                  APInt::getLowBitsSet(type.getWidth(), width));
      auto shiftedMask = jeff::IntBinaryOp::create(
          rewriter, loc, ones, rhs, jeff::IntBinaryOperation::_shr);
      auto fill = jeff::IntBinaryOp::create(rewriter, loc, ones, shiftedMask,
                                            jeff::IntBinaryOperation::_xor);
      auto selected = jeff::IntSelectOp::create(rewriter, loc, type,
                                                nonnegative, zero, fill);
      result = jeff::IntBinaryOp::create(rewriter, loc, result, selected,
                                         jeff::IntBinaryOperation::_or);
    }
    rewriter.replaceOp(op, maskInteger(rewriter, loc, result, width));
    return success();
  }
};

/// Converts qtensor.insert to jeff.qureg_insert_index
struct ConvertQTensorInsertOp final : OpConversionPattern<qtensor::InsertOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(qtensor::InsertOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter& rewriter) const override {
    rewriter.replaceOpWithNewOp<jeff::QuregInsertIndexOp>(
        op, adaptor.getDest(), adaptor.getIndex(), adaptor.getScalar());
    return success();
  }
};

/// Both conditional forms use case 0 for else and case 1 for then.
/// Only qco.if supplies explicit qubit inputs in addition to the captures.
template <typename IfOpType>
struct ConvertIfOpToJeff final : StatefulOpConversionPattern<IfOpType> {
  using StatefulOpConversionPattern<IfOpType>::StatefulOpConversionPattern;
  using typename StatefulOpConversionPattern<IfOpType>::OpAdaptor;
  using StatefulOpConversionPattern<IfOpType>::getTypeConverter;
  using StatefulOpConversionPattern<IfOpType>::getState;

  LogicalResult
  matchAndRewrite(IfOpType op, OpAdaptor adaptor,
                  ConversionPatternRewriter& rewriter) const override {
    auto loc = op.getLoc();

    ValueRange qubits;
    TypeRange classicalTypes = op.getResultTypes();
    if constexpr (std::is_same_v<IfOpType, IfOp>) {
      qubits = op.getQubits();
      classicalTypes = op.getClassicalResults().getTypes();
    }
    RegionValues values(getState(), rewriter, *getTypeConverter(), op);
    if (failed(values.prepare(op, qubits))) {
      return failure();
    }
    auto jeffSwitch = jeff::SwitchOp::create(
        rewriter, loc, values.types, adaptor.getCondition(), values.inputs, 2);

    values.move(op.getElseRegion(), jeffSwitch.getBranches()[0]);
    values.move(op.getThenRegion(), jeffSwitch.getBranches()[1]);

    // The default branch must still match the signature.
    {
      auto* block = &jeffSwitch.getDefault().emplaceBlock();
      for (auto value : values.inputs) {
        block->addArgument(value.getType(), loc);
      }
      OpBuilder::InsertionGuard guard(rewriter);
      rewriter.setInsertionPointToStart(block);
      // Both Boolean cases are explicit, so the default cannot execute.
      SmallVector<Value> defaults;
      for (auto type : classicalTypes) {
        auto converted = getTypeConverter()->convertType(type);
        auto zero = rewriter.getZeroAttr(converted);
        if (!zero) {
          return rewriter.notifyMatchFailure(
              op, "unsupported classical conditional result type");
        }
        defaults.push_back(
            arith::ConstantOp::create(rewriter, loc, converted, zero));
      }
      llvm::append_range(defaults, block->getArguments());
      jeff::YieldOp::create(rewriter, loc, defaults);
    }

    values.replace(op, jeffSwitch.getResults());
    return success();
  }
};

/// Keep the induction variable first and append captures after iter_args.
struct ConvertSCFForOpToJeff final : StatefulOpConversionPattern<scf::ForOp> {
  using StatefulOpConversionPattern::StatefulOpConversionPattern;

  LogicalResult
  matchAndRewrite(scf::ForOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter& rewriter) const override {
    RegionValues values(getState(), rewriter, *getTypeConverter(), op);
    if (failed(values.prepare(op, op.getInitArgs()))) {
      return failure();
    }
    auto jeffFor = jeff::ForOp::create(
        rewriter, op.getLoc(), values.types, adaptor.getLowerBound(),
        adaptor.getUpperBound(), adaptor.getStep(), values.inputs);

    values.move(op.getRegion(), jeffFor.getRegion());

    values.replace(op, jeffFor.getResults());
    return success();
  }
};

/// Both regions thread the same captures after their own argument tuples.
struct ConvertSCFWhileOpToJeff final
    : StatefulOpConversionPattern<scf::WhileOp> {
  using StatefulOpConversionPattern::StatefulOpConversionPattern;

  LogicalResult
  matchAndRewrite(scf::WhileOp op, OpAdaptor,
                  ConversionPatternRewriter& rewriter) const override {
    RegionValues values(getState(), rewriter, *getTypeConverter(), op);
    if (failed(values.prepare(op, op.getInits()))) {
      return failure();
    }
    auto jeffWhile = jeff::WhileOp::create(rewriter, op.getLoc(), values.types,
                                           values.inputs);

    values.move(op.getBefore(), jeffWhile.getBefore());
    values.move(op.getAfter(), jeffWhile.getAfter());

    values.replace(op, jeffWhile.getResults());
    return success();
  }
};

/// Preserve a unitary call as a native jeff function call.
struct ConvertQCOCallToJeff final : OpConversionPattern<qco::CallOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(qco::CallOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter& rewriter) const override {
    SmallVector<Type> results;
    if (failed(
            getTypeConverter()->convertTypes(op.getResultTypes(), results))) {
      return failure();
    }
    auto argAttrs = op.getArgAttrsAttr();
    auto resAttrs = op.getResAttrsAttr();
    auto call = rewriter.replaceOpWithNewOp<func::CallOp>(
        op, op.getCallee(), results, adaptor.getOperands());
    call.setArgAttrsAttr(argAttrs);
    call.setResAttrsAttr(resAttrs);
    return success();
  }
};

/// Region and function exits return the last version of mutable storage.
template <typename Source, typename Target = jeff::YieldOp>
struct ConvertTerminator final : StatefulOpConversionPattern<Source> {
  using StatefulOpConversionPattern<Source>::StatefulOpConversionPattern;
  using typename StatefulOpConversionPattern<Source>::OpAdaptor;

  LogicalResult
  matchAndRewrite(Source op, OpAdaptor adaptor,
                  ConversionPatternRewriter& rewriter) const override {
    auto& arrays = this->getState().arrays;
    SmallVector<Value> values(adaptor.getOperands());
    for (auto [operand, value] : llvm::zip_equal(op->getOperands(), values)) {
      if (auto current = arrays.lookup(operand)) {
        value = rewriter.getRemappedValue(current);
      }
    }
    rewriter.replaceOpWithNewOp<Target>(op, values);
    return success();
  }
};

/// Type converter for QCO-to-jeff conversion
class QCOToJeffTypeConverter final : public TypeConverter {
public:
  explicit QCOToJeffTypeConverter(MLIRContext* ctx) {
    // Identity conversion for all types by default
    addConversion([](Type type) { return type; });

    addConversion([ctx](IntegerType type) -> Type {
      const auto width = nativeIntegerWidth(type.getWidth());
      return width != 0 ? IntegerType::get(ctx, width) : Type{};
    });

    addConversion([ctx](IndexType /*type*/) -> Type {
      return IntegerType::get(ctx, 32);
    });

    addConversion([ctx](QubitType /*type*/) -> Type {
      return jeff::QubitType::get(ctx);
    });

    addConversion([ctx](RankedTensorType type) -> Type {
      if (isa<QubitType>(type.getElementType())) {
        return jeff::QuregType::get(ctx, type.getShape()[0]);
      }
      return type;
    });
    addConversion([](cbit::RegisterType type) -> Type {
      return RankedTensorType::get({type.getWidth()},
                                   IntegerType::get(type.getContext(), 1));
    });
    addConversion([this](MemRefType type) -> Type {
      const auto size = arraySize(type);
      auto element = convertType(type.getElementType());
      return size && element ? RankedTensorType::get({*size}, element) : Type{};
    });
  }
};

} // namespace

/// Keep internal arithmetic at its original width across the jeff entry ABI.
static void promoteEntryIntegers(func::FuncOp entry,
                                 const TypeConverter& converter) {
  const auto promoted = [&](Type type) -> Type {
    return isa<IntegerType>(type) && !converter.isLegal(type)
               ? converter.convertType(type)
               : Type{};
  };
  auto& block = entry.front();
  auto builder = OpBuilder::atBlockBegin(&block);
  for (auto arg : block.getArguments()) {
    auto type = arg.getType();
    if (auto wide = promoted(type)) {
      arg.setType(wide);
      auto trunc = arith::TruncIOp::create(builder, arg.getLoc(), type, arg);
      arg.replaceAllUsesExcept(trunc, trunc);
    }
  }
  auto* ret = block.getTerminator();
  builder.setInsertionPoint(ret);
  for (auto& result : ret->getOpOperands()) {
    if (auto wide = promoted(result.get().getType())) {
      result.set(
          arith::ExtSIOp::create(builder, ret->getLoc(), wide, result.get()));
    }
  }
  entry.setType(FunctionType::get(entry.getContext(), block.getArgumentTypes(),
                                  ret->getOperandTypes()));
}

/// Nested controls combine into one binary gate during lowering.
static bool needsControlDecomposition(CtrlOp op) {
  if (op.getNumQubits() <= MAX_JEFF_CONTROLS) {
    return false;
  }
  auto controls = op.getNumControls();
  auto unitary = mqt::getSoleBodyUnitary<UnitaryOpInterface>(*op.getBody());
  while (unitary && isa<CtrlOp, InvOp, PowOp>(unitary.getOperation())) {
    controls += unitary.getNumControls();
    unitary = mqt::getSoleBodyUnitary<UnitaryOpInterface>(
        unitary->getRegion(0).front());
  }
  return controls > MAX_JEFF_CONTROLS;
}

namespace {

/// Pass for converting QCO operations to jeff operations
struct QCOToJeff final : impl::QCOToJeffBase<QCOToJeff> {
  using QCOToJeffBase::QCOToJeffBase;

  void getDependentDialects(DialectRegistry& registry) const override {
    QCOToJeffBase::getDependentDialects(registry);
    func::registerInlinerExtension(registry);
  }

protected:
  void runOnOperation() override {
    MLIRContext* context = &getContext();
    auto moduleOp = getOperation();
    bool hasRegisters = false;
    bool hasPhase = false;
    bool hasArrays = false;
    bool carriesRegisters = false;
    bool needsFolding = false;
    bool mayNeedControlDecomposition = false;
    const auto preflight = moduleOp.walk([&](Operation* op) {
      hasPhase |= isa<GPhaseOp>(op);
      hasRegisters |= isa<qtensor::AllocOp>(op);
      carriesRegisters |= op->getNumRegions() != 0 &&
                          (llvm::any_of(op->getResultTypes(),
                                        llvm::IsaPred<cbit::RegisterType>) ||
                           llvm::any_of(op->getOperandTypes(),
                                        llvm::IsaPred<cbit::RegisterType>));
      hasArrays |=
          isa<memref::AllocaOp, bufferization::MaterializeInDestinationOp>(op);
      // A circuit with only literal parameters needs constant uniquing,
      // but has no classical expressions to expand or fold.
      needsFolding |= isa<ResetOp>(op) ||
                      (!isa<ModuleOp, arith::ConstantOp>(op) &&
                       !isa_and_nonnull<QCODialect, qtensor::QTensorDialect,
                                        cbit::CBitDialect, func::FuncDialect>(
                           op->getDialect()));
      if (!isa<CtrlOp, InvOp, PowOp>(op)) {
        return WalkResult::advance();
      }
      auto& body = op->getRegion(0).front();
      auto unitary = mqt::getSoleBodyUnitary<UnitaryOpInterface>(body);
      if (!unitary ||
          !llvm::equal(unitary.getInputQubits(), body.getArguments())) {
        op->emitError(
            "jeff conversion requires a single body unitary using every "
            "modifier argument in order; canonicalize or unroll modifiers "
            "before conversion");
        return WalkResult::interrupt();
      }
      if (auto ctrl = dyn_cast<CtrlOp>(op)) {
        mayNeedControlDecomposition |= needsControlDecomposition(ctrl);
      }
      return WalkResult::advance();
    });
    if (preflight.wasInterrupted()) {
      signalPassFailure();
      return;
    }
    if (hasPhase) {
      mqt::normalizeGlobalPhases(moduleOp);
    }
    if (mayNeedControlDecomposition) {
      OpPassManager decomposition(ModuleOp::getOperationName());
      qco::DecomposeMultiControlledOptions options;
      options.minControls = MAX_JEFF_CONTROLS + 1;
      decomposition.addPass(qco::createDecomposeMultiControlled(options));
      if (moduleOp->hasAttr(mqt::TargetEnvAttr::name)) {
        decomposition.addPass(qco::createVerifyTargetConformance());
      }
      if (failed(runPipeline(decomposition, moduleOp))) {
        signalPassFailure();
        return;
      }
    }

    const auto borrowsArray = [](func::FuncOp function) {
      return llvm::any_of(function.getArgumentTypes(),
                          llvm::IsaPred<MemRefType>);
    };
    // jeff arrays have value semantics.
    if (failed(inlineHelpers(moduleOp, *this, getAnalysisManager(),
                             borrowsArray))) {
      return signalPassFailure();
    }

    if (hasArrays) {
      if (moduleOp
              .walk([](bufferization::MaterializeInDestinationOp op) {
                auto constant =
                    op.getSource().getDefiningOp<arith::ConstantOp>();
                auto allocation =
                    op.getDest().getDefiningOp<memref::AllocaOp>();
                if (!constant || !isa<DenseElementsAttr>(constant.getValue()) ||
                    !allocation || !arraySize(allocation.getType())) {
                  op.emitError("jeff array initialization requires a constant "
                               "tensor and contiguous local storage");
                  return WalkResult::interrupt();
                }
                return WalkResult::advance();
              })
              .wasInterrupted()) {
        signalPassFailure();
        return;
      }

      if (failed(mqt::lowerArrayCopies(moduleOp))) {
        signalPassFailure();
        return;
      }
      if (failed(mqt::foldArrayViews(moduleOp))) {
        signalPassFailure();
        return;
      }
    }
    // A forwarded register and the original allocation refer to the same
    // storage. Fold invariant arguments and results before collecting captures.
    if (hasArrays || carriesRegisters) {
      OpPassManager normalization(ModuleOp::getOperationName());
      normalization.addPass(mqt::createStructuredCanonicalizer());
      if (failed(runPipeline(normalization, moduleOp))) {
        signalPassFailure();
        return;
      }
    }
    if (needsFolding &&
        moduleOp
            .walk([](cf::AssertOp op) {
              op.emitError("jeff cannot preserve runtime safety assertions");
              return WalkResult::interrupt();
            })
            .wasInterrupted()) {
      signalPassFailure();
      return;
    }

    needsFolding |= mayNeedControlDecomposition || hasPhase;
    if (needsFolding) {
      RewritePatternSet comparisons(context);
      cbit::populateRegisterComparisonPatterns(comparisons);
      mqt::populateIntegerExpansionPatterns(comparisons);
      if (failed(applyPatternsGreedily(moduleOp, std::move(comparisons),
                                       mqt::localRewriteConfig()))) {
        signalPassFailure();
        return;
      }
    }
    OperationFolder folder(context);
    bool hasStatic = false;
    bool hasDynamic = false;
    const auto validation = moduleOp.walk([&](Operation* op) {
      if (!needsFolding) {
        if (auto constant = dyn_cast<arith::ConstantOp>(op)) {
          folder.insertKnownConstant(constant, constant.getValue());
          return WalkResult::advance();
        }
      }
      hasStatic |= isa<StaticOp>(op);
      hasDynamic |= isa<AllocOp, qtensor::AllocOp>(op);
      if (hasStatic && hasDynamic) {
        op->emitOpError("cannot mix static and dynamic qubit allocation modes "
                        "in QCO program");
        return WalkResult::interrupt();
      }
      if (auto barrier = dyn_cast<BarrierOp>(op);
          barrier &&
          barrier.getNumOperands() > std::numeric_limits<uint8_t>::max()) {
        barrier.emitOpError(
            "target count exceeds the binary jeff barrier limit of 255");
        return WalkResult::interrupt();
      }
      if (!isa_and_nonnull<QCODialect, qtensor::QTensorDialect,
                           func::FuncDialect, scf::SCFDialect>(
              op->getDialect()) &&
          (llvm::any_of(op->getOperandTypes(), llvm::IsaPred<QubitType>) ||
           llvm::any_of(op->getResultTypes(), llvm::IsaPred<QubitType>))) {
        op->emitOpError(
            "cannot convert scalar qubits on this operation to jeff");
        return WalkResult::interrupt();
      }
      if (isa<arith::IndexCastOp, arith::IndexCastUIOp>(op)) {
        for (auto type :
             {op->getOperand(0).getType(), op->getResult(0).getType()}) {
          auto integer = dyn_cast<IntegerType>(type);
          if (integer && integer.getWidth() > 64) {
            op->emitError(
                "jeff supports general integer expressions only up to 64 bits");
            return WalkResult::interrupt();
          }
        }
      }
      if (isa<math::AbsIOp, math::IPowIOp>(op)) {
        auto type = dyn_cast<IntegerType>(op->getResult(0).getType());
        if (type && nativeIntegerWidth(type.getWidth()) != type.getWidth()) {
          op->emitError(
              "jeff requires a native integer width for this operation");
          return WalkResult::interrupt();
        }
      }
      return WalkResult::advance();
    });
    if (validation.wasInterrupted()) {
      signalPassFailure();
      return;
    }
    ConversionTarget target(*context);
    RewritePatternSet patterns(context);
    QCOToJeffTypeConverter typeConverter(context);
    TypeConverter initializationTypeConverter(typeConverter);
    initializationTypeConverter.addConversion(
        [&](Value value) -> std::optional<Type> {
          auto type = dyn_cast<RankedTensorType>(value.getType());
          if (!type) {
            return std::nullopt;
          }
          // Flatten and widen only whole-array initializers, not tensor
          // expressions.
          if (value.use_empty() ||
              !llvm::all_of(value.getUsers(), [](Operation* user) {
                return isa<bufferization::MaterializeInDestinationOp>(user);
              })) {
            return type;
          }
          return typeConverter.convertType(
              MemRefType::get(type.getShape(), type.getElementType()));
        });

    ExportState state;
    StringRef entryPointName;
    for (auto function : moduleOp.getOps<func::FuncOp>()) {
      if (function.isExternal() || !function.getBody().hasOneBlock() ||
          !isa<func::ReturnOp>(function.getBody().front().getTerminator())) {
        function.emitError("jeff export requires single-block definitions "
                           "ending in func.return");
        signalPassFailure();
        return;
      }
      if (mqt::isEntryPoint(function)) {
        entryPointName = function.getSymName();
        promoteEntryIntegers(function, typeConverter);
        mqt::removeEntryPoint(function);
      } else if (borrowsArray(function)) {
        function.emitError("jeff cannot preserve borrowed array helper "
                           "signatures; use private, nonrecursive definitions "
                           "without no_inline");
        signalPassFailure();
        return;
      } else if (llvm::any_of(function.getArgumentTypes(),
                              llvm::IsaPred<cbit::RegisterType>)) {
        function.emitError("classical register arguments in helper functions "
                           "are not supported");
        signalPassFailure();
        return;
      }
      function->removeAttr(mqt::MQTDialect::UnitaryAttrHelper::getNameStr());
      // Input identities and parameter groups still need the MQT name.
      if (failed(serializeInputNames(function))) {
        signalPassFailure();
        return;
      }
    }

    if (hasRegisters) {
      scalarizeLocalRegisters(moduleOp);
    }
    if (failed(serializeLayout(moduleOp)) ||
        failed(exportQubits(moduleOp, state))) {
      signalPassFailure();
      return;
    }

    // Configure conversion target
    target.addIllegalDialect<cbit::CBitDialect, QCODialect,
                             qtensor::QTensorDialect, arith::ArithDialect,
                             math::MathDialect, tensor::TensorDialect,
                             bufferization::BufferizationDialect,
                             scf::SCFDialect, memref::MemRefDialect>();
    target.addLegalDialect<jeff::JeffDialect>();
    target.addIllegalOp<LLVM::FshlOp, LLVM::FshrOp>();

    target.addDynamicallyLegalOp<func::FuncOp>([&](func::FuncOp op) {
      return typeConverter.isSignatureLegal(op.getFunctionType()) &&
             typeConverter.isLegal(&op.getBody());
    });
    target.addDynamicallyLegalOp<func::CallOp, func::ReturnOp>(
        [&](Operation* op) { return typeConverter.isLegal(op); });
    populateFunctionOpInterfaceTypeConversionPattern<func::FuncOp>(
        patterns, typeConverter);
    populateCallOpTypeConversionPattern(patterns, typeConverter);

    // Register operation conversion patterns
    patterns.add<ConvertZeroArray<arith::ConstantOp>>(
        initializationTypeConverter, context, &state);
    jeff::populateNativeToJeffConversionPatterns(patterns,
                                                 &initializationTypeConverter);
    patterns.add<ConvertIntegerExpression, ConvertNegFOp>(typeConverter,
                                                          context);
    patterns.add<ConvertFloatGreaterComparison>(typeConverter, context);
    patterns.add<ConvertArrayInitialization>(initializationTypeConverter,
                                             context, &state);
    patterns.add<ConvertTensorCopy>(typeConverter, context);
    patterns
        .add<ConvertArrayView, ConvertZeroArray<cbit::AllocOp>,
             ConvertZeroArray<memref::AllocaOp>,
             ConvertClassicalStoreToJeff<cbit::StoreOp>,
             ConvertClassicalStoreToJeff<memref::StoreOp>,
             ConvertClassicalLoadToJeff<cbit::LoadOp>,
             ConvertClassicalLoadToJeff<memref::LoadOp>,
             ConvertCBitReadOpToJeff, ConvertCBitWriteOpToJeff,
             ConvertTerminator<func::ReturnOp, func::ReturnOp>,
             ConvertTerminator<scf::YieldOp>,
             ConvertTerminator<scf::ConditionOp>, ConvertTerminator<YieldOp>>(
            typeConverter, context, &state);
    patterns
        .add<ConvertRegisterOp<qtensor::AllocOp, jeff::QuregAllocOp>,
             ConvertRegisterOp<qtensor::FromElementsOp, jeff::QuregCreateOp>,
             ConvertRegisterOp<qtensor::ExtractOp, jeff::QuregExtractIndexOp>,
             ConvertRegisterOp<qtensor::SplitOp, jeff::QuregSplitOp>,
             ConvertRegisterOp<qtensor::JoinOp, jeff::QuregJoinOp>,
             ConvertQTensorInsertOp,
             ConvertRegisterOp<qtensor::DeallocOp, jeff::QuregFreeOp>,
             ConvertQCOCallToJeff>(typeConverter, context);
    patterns.add<ConvertIfOpToJeff<IfOp>, ConvertIfOpToJeff<scf::IfOp>,
                 ConvertSCFForOpToJeff, ConvertSCFWhileOpToJeff>(
        typeConverter, context, &state);

    // The scalar wires already have jeff types. Convert their users before
    // source folds inspect typed quantum operands.
    ConversionConfig config;
    config.foldingMode = DialectConversionFoldingMode::AfterPatterns;
    if (failed(applyPartialConversion(moduleOp, target, std::move(patterns),
                                      config))) {
      signalPassFailure();
      return;
    }

    IRRewriter rewriter(context);
    if (!state.arrays.empty()) {
      moduleOp.walk(compactBits);
    }
    static_cast<void>(runRegionDCE(rewriter, moduleOp->getRegions()));

    if (cleanUp(moduleOp, entryPointName).failed()) {
      signalPassFailure();
    }
  }
};

} // namespace

} // namespace mlir
