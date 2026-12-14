/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "mqt/Target/Quake/TranslateQCToQuake.h"

#include "mqt/Dialect/CBit/IR/CBitDialect.h"
#include "mqt/Dialect/CBit/IR/CBitOps.h"
#include "mqt/Dialect/MQT/IR/MQTDialect.h"
#include "mqt/Dialect/MQT/Utils/ConstantFolding.h"
#include "mqt/Dialect/MQT/Utils/Modifiers.h"
#include "mqt/Dialect/QC/IR/QCDialect.h"
#include "mqt/Dialect/QC/IR/QCInterfaces.h"
#include "mqt/Dialect/QC/IR/QCOps.h"
#include "mqt/Dialect/QC/Translation/StandardGate.h"

#include "QuakeGates.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OperationSupport.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/Support/LLVM.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/raw_ostream.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <utility>

namespace mlir::qc {
namespace {

// Index logical allocations in declaration order. Multiple loads of a register
// slot must share the same Quake reference and measurement state.
struct Layout {
  DenseMap<Value, int64_t> qubits;
  DenseMap<Value, int64_t> outputs;
  int64_t width = 0;

  LogicalResult collect(Block& block) {
    auto ret = dyn_cast<func::ReturnOp>(block.getTerminator());
    if (!ret) {
      return block.getTerminator()->emitOpError("expected a return");
    }
    int64_t bits = 0;
    for (auto reg : ret.getOperands()) {
      auto type = dyn_cast<cbit::RegisterType>(reg.getType());
      if (!type || !reg.getDefiningOp<cbit::AllocOp>() ||
          !outputs.try_emplace(reg, bits).second) {
        return ret.emitOpError("requires distinct output registers");
      }
      if (type.getWidth() > std::numeric_limits<int64_t>::max() - bits) {
        return ret.emitOpError("flattened output width exceeds int64_t");
      }
      bits += type.getWidth();
    }

    DenseMap<Value, int64_t> bases;
    bool physical = false;
    bool logical = false;
    constexpr int64_t maxWidth = std::numeric_limits<int32_t>::max();
    for (auto& op : block) {
      if (auto alloc = dyn_cast<memref::AllocOp>(op)) {
        auto type = alloc.getType();
        if (!isa<QubitType>(type.getElementType()) || type.getRank() != 1 ||
            !type.hasStaticShape() || type.getDimSize(0) > maxWidth - width) {
          return op.emitOpError("requires a fixed-size qubit register");
        }
        logical = true;
        bases[alloc.getResult()] = width;
        width += type.getDimSize(0);
      } else if (auto load = dyn_cast<memref::LoadOp>(op)) {
        auto base = bases.find(load.getMemRef());
        if (base == bases.end()) {
          return op.emitOpError("expected a load from a qubit register");
        }
        const auto index = getConstantIntValue(load.getIndices().front());
        if (!index || *index < 0 ||
            *index >= load.getMemRefType().getDimSize(0)) {
          return op.emitOpError("requires a static in-bounds qubit index");
        }
        qubits[load.getResult()] = base->second + *index;
      } else if (auto scalar = dyn_cast<AllocOp>(op)) {
        logical = true;
        qubits[scalar.getResult()] = width++;
      } else if (auto site = dyn_cast<StaticOp>(op)) {
        physical = true;
        if (std::cmp_greater_equal(site.getIndex(), maxWidth)) {
          return op.emitOpError("qubit index out of range");
        }
        const auto index = static_cast<int64_t>(site.getIndex());
        qubits[site.getQubit()] = index;
        width = std::max(width, index + 1);
      }
    }
    if ((physical && logical) || width == 0 || width > maxWidth) {
      return ret.emitOpError(
          "requires either static sites or allocated qubits");
    }
    return success();
  }
};

class QuakeEmitter {
public:
  QuakeEmitter(OpBuilder& builder, const Layout& layout)
      : builder_(builder), layout_(layout) {
    auto type = quakeType("veq<" + std::to_string(layout.width) + ">");
    allocation_ = emit("quake.alloca", {}, type)->getResult(0);
  }

  LogicalResult translate(Block& block) {
    for (auto& op : block.without_terminator()) {
      if (isa<arith::ConstantOp, memref::AllocOp, memref::LoadOp,
              memref::DeallocOp, AllocOp, StaticOp, DeallocOp, cbit::AllocOp,
              BarrierOp, GPhaseOp>(op)) {
        continue;
      }
      if (auto store = dyn_cast<cbit::StoreOp>(op);
          store && store.getValue().getDefiningOp<MeasureOp>()) {
        // The measurement emits its register name directly.
        continue;
      }
      if (auto measure = dyn_cast<MeasureOp>(op)) {
        if (failed(emitMeasurement(measure))) {
          return failure();
        }
      } else if (auto reset = dyn_cast<ResetOp>(op)) {
        auto ref = reference(reset.getQubit());
        if (!ref) {
          return op.emitOpError("expected an unmeasured qubit");
        }
        emit("quake.reset", ref);
      } else if (auto gate = dyn_cast<UnitaryOpInterface>(op)) {
        if (failed(emitGate(gate))) {
          return failure();
        }
      } else {
        return op.emitOpError("unsupported operation for Quake export");
      }
    }
    emit("quake.dealloc", allocation_);
    return success();
  }

private:
  Type quakeType(StringRef name) {
    return OpaqueType::get(builder_.getStringAttr("quake"), name);
  }

  // Build generic MLIR operations without linking an additional MLIR runtime
  // from CUDA-Q. Quake's inherent attributes belong in the properties
  // dictionary.
  Operation* emit(StringRef name, ValueRange operands, TypeRange types = {},
                  ArrayRef<NamedAttribute> properties = {}) {
    OperationState state(builder_.getUnknownLoc(), name);
    state.addOperands(operands);
    state.addTypes(types);
    if (!properties.empty()) {
      state.propertiesAttr = builder_.getDictionaryAttr(properties);
    }
    return builder_.create(state);
  }

  Value reference(Value qubit) {
    auto index = layout_.qubits.find(qubit);
    if (index == layout_.qubits.end()) {
      return {};
    }
    auto& ref = references_[index->second];
    if (!ref) {
      ref = emit("quake.extract_ref", allocation_, quakeType("ref"),
                 {
                     builder_.getNamedAttr(
                         "rawIndex", builder_.getI64IntegerAttr(index->second)),
                 })
                ->getResult(0);
    }
    return measured_.contains(ref) ? Value{} : ref;
  }

  LogicalResult emitMeasurement(MeasureOp measure) {
    auto result = measure.getResult();
    auto store = result.hasOneUse()
                     ? dyn_cast<cbit::StoreOp>(*result.getUsers().begin())
                     : cbit::StoreOp{};
    if (!store) {
      return measure.emitOpError("expected one measurement store");
    }
    auto base = layout_.outputs.find(store.getReg());
    const auto index = getConstantIntValue(store.getIndex());
    if (base == layout_.outputs.end() || !index || *index < 0 ||
        std::cmp_greater_equal(*index, store.getReg().getType().getWidth())) {
      return store.emitOpError("expected a static output bit");
    }
    const auto bit = base->second + *index;
    if (!written_.insert(bit).second) {
      return store.emitOpError("cannot overwrite a measurement output");
    }
    auto ref = reference(measure.getQubit());
    if (!ref) {
      return measure.emitOpError("expected an unmeasured qubit");
    }
    measured_.insert(ref);
    emit("quake.mz", ref, quakeType("measure"),
         {
             builder_.getNamedAttr(
                 "registerName",
                 builder_.getStringAttr("c" + std::to_string(bit))),
         });
    return success();
  }

  LogicalResult emitGate(UnitaryOpInterface gate) {
    auto body = gate;
    bool adjoint = false;
    // Each control adds leading qubits. Preserving block argument order lets
    // us use the outer operands for both ctrl(inv(gate)) and inv(ctrl(gate)).
    while (isa<CtrlOp, InvOp>(body.getOperation())) {
      if (isa<InvOp>(body.getOperation())) {
        adjoint = !adjoint;
      }
      auto& block = body->getRegion(0).front();
      auto inner = mqt::getSoleBodyUnitary<UnitaryOpInterface>(block);
      if (!inner || !llvm::equal(inner.getQubits(), block.getArguments())) {
        return body->emitOpError(
            "requires one gate using the declared qubits in order");
      }
      body = inner;
    }
    auto kind = getStandardGate(body.getOperation());
    if (kind == StandardGate::Id) {
      return success();
    }
    if (kind == StandardGate::Sdg || kind == StandardGate::Tdg) {
      adjoint = !adjoint;
      kind = kind == StandardGate::Sdg ? StandardGate::S : StandardGate::T;
    }
    ArrayRef<QuakeGate> gates(QUAKE_GATES);
    const auto* match = std::ranges::find(gates, kind, &QuakeGate::gate);
    if (match == gates.end() || kind == StandardGate::GPhase) {
      return body->emitOpError("unsupported gate for Quake export");
    }

    SmallVector<Value> operands;
    for (auto parameter : body.getParameters()) {
      auto angle = mqt::valueToDouble(parameter);
      if (!angle || !std::isfinite(*angle)) {
        return body->emitOpError("requires finite constant gate parameters");
      }
      auto attr = builder_.getF64FloatAttr(*angle);
      operands.push_back(
          arith::ConstantOp::create(builder_, builder_.getUnknownLoc(), attr));
    }
    auto qubits = gate.getQubits();
    const auto targets = body.getNumTargets();
    auto sizes = builder_.getDenseI32ArrayAttr({
        static_cast<int32_t>(operands.size()),
        static_cast<int32_t>(qubits.size() - targets),
        static_cast<int32_t>(targets),
    });
    for (auto qubit : qubits) {
      auto ref = reference(qubit);
      if (!ref || llvm::is_contained(operands, ref)) {
        return gate->emitOpError("requires distinct unmeasured qubits");
      }
      operands.push_back(ref);
    }
    SmallVector<NamedAttribute> properties{
        builder_.getNamedAttr("operandSegmentSizes", sizes),
    };
    // Quake rejects the adjoint modifier on self-adjoint gates.
    if (adjoint && !isa<HOp, XOp, YOp, ZOp, SWAPOp>(body.getOperation())) {
      properties.push_back(
          builder_.getNamedAttr("is_adj", builder_.getUnitAttr()));
    }
    emit(("quake." + match->name).str(), operands, {}, properties);
    return success();
  }

  OpBuilder& builder_;
  const Layout& layout_;
  Value allocation_;
  DenseMap<int64_t, Value> references_;
  DenseSet<Value> measured_;
  DenseSet<int64_t> written_;
};

} // namespace

FailureOr<std::string> translateQCToQuake(ModuleOp moduleOp) {
  auto entry = mqt::getEntryPoint(moduleOp);
  if (!entry || entry.getNumArguments() != 0 ||
      !entry.getBody().hasOneBlock()) {
    moduleOp.emitError(
        "Quake export requires a single-block entry point without arguments");
    return failure();
  }
  auto& block = entry.getBody().front();
  Layout layout;
  if (failed(layout.collect(block))) {
    return failure();
  }

  // Keep the source context's dialect registration and parsing policy intact.
  MLIRContext context(MLIRContext::Threading::DISABLED);
  context.allowUnregisteredDialects();
  context.loadDialect<arith::ArithDialect, func::FuncDialect>();
  OpBuilder builder(&context);
  auto loc = builder.getUnknownLoc();
  OwningOpRef<ModuleOp> output = ModuleOp::create(loc);
  builder.setInsertionPointToStart(output->getBody());
  auto kernel = func::FuncOp::create(builder, loc, "__nvqpp__mlirgen__main",
                                     builder.getFunctionType({}, {}));
  kernel->setAttr("cudaq-entrypoint", builder.getUnitAttr());
  kernel->setAttr("cudaq-kernel", builder.getUnitAttr());
  builder.setInsertionPointToStart(kernel.addEntryBlock());
  QuakeEmitter emitter(builder, layout);
  if (failed(emitter.translate(block))) {
    return failure();
  }
  func::ReturnOp::create(builder, loc);
  std::string source;
  llvm::raw_string_ostream stream(source);
  output->print(stream, OpPrintingFlags().printGenericOpForm());
  return source;
}

} // namespace mlir::qc
