/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "mqt/Conversion/QCOToZX/QCOToZX.h"

#include "mqt/Dialect/MQT/IR/MQTDialect.h"
#include "mqt/Dialect/QCO/IR/QCODialect.h"
#include "mqt/Dialect/QCO/IR/QCOOps.h"
#include "mqt/Dialect/QCO/QCOUtils.h"
#include "mqt/Dialect/QCO/Utils/LinearityUtils.h"
#include "mqt/Dialect/QTensor/IR/QTensorOps.h"
#include "mqt/Dialect/ZX/IR/Phase.h"
#include "mqt/Dialect/ZX/IR/ZXDialect.h"
#include "mqt/Dialect/ZX/IR/ZXOps.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Attributes.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/OperationSupport.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallString.h"
#include "llvm/ADT/SmallVector.h"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <optional>
#include <utility>

using namespace mlir;
using namespace mlir::zx;

using Angles = DenseMap<Value, Angle>;

static std::optional<int64_t> integerFactor(Value operand) {
  if (auto literal = operand.getDefiningOp<arith::ConstantFloatOp>()) {
    const double factor = literal.value().convertToDouble();
    if (factor >= -0x1p63 && factor < 0x1p63 && std::trunc(factor) == factor) {
      return static_cast<int64_t>(factor);
    }
  }
  return std::nullopt;
}

static LogicalResult lowerAngle(Operation& op, Builder& builder,
                                Angles& angles) {
  if (auto constant = dyn_cast<arith::ConstantFloatOp>(op)) {
    auto value = cast<FloatAttr>(constant.getValueAttr());
    if (!value.getType().isF64() || !value.getValue().isFinite()) {
      return op.emitError("expected a finite f64 angle");
    }
    auto radians = value.getValue().isZero() ? FloatAttr{} : value;
    angles[constant] = {builder.getDictionaryAttr({}), radians};
    return success();
  }
  AngleSum sum;
  if (auto mul = dyn_cast<arith::MulFOp>(op)) {
    auto input = mul.getRhs();
    auto factor = integerFactor(mul.getLhs());
    if (!factor) {
      input = mul.getLhs();
      factor = integerFactor(mul.getRhs());
    }
    if (!factor) {
      return op.emitError("expected an integer literal factor");
    }
    if (failed(sum.add(angles.lookup(input), *factor))) {
      return op.emitError("angle coefficient overflow");
    }
  } else if (isa<arith::AddFOp, arith::SubFOp, arith::NegFOp>(op)) {
    if (failed(sum.add(angles.lookup(op.getOperand(0)),
                       isa<arith::NegFOp>(op) ? -1 : 1)) ||
        (op.getNumOperands() == 2 &&
         failed(sum.add(angles.lookup(op.getOperand(1)),
                        isa<arith::SubFOp>(op) ? -1 : 1)))) {
      return op.emitError("angle coefficient overflow");
    }
  } else {
    return op.emitError("unsupported operation in QCO to ZX conversion");
  }
  angles[op.getResult(0)] = sum.get(builder);
  return success();
}

namespace {
// Accumulate a run of Z phases until its basis changes. The incoming
// Hadamard belongs to the next edge, including a direct input-output edge.
struct Wire {
  Value node;
  bool hadamard = false;
  int64_t quarters = 0;
  AngleSum phase;

  void flush(ImplicitLocOpBuilder& builder, bool needSpider = false) {
    if (quarters == 0 && phase.empty() &&
        (!needSpider || (!hadamard && node.getDefiningOp<ZSpiderOp>()))) {
      return;
    }
    auto angle = phase.get(builder);
    auto next = ZSpiderOp::create(builder, node.getType(), quarters,
                                  angle.terms, angle.radians);
    EdgeOp::create(builder, node, next.getNode(), hadamard);
    node = next.getNode();
    hadamard = false;
    quarters = 0;
    phase = AngleSum();
  }

  void h(ImplicitLocOpBuilder& builder) {
    flush(builder);
    hadamard = !hadamard;
  }

  void append(ImplicitLocOpBuilder& builder, int64_t pi, Angle angle = {}) {
    if (angle.terms && failed(phase.add(angle))) {
      flush(builder);
      [[maybe_unused]] auto added = phase.add(angle);
      assert(succeeded(added));
    }
    quarters = (quarters + pi) % 8;
  }

  void x(ImplicitLocOpBuilder& builder, int64_t pi, Angle angle = {}) {
    h(builder);
    append(builder, pi, angle);
    h(builder);
  }
};

struct Circuit {
  ImplicitLocOpBuilder builder;
  const zx::detail::CircuitWires& layout;
  SmallVector<Wire> wires;
  Angles angles;
  AngleSum scalar;
  int64_t eighths = 0;
  int64_t sqrt2Power = 0;

  Circuit(func::FuncOp function, const zx::detail::CircuitWires& positions)
      : builder(function.getLoc(), function.getContext()), layout(positions),
        wires(layout.inputs.size()) {}

  Wire& wire(Value value) {
    return wires[layout.positions.at(layout.origin(value))];
  }

  LogicalResult lower(Operation& op) {
    builder.setLoc(op.getLoc());
    if (isa<qco::BarrierOp, qco::IdOp>(op)) {
      return success();
    }
    if (auto swap = dyn_cast<qco::SWAPOp>(op)) {
      std::swap(wire(swap.getInputTarget(0)), wire(swap.getInputTarget(1)));
      return success();
    }
    if (auto ctrl = dyn_cast<qco::CtrlOp>(op)) {
      auto* gate = qco::getSingleTargetGate(ctrl);
      if (ctrl.getNumControls() != 1 ||
          !isa_and_present<qco::XOp, qco::ZOp>(gate)) {
        return op.emitError("expected a single controlled X or Z");
      }
      auto& control = wire(ctrl.getInputControl(0));
      auto& target = wire(ctrl.getInputTarget(0));
      const bool x = isa<qco::XOp>(gate);
      if (x) {
        target.h(builder);
      }
      control.flush(builder, true);
      target.flush(builder, true);
      EdgeOp::create(builder, control.node, target.node, true);
      // The normalized Hadamard edge contributes (-1)^(ab) / sqrt(2).
      ++sqrt2Power;
      target.hadamard = x;
      return success();
    }
    if (auto phase = dyn_cast<qco::GPhaseOp>(op)) {
      // The scalar stores half units. Adding twice permits cancellation
      // even when twice the angle alone would overflow.
      const auto angle = angles.lookup(phase.getTheta());
      if (failed(scalar.add(angle)) || failed(scalar.add(angle))) {
        return op.emitError("scalar phase overflow");
      }
      return success();
    }
    auto gate = dyn_cast<qco::UnitaryOpInterface>(op);
    if (!gate) {
      return lowerAngle(op, builder, angles);
    }
    if (gate.getNumTargets() != 1 || gate.getNumControls() != 0) {
      return op.emitError("unsupported QCO gate");
    }
    auto& w = wire(gate.getInputTarget(0));
    if (isa<qco::HOp>(op)) {
      w.h(builder);
    } else if (isa<qco::YOp>(op)) {
      // Y = i X Z.
      w.append(builder, 4);
      w.x(builder, 4);
      eighths = (eighths + 4) % 16;
    } else if (isa<qco::XOp, qco::SXOp, qco::SXdgOp>(op)) {
      w.x(builder, isa<qco::XOp>(op) ? 4 : isa<qco::SXOp>(op) ? 2 : -2);
    } else if (isa<qco::ZOp>(op)) {
      w.append(builder, 4);
    } else if (isa<qco::SOp, qco::SdgOp>(op)) {
      w.append(builder, isa<qco::SOp>(op) ? 2 : -2);
    } else if (isa<qco::TOp, qco::TdgOp>(op)) {
      w.append(builder, isa<qco::TOp>(op) ? 1 : -1);
    } else if (auto u2 = dyn_cast<qco::U2Op>(op)) {
      // U2(phi, lambda) = P(phi) H Z P(lambda).
      w.append(builder, 4, angles.lookup(u2.getLambda()));
      w.h(builder);
      w.append(builder, 0, angles.lookup(u2.getPhi()));
    } else if (isa<qco::POp, qco::RZOp, qco::RXOp, qco::RYOp, qco::UOp,
                   qco::ROp>(op)) {
      auto theta = angles.lookup(gate.getParameter(0));
      if (!isa<qco::POp>(op) && failed(scalar.add(theta, -1))) {
        return op.emitError("scalar phase overflow");
      }
      if (auto u = dyn_cast<qco::UOp>(op)) {
        // U = P(phi) RY(theta) P(lambda), RY = S RX(theta) S†.
        w.append(builder, -2, angles.lookup(u.getLambda()));
        w.x(builder, 0, theta);
        w.append(builder, 2, angles.lookup(u.getPhi()));
      } else if (auto r = dyn_cast<qco::ROp>(op)) {
        AngleSum negative;
        if (failed(negative.add(angles.lookup(r.getPhi()), -1))) {
          return op.emitError("phase overflow");
        }
        w.append(builder, 0, negative.get(builder));
        w.x(builder, 0, theta);
        w.append(builder, 0, angles.lookup(r.getPhi()));
      } else if (isa<qco::RYOp>(op)) {
        w.append(builder, -2);
        w.x(builder, 0, theta);
        w.append(builder, 2);
      } else if (isa<qco::RXOp>(op)) {
        w.x(builder, 0, theta);
      } else {
        w.append(builder, 0, theta);
      }
    } else {
      return op.emitError("unsupported QCO gate");
    }
    return success();
  }
};

} // namespace

static StringAttr parameterID(func::FuncOp function, unsigned index) {
  using Dialect = mqt::MQTDialect;
  if (auto id = function.getArgAttrOfType<IntegerAttr>(
          index, Dialect::InputIdAttrHelper::getNameStr())) {
    SmallString<36> name("mqt:");
    id.getValue().toStringUnsigned(name, 16);
    return StringAttr::get(function.getContext(), name);
  }
  auto name = function.getArgAttrOfType<StringAttr>(
      index, Dialect::InputNameAttrHelper::getNameStr());
  return name && !name.getValue().starts_with("mqt:") ? name : StringAttr{};
}

OwningOpRef<DiagramOp> mlir::zx::convertToZX(func::FuncOp function) {
  auto* context = function.getContext();
  context->getOrLoadDialect<mqt::MQTDialect>();
  DenseMap<Value, Value> origins;
  if (failed(verify(function)) ||
      failed(qco::verifyLinearity(function, origins))) {
    return {};
  }
  zx::detail::CircuitWires layout{origins};
  if (!function.isExternal()) {
    for (auto arg : function.getArguments()) {
      if (isa<qco::QubitType>(arg.getType())) {
        const auto index = static_cast<unsigned>(layout.inputs.size());
        layout.positions[arg] = index;
        layout.inputs.push_back(index);
      }
    }
  }
  layout.outputs = layout.inputs;
  if (function.getNumResults() != layout.inputs.size()) {
    function.emitError("expected only the input qubits as results");
    return {};
  }
  return zx::detail::lowerCircuit(function, layout);
}

OwningOpRef<DiagramOp>
mlir::zx::detail::lowerCircuit(func::FuncOp function,
                               const CircuitWires& layout) {
  if (!function.getBody().hasOneBlock() ||
      !isa<func::ReturnOp>(function.front().back())) {
    function.emitError("expected a single block returning its qubits");
    return {};
  }
  auto* context = function.getContext();
  context->getOrLoadDialect<ZXDialect>();
  Circuit circuit(function, layout);
  auto& builder = circuit.builder;
  SmallVector<Attribute> signature;
  OwningOpRef<DiagramOp> diagram{DiagramOp::create(
      builder, builder.getArrayAttr({}), int64_t{0},
      builder.getDictionaryAttr({}), int64_t{0}, Attribute{})};
  builder.createBlock(&diagram->getBody());
  auto node = NodeType::get(context);
  for (auto [index, position] : llvm::enumerate(layout.inputs)) {
    circuit.wires[position].node =
        InputOp::create(builder, node, index).getNode();
  }
  for (auto arg : function.getArguments()) {
    if (isa<qco::QubitType>(arg.getType())) {
      continue;
    }
    auto id = parameterID(function, arg.getArgNumber());
    if (!arg.getType().isF64() || !id) {
      function.emitError("expected scalar qubits and named f64 angles");
      return {};
    }
    signature.push_back(id);
    const NamedAttribute term(id, builder.getI64IntegerAttr(1));
    circuit.angles[arg] = {builder.getDictionaryAttr(term), {}};
  }
  diagram->setSignatureAttr(builder.getArrayAttr(signature));
  for (auto& op : function.front().without_terminator()) {
    if (isa<qco::AllocOp, qco::StaticOp, qtensor::AllocOp, qtensor::ExtractOp>(
            op)) {
      if (!layout.positions.contains(op.getResults().back())) {
        op.emitError("expected a program wire");
        return {};
      }
      continue;
    }
    if (isa<qco::SinkOp, qtensor::InsertOp, qtensor::DeallocOp,
            arith::ConstantIndexOp>(op)) {
      continue;
    }
    if (failed(circuit.lower(op))) {
      return {};
    }
  }
  builder.setLoc(function.front().back().getLoc());
  for (auto [index, position] : llvm::enumerate(layout.outputs)) {
    auto& wire = circuit.wires[position];
    wire.flush(builder);
    auto output = OutputOp::create(builder, node, index);
    EdgeOp::create(builder, wire.node, output.getNode(), wire.hadamard);
  }
  const auto scalar = circuit.scalar.get(builder);
  diagram->setScalarPiEighths(circuit.eighths);
  diagram->setScalarCoefficientsAttr(scalar.terms);
  diagram->setScalarRadianOffsetAttr(scalar.radians);
  diagram->setSqrt2Power(circuit.sqrt2Power);
  return diagram;
}
