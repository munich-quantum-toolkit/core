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

#include "llvm/ADT/APInt.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallString.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/MathExtras.h"

#include <bit>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <optional>
#include <utility>

using namespace mlir;
using namespace mlir::zx;

static constexpr unsigned OFFSET_BITS = 2176;
// One extra word holds a signed i64 product plus another i2176 offset.
static constexpr unsigned SUM_BITS = OFFSET_BITS + 64;

static llvm::APInt expand(Attribute offset) {
  if (auto wide = dyn_cast<IntegerAttr>(offset)) {
    return wide.getValue().sext(SUM_BITS);
  }
  const auto bits =
      cast<FloatAttr>(offset).getValue().bitcastToAPInt().getZExtValue();
  const auto exponent = static_cast<unsigned>((bits >> 52U) & 0x7ffU);
  constexpr uint64_t hidden = uint64_t{1} << 52U;
  // The smallest normal and all subnormals have the same unit, 2^-1074.
  llvm::APInt value(SUM_BITS,
                    (bits & (hidden - 1)) | (exponent != 0 ? hidden : 0));
  if (exponent != 0) {
    value <<= exponent - 1;
  }
  if ((bits >> 63U) != 0) {
    value.negate();
  }
  return value;
}

static Attribute compact(Builder& builder, const llvm::APInt& offset) {
  if (offset.isZero()) {
    return {};
  }
  const auto magnitude = offset.abs();
  const unsigned length = magnitude.getActiveBits();
  // Keep the exact sum if its exponent or significand cannot fit binary64.
  if (length > 2098 || length - magnitude.countr_zero() > 53) {
    return builder.getIntegerAttr(builder.getIntegerType(OFFSET_BITS),
                                  offset.trunc(OFFSET_BITS));
  }
  // The leading bit of a normal significand supplies one exponent unit.
  const unsigned shift = length > 53 ? length - 53 : 0;
  auto bits = magnitude.extractBitsAsZExtValue(53, shift) +
              (static_cast<uint64_t>(shift) << 52U);
  bits |= static_cast<uint64_t>(offset.isNegative()) << 63U;
  return builder.getF64FloatAttr(std::bit_cast<double>(bits));
}

namespace {
struct Angle {
  DictionaryAttr terms;
  Attribute radians;
};

// Commit only a representable sum. Adjacent spiders can stay separate if
// their combined phase would overflow.
struct Sum {
  llvm::SmallDenseMap<StringAttr, int64_t> terms;
  llvm::APInt radians;

  LogicalResult add(Angle angle, int64_t factor = 1) {
    SmallVector<std::pair<StringAttr, int64_t>, 2> updates;
    for (auto term : angle.terms) {
      auto id = term.getName();
      const auto coefficient = cast<IntegerAttr>(term.getValue()).getInt();
      int64_t value = 0;
      const auto total = terms.lookup(id);
      // Subtraction can cancel INT64_MIN without negating it first.
      if (factor == -1 ? llvm::SubOverflow(total, coefficient, value) != 0
                       : llvm::MulOverflow(coefficient, factor, value) != 0 ||
                             llvm::AddOverflow(total, value, value) != 0) {
        return failure();
      }
      updates.emplace_back(id, value);
    }
    if (angle.radians) {
      auto value = expand(angle.radians);
      if (factor != 1 && factor != -1) {
        value *= llvm::AbsoluteValue(factor);
      }
      if (factor < 0) {
        value.negate();
      }
      if (!radians.isZero()) {
        value += radians;
      }
      if (!value.isSignedIntN(OFFSET_BITS)) {
        return failure();
      }
      radians = std::move(value);
    }
    for (auto [id, value] : updates) {
      if (value == 0) {
        terms.erase(id);
      } else {
        terms[id] = value;
      }
    }
    return success();
  }

  Angle get(Builder& builder) const {
    NamedAttrList coefficients;
    for (auto [id, value] : terms) {
      coefficients.append(id, builder.getI64IntegerAttr(value));
    }
    auto termsAttr = coefficients.getDictionary(builder.getContext());
    return {termsAttr, compact(builder, radians)};
  }
};

using Angles = DenseMap<Value, Angle>;
} // namespace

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
  Sum sum;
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
  Sum phase;

  void flush(ImplicitLocOpBuilder& builder, bool needSpider = false) {
    if (quarters == 0 && phase.terms.empty() && phase.radians.isZero() &&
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
    phase = Sum();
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
  DenseMap<Value, Value> origins;
  SmallVector<Wire> wires;
  Angles angles;
  Sum scalar;
  int64_t eighths = 0;
  int64_t sqrt2Power = 0;

  explicit Circuit(func::FuncOp function)
      : builder(function.getLoc(), function.getContext()) {}

  Wire& wire(Value value) {
    auto root = origins.lookup(value);
    return wires[cast<BlockArgument>(root ? root : value).getArgNumber()];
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
        Sum negative;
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
  context->getOrLoadDialect<ZXDialect>();
  Circuit circuit(function);
  if (failed(verify(function)) ||
      failed(qco::verifyLinearity(function, circuit.origins))) {
    return {};
  }
  if (!function.getBody().hasOneBlock() ||
      !isa<func::ReturnOp>(function.front().back())) {
    function.emitError("expected a single block returning its qubits");
    return {};
  }

  auto& builder = circuit.builder;
  SmallVector<Attribute> signature;
  circuit.wires.resize(function.getNumArguments());
  OwningOpRef<DiagramOp> diagram{DiagramOp::create(
      builder, builder.getArrayAttr({}), int64_t{0},
      builder.getDictionaryAttr({}), int64_t{0}, Attribute{})};
  builder.createBlock(&diagram->getBody());
  auto node = NodeType::get(context);
  unsigned numQubits = 0;
  for (auto arg : function.getArguments()) {
    if (isa<qco::QubitType>(arg.getType())) {
      circuit.wires[arg.getArgNumber()].node =
          InputOp::create(builder, node, numQubits++).getNode();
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
  if (function.getNumResults() != numQubits) {
    function.emitError("expected only the input qubits as results");
    return {};
  }

  diagram->setSignatureAttr(builder.getArrayAttr(signature));
  for (auto& op : function.front().without_terminator()) {
    if (failed(circuit.lower(op))) {
      return {};
    }
  }
  builder.setLoc(function.front().back().getLoc());
  for (auto [index, result] :
       llvm::enumerate(function.front().back().getOperands())) {
    auto& wire = circuit.wire(result);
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
