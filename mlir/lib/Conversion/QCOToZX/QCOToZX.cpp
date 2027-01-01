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

#include "mqt/Dialect/CBit/IR/CBitOps.h"
#include "mqt/Dialect/MQT/IR/MQTDialect.h"
#include "mqt/Dialect/MQT/Utils/GatePowering.h"
#include "mqt/Dialect/QCO/IR/QCODialect.h"
#include "mqt/Dialect/QCO/IR/QCOOps.h"
#include "mqt/Dialect/QCO/QCOUtils.h"
#include "mqt/Dialect/QCO/Utils/LinearityUtils.h"
#include "mqt/Dialect/QTensor/IR/QTensorOps.h"
#include "mqt/Dialect/ZX/IR/Phase.h"
#include "mqt/Dialect/ZX/IR/ZXDialect.h"
#include "mqt/Dialect/ZX/IR/ZXOps.h"
#include "mqt/Support/Pauli.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/Attributes.h"
#include "mlir/IR/Block.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/OperationSupport.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/IR/Verifier.h"
#include "mlir/IR/Visitors.h"
#include "mlir/Interfaces/CallInterfaces.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallBitVector.h"
#include "llvm/ADT/SmallString.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/MathExtras.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numbers>
#include <numeric>
#include <optional>
#include <utility>

using namespace mlir;
using namespace mlir::zx;

namespace {
// denominator * value = numerator (mod 4π). Powers of two suffice for
// the compiler's reduced quarter angles and half-angle global phases.
struct ScaledAngle {
  Angle numerator;
  int64_t denominator = 1;
};
using Angles = llvm::SmallDenseMap<Value, ScaledAngle, 8>;
} // namespace

static std::optional<double> literalFactor(Value operand) {
  if (auto literal = operand.getDefiningOp<arith::ConstantFloatOp>()) {
    const double factor = literal.value().convertToDouble();
    if (std::abs(factor) == 0.5 || (factor >= -0x1p63 && factor < 0x1p63 &&
                                    std::trunc(factor) == factor)) {
      return factor;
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
    angles[constant] = {{builder.getDictionaryAttr({}), radians}};
    return success();
  }
  if (auto tan = dyn_cast<math::TanOp>(op)) {
    if (!llvm::all_of(tan->getUsers(), [](Operation* user) {
          return isa<math::AtanOp>(user);
        })) {
      return op.emitError("expected tan only inside atan(tan(x))");
    }
    return success();
  }

  ScaledAngle angle;
  int64_t factor = 1;
  if (auto atan = dyn_cast<math::AtanOp>(op)) {
    auto tan = atan.getOperand().getDefiningOp<math::TanOp>();
    if (!tan) {
      return op.emitError("expected atan(tan(x))");
    }
    // atan(tan(x)) agrees with x only modulo π.
    angle = angles.lookup(tan.getOperand());
    factor = std::max<int64_t>(1, 4 / angle.denominator);
    angle.denominator *= factor;
  } else if (isa<arith::MulFOp, arith::DivFOp>(op)) {
    auto input = op.getOperand(0);
    auto scale = literalFactor(op.getOperand(1));
    const bool divide = isa<arith::DivFOp>(op);
    // Prefer integer scaling when both operands are literals.
    if (!divide && (!scale || std::abs(*scale) == 0.5)) {
      if (auto lhs = literalFactor(input)) {
        input = op.getOperand(1);
        scale = lhs;
      }
    }
    if (!scale || (divide && *scale != 2 && *scale != 4)) {
      return op.emitOpError(
          divide ? "ZX requires division by a literal 2 or 4"
                 : "ZX requires a literal scale of ±0.5 or an integer in "
                   "the signed 64-bit range");
    }
    angle = angles.lookup(input);
    if (divide || std::abs(*scale) == 0.5) {
      const int64_t divisor = divide ? static_cast<int64_t>(*scale) : 2;
      if (llvm::MulOverflow(angle.denominator, divisor, angle.denominator) !=
          0) {
        return op.emitError("angle denominator overflow");
      }
      factor = *scale < 0 ? -1 : 1;
    } else {
      factor = static_cast<int64_t>(*scale);
      // The remainder also keeps INT64_MIN out of gcd.
      const auto common =
          std::gcd(factor % angle.denominator, angle.denominator);
      factor /= common;
      angle.denominator /= common;
    }
  } else if (isa<arith::NegFOp>(op)) {
    angle = angles.lookup(op.getOperand(0));
    factor = -1;
  } else if (isa<arith::AddFOp, arith::SubFOp>(op)) {
    const auto lhs = angles.lookup(op.getOperand(0));
    const auto rhs = angles.lookup(op.getOperand(1));
    angle.denominator = std::max(lhs.denominator, rhs.denominator);
    AngleSum sum;
    if (failed(sum.add(lhs.numerator, angle.denominator / lhs.denominator)) ||
        failed(sum.add(rhs.numerator,
                       (isa<arith::SubFOp>(op) ? -1 : 1) *
                           (angle.denominator / rhs.denominator)))) {
      return op.emitError("angle coefficient overflow");
    }
    angle.numerator = sum.get(builder);
  } else {
    return op.emitError("unsupported operation in QCO to ZX conversion");
  }
  if (factor != 1) {
    AngleSum sum;
    if (failed(sum.add(angle.numerator, factor))) {
      return op.emitError("angle coefficient overflow");
    }
    angle.numerator = sum.get(builder);
  }
  angles[op.getResult(0)] = angle;
  return success();
}

namespace {
// Accumulate a run of Z phases until its basis changes. The incoming
// Hadamard belongs to the next edge, including a direct input-output edge.
struct Wire {
  Value node;
  bool hadamard = false;
  int64_t eighths = 0;
  AngleSum phase;

  void flush(ImplicitLocOpBuilder& builder, bool needSpider = false) {
    if (eighths == 0 && phase.empty() &&
        (!needSpider || (!hadamard && node.getDefiningOp<ZSpiderOp>()))) {
      return;
    }
    auto angle = phase.get(builder);
    auto next = ZSpiderOp::create(builder, node.getType(), eighths, angle.terms,
                                  angle.radians);
    EdgeOp::create(builder, node, next.getNode(), hadamard);
    node = next.getNode();
    hadamard = false;
    eighths = 0;
    phase = AngleSum();
  }

  void h(ImplicitLocOpBuilder& builder) {
    flush(builder);
    hadamard = !hadamard;
  }

  void append(int64_t pi) { eighths = (eighths + pi) % PHASE_PERIOD; }

  LogicalResult append(ImplicitLocOpBuilder& builder, int64_t pi, Angle angle,
                       int64_t factor) {
    if (angle.terms && failed(phase.add(angle, factor))) {
      flush(builder);
      if (failed(phase.add(angle, factor))) {
        // A whole-angle coefficient can require two half-unit spiders.
        if (std::abs(factor) != 2 || failed(phase.add(angle, factor / 2))) {
          return failure();
        }
        flush(builder);
        if (failed(phase.add(angle, factor / 2))) {
          return failure();
        }
      }
    }
    append(pi);
    return success();
  }
};

enum class PrimitiveKind : uint8_t { H, Z, X, CX, CZ, Swap, Global, CRX };

struct Primitive {
  PrimitiveKind kind;
  Wire* first = nullptr;
  Wire* second = nullptr;
  int64_t pi = 0;
  Angle angle{};
  int64_t factor = 2;
  bool unconditional = false;

  void invert() {
    pi = -pi;
    factor = -factor;
  }
};

struct Circuit {
  ImplicitLocOpBuilder builder;
  zx::detail::CircuitWires& layout;
  zx::detail::Lowering& budget;
  SymbolTableCollection symbols;
  SmallVector<func::FuncOp, 4> calls;
  llvm::SmallDenseMap<Value, int64_t, 4> indices;
  size_t remaining;
  llvm::SmallBitVector extracted;
  zx::detail::ReadoutVisitor readout = nullptr;
  llvm::SmallBitVector measured;
  SmallVector<Wire> wires;
  Angles angles;
  AngleSum scalar;
  int64_t eighths = 0;
  int64_t sqrt2Power = 0;

  Circuit(func::FuncOp function, zx::detail::CircuitWires& positions,
          zx::detail::Lowering& options)
      : builder(function.getLoc(), function.getContext()), layout(positions),
        budget(options), calls{function}, remaining(options.limits.maxSteps),
        extracted(layout.outputs.size()), wires(layout.outputs.size()) {}

  [[nodiscard]] unsigned position(Value value) const {
    return layout.positions.at(layout.origin(value));
  }

  // A degree-one Z spider is |0> + |1>. Apply H and divide by √2
  // at each ancilla boundary to prepare |0> or project onto <0|.
  Value zero() {
    --sqrt2Power;
    return ZSpiderOp::create(builder, NodeType::get(builder.getContext()),
                             int64_t{0}, builder.getDictionaryAttr({}),
                             Attribute{})
        .getNode();
  }

  // Materialize a zero input only when used. Idle ancillas need no nodes.
  Wire& wire(unsigned index) {
    auto& w = wires[index];
    if (!w.node) {
      w.node = zero();
      w.hadamard = true;
    }
    return w;
  }

  Wire& wire(Value value) { return wire(position(value)); }

  void entangle(Wire& control, Wire& target, bool x) {
    if (x) {
      target.h(builder);
    }
    control.flush(builder, true);
    target.flush(builder, true);
    EdgeOp::create(builder, control.node, target.node, true);
    ++sqrt2Power;
    target.hadamard = x;
  }

  void cx(Wire& control, Wire& target) { entangle(control, target, true); }

  static auto rccx(Wire* a, Wire* b, Wire* t) {
    using enum PrimitiveKind;
    return std::array{
        Primitive{H, t},     Primitive{Z, t, nullptr, 2},
        Primitive{CX, b, t}, Primitive{Z, t, nullptr, -2},
        Primitive{CX, a, t}, Primitive{Z, t, nullptr, 2},
        Primitive{CX, b, t}, Primitive{Z, t, nullptr, -2},
        Primitive{H, t},
    };
  }

  void project(Wire& scratch) {
    scratch.flush(builder);
    auto end = zero();
    EdgeOp::create(builder, scratch.node, end, !scratch.hadamard);
  }

  // Rccx is self-adjoint. The relative phase of computing the conjunction
  // cancels on uncomputation, as the body preserves its control.
  LogicalResult conjunction(ArrayRef<Wire*> controls, Operation& owner,
                            function_ref<LogicalResult(Wire*)> body) {
    if (controls.size() < 2) {
      return body(controls.empty() ? nullptr : controls.front());
    }
    if (failed(consume(&owner, controls.size() - 1))) {
      return failure();
    }
    SmallVector<Wire> scratch(controls.size() - 1);
    auto* a = controls.front();
    for (auto [i, t] : llvm::enumerate(scratch)) {
      t.node = zero();
      t.hadamard = true;
      for (auto gate : rccx(a, controls[i + 1], &t)) {
        if (failed(emitPrimitive(gate, nullptr, false, owner))) {
          return failure();
        }
      }
      a = &t;
    }
    if (failed(body(a))) {
      return failure();
    }
    for (size_t i = scratch.size(); i-- > 0;) {
      a = i == 0 ? controls.front() : &scratch[i - 1];
      for (auto gate : rccx(a, controls[i + 1], &scratch[i])) {
        if (failed(emitPrimitive(gate, nullptr, false, owner))) {
          return failure();
        }
      }
      project(scratch[i]);
    }
    return success();
  }

  LogicalResult parity(ArrayRef<Wire*> bits, int64_t pi, Angle angle = {},
                       int64_t factor = 1) {
    AngleSum phase;
    if (angle.terms && failed(phase.add(angle, factor))) {
      return failure();
    }
    const auto value = phase.get(builder);
    auto type = NodeType::get(builder.getContext());
    auto center = ZSpiderOp::create(builder, type, int64_t{0},
                                    builder.getDictionaryAttr({}), Attribute{});
    auto spider =
        ZSpiderOp::create(builder, type, pi, value.terms, value.radians);
    for (auto* wire : bits) {
      wire->flush(builder, true);
      EdgeOp::create(builder, center.getNode(), wire->node, true);
    }
    EdgeOp::create(builder, center.getNode(), spider.getNode(), true);
    // The H star sums to an even-parity constraint scaled by sqrt(2)^(1-n).
    sqrt2Power += static_cast<int64_t>(bits.size()) - 1;
    return success();
  }

  LogicalResult ccz(Wire& a, Wire& b, Wire& target, bool x) {
    if (x) {
      target.h(builder);
    }
    // 4abt = a + b + t - (a xor b) - (a xor t) - (b xor t)
    //        + (a xor b xor t).
    a.append(2);
    b.append(2);
    target.append(2);
    if (failed(parity({&a, &b}, -2)) || failed(parity({&a, &target}, -2)) ||
        failed(parity({&b, &target}, -2)) ||
        failed(parity({&a, &b, &target}, 2))) {
      return failure();
    }
    if (x) {
      target.h(builder);
    }
    return success();
  }

  LogicalResult phase(Wire& target, Wire* control, int64_t pi, Angle angle = {},
                      int64_t factor = 2) {
    if (control == nullptr) {
      return target.append(builder, pi, angle, factor);
    }
    if (!angle.radians && (!angle.terms || angle.terms.empty())) {
      if (pi % PHASE_PERIOD == 0) {
        return success();
      }
      if (std::abs(pi % PHASE_PERIOD) == PI_PHASE) {
        entangle(*control, target, false);
        return success();
      }
    }
    assert(pi % 2 == 0 && factor % 2 == 0);
    // 2ct = c + t - (c xor t).
    if (failed(control->append(builder, pi / 2, angle, factor / 2)) ||
        failed(target.append(builder, pi / 2, angle, factor / 2))) {
      return failure();
    }
    return parity({control, &target}, -pi / 2, angle, -factor / 2);
  }

  LogicalResult xPhase(Wire& target, Wire* control, int64_t pi,
                       Angle angle = {}, int64_t factor = 2) {
    if (control != nullptr && !angle.radians &&
        (!angle.terms || angle.terms.empty()) &&
        std::abs(pi % PHASE_PERIOD) == PI_PHASE) {
      cx(*control, target);
      return success();
    }
    target.h(builder);
    auto result = phase(target, control, pi, angle, factor);
    target.h(builder);
    return result;
  }

  void reducePhase(Primitive& gate, bool split) {
    auto literal = dyn_cast_if_present<FloatAttr>(gate.angle.radians);
    if (!literal) {
      return;
    }
    // A controlled phase and its explicit half-angles must use the same
    // grid. Only whole phases can represent odd multiples of π/8.
    constexpr double quarter = std::numbers::pi / 4;
    const double value = literal.getValueAsDouble();
    const double step = split ? 2. : 1.;
    const double grid = step * 0x1p-42;
    const double turns = value / (step * quarter);
    double k = std::nearbyint(turns);
    if (std::abs(gate.factor) == 2 && std::abs(turns - k) >= 0.5 - 0x1p-43) {
      k += std::copysign(0.5, turns - k);
    }
    k *= step;
    if (std::abs(k) > 0x1p52) {
      return;
    }
    const double residual = std::fma(-k, quarter, value);
    const double rounded = std::round(residual / grid) * grid;
    // Cover the π constant and fused remainder before scaling.
    const auto factor = static_cast<double>(gate.factor);
    const double delta =
        (std::abs(k) * 0x1p-53 + std::abs(residual - rounded)) *
        std::abs(factor / 2);
    if (delta == 0.) {
      return;
    }
    // Rounding only some occurrences of a phase can break exact
    // cancellations. Try the original offsets before the full grid.
    if (rounded != 0. && !budget.roundOffsets) {
      budget.hasOffsets = true;
      return;
    }
    const double next = std::nextafter(budget.error + delta,
                                       std::numeric_limits<double>::infinity());
    if (next > budget.maxError) {
      budget.skippedReduction = true;
      return;
    }
    budget.error = next;
    gate.pi += static_cast<int64_t>(k * factor);
    gate.angle.radians =
        rounded == 0 ? FloatAttr{} : builder.getF64FloatAttr(rounded);
  }

  LogicalResult emitPrimitive(Primitive gate, Wire* control, bool inverse,
                              Operation& owner) {
    using enum PrimitiveKind;
    if (inverse) {
      gate.invert();
    }
    if (budget.maxError > 0.) {
      reducePhase(gate, control != nullptr || gate.kind == CRX);
    }
    switch (gate.kind) {
    case H: {
      if (control == nullptr) {
        gate.first->h(builder);
        return success();
      }
      // H = RY(pi/4) Z RY(-pi/4); the scalar phases cancel.
      auto& t = *gate.first;
      const auto rotate = [&](int64_t pi) {
        t.append(-4);
        t.h(builder);
        t.append(pi);
        t.h(builder);
        t.append(4);
      };
      rotate(-2);
      entangle(*control, t, false);
      rotate(2);
      return success();
    }
    case Z:
      return phase(*gate.first, control, gate.pi, gate.angle, gate.factor);
    case X:
      return xPhase(*gate.first, control, gate.pi, gate.angle, gate.factor);
    case Global:
      if (control != nullptr) {
        return control->append(builder, gate.pi, gate.angle, gate.factor);
      }
      eighths = (eighths + gate.pi) % PHASE_PERIOD;
      return gate.angle.terms ? scalar.add(gate.angle, gate.factor) : success();
    case Swap:
      if (control == nullptr) {
        std::swap(*gate.first, *gate.second);
        return success();
      }
      cx(*gate.second, *gate.first);
      if (failed(ccz(*control, *gate.first, *gate.second, true))) {
        return failure();
      }
      cx(*gate.second, *gate.first);
      return success();
    case CX:
    case CZ:
      if (control != nullptr) {
        return ccz(*control, *gate.first, *gate.second, gate.kind == CX);
      }
      entangle(*gate.first, *gate.second, gate.kind == CX);
      return success();
    case CRX: {
      SmallVector<Wire*, 2> conditions{gate.first};
      if (control != nullptr) {
        conditions.push_back(control);
      }
      return conjunction(conditions, owner, [&](Wire* condition) {
        if (failed(condition->append(builder, -gate.pi / 2, gate.angle,
                                     -gate.factor / 2))) {
          return failure();
        }
        return xPhase(*gate.second, condition, gate.pi, gate.angle,
                      gate.factor);
      });
    }
    }
    llvm_unreachable("unknown ZX primitive");
  }

  LogicalResult standard(qco::UnitaryOpInterface gate, Wire* control,
                         bool inverse) {
    using enum PrimitiveKind;
    Operation& op = *gate.getOperation();
    if (isa<qco::BarrierOp, qco::IdOp>(op)) {
      return success();
    }
    if (control == nullptr && isa<qco::SWAPOp>(op)) {
      // Exchange pending states, including an unmaterialized zero input.
      std::swap(wires[position(gate.getInputTarget(0))],
                wires[position(gate.getInputTarget(1))]);
      return success();
    }
    SmallVector<Angle, 3> params;
    for (auto parameter : gate.getParameters()) {
      const auto angle = angles.lookup(parameter);
      if (angle.denominator != 1 &&
          (!isa<qco::GPhaseOp>(op) || angle.denominator != 2)) {
        return op.emitOpError("ZX requires a gate angle modulo 4π, "
                              "but the angle still has denominator ")
               << angle.denominator;
      }
      params.push_back(angle.numerator);
    }
    SmallVector<Primitive, 16> primitives;
    const auto basis = [&](Primitive p) {
      // A matched change of basis and its inverse preserve the identity
      // branch of a controlled operation.
      p.unconditional = true;
      primitives.push_back(p);
    };
    const auto undoBasis = [&] {
      for (size_t i = primitives.size(); i > 0; --i) {
        auto p = primitives[i - 1];
        if (p.unconditional) {
          p.invert();
          primitives.push_back(p);
        }
      }
    };
    if (isa<qco::GPhaseOp>(op)) {
      primitives.push_back({
          Global,
          nullptr,
          nullptr,
          0,
          params[0],
          2 / angles.lookup(gate.getParameter(0)).denominator,
      });
    } else if (gate.getNumTargets() == 1) {
      auto* w = &wire(gate.getInputTarget(0));
      auto z = [&](int64_t pi, Angle angle = {}, int64_t factor = 2) {
        primitives.push_back({Z, w, nullptr, pi, angle, factor});
      };
      auto x = [&](int64_t pi, Angle angle = {}, int64_t factor = 2) {
        primitives.push_back({X, w, nullptr, pi, angle, factor});
      };
      if (isa<qco::HOp>(op)) {
        primitives.push_back({H, w});
      } else if (isa<qco::YOp>(op)) {
        z(PI_PHASE);
        x(PI_PHASE);
        primitives.push_back({Global, nullptr, nullptr, 4});
      } else if (isa<qco::XOp, qco::SXOp, qco::SXdgOp>(op)) {
        x(isa<qco::XOp>(op) ? PI_PHASE : isa<qco::SXOp>(op) ? 4 : -4);
      } else if (isa<qco::ZOp, qco::SOp, qco::SdgOp, qco::TOp, qco::TdgOp>(
                     op)) {
        z(isa<qco::ZOp>(op)     ? PI_PHASE
          : isa<qco::SOp>(op)   ? 4
          : isa<qco::SdgOp>(op) ? -4
          : isa<qco::TOp>(op)   ? 2
                                : -2);
      } else if (isa<qco::POp>(op)) {
        z(0, params[0]);
      } else if (isa<qco::U2Op>(op)) {
        z(PI_PHASE, params[1]);
        primitives.push_back({H, w});
        z(0, params[0]);
      } else if (isa<qco::RXOp, qco::RYOp, qco::RZOp, qco::ROp, qco::UOp>(op)) {
        primitives.push_back({Global, nullptr, nullptr, 0, params[0], -1});
        if (isa<qco::UOp>(op)) {
          z(-4, params[2]);
          x(0, params[0]);
          z(4, params[1]);
        } else if (isa<qco::ROp, qco::RYOp>(op)) {
          basis(isa<qco::ROp>(op) ? Primitive{Z, w, nullptr, 0, params[1], -2}
                                  : Primitive{Z, w, nullptr, -4});
          x(0, params[0]);
          undoBasis();
        } else if (isa<qco::RXOp>(op)) {
          x(0, params[0]);
        } else {
          z(0, params[0]);
        }
      } else {
        return op.emitError("unsupported QCO gate");
      }
    } else if (gate.getNumTargets() == 2) {
      auto* a = &wire(gate.getInputTarget(0));
      auto* b = &wire(gate.getInputTarget(1));
      if (isa<qco::SWAPOp>(op)) {
        primitives.push_back({Swap, a, b});
      } else if (isa<qco::iSWAPOp>(op)) {
        primitives.append(
            {{Swap, a, b}, {Z, a, nullptr, 4}, {Z, b, nullptr, 4}, {CZ, a, b}});
      } else if (isa<qco::DCXOp>(op)) {
        primitives.append({{CX, a, b}, {CX, b, a}});
      } else if (qco::isSingleAngleRotation(&op) || isa<qco::ECROp>(op)) {
        using mqt::PauliAxis;
        const bool ecr = isa<qco::ECROp>(op);
        const auto [left, right] = ecr ? std::array{PauliAxis::Z, PauliAxis::X}
                                       : qco::getPauliAxes(&op);
        if (left == PauliAxis::Y) {
          basis({Z, a, nullptr, -4});
          basis({Z, b, nullptr, -4});
        }
        if (left != PauliAxis::Z) {
          basis({H, a});
        }
        if (right != PauliAxis::Z) {
          basis({H, b});
        }
        basis({CX, a, b});
        if (ecr) {
          primitives.append(
              {{Global, nullptr, nullptr, -2}, {Z, b, nullptr, 4}});
        } else {
          primitives.append({
              {Global, nullptr, nullptr, 0, params[0], -1},
              {Z, b, nullptr, 0, params[0]},
          });
        }
        undoBasis();
        if (ecr) {
          primitives.push_back({X, a, nullptr, PI_PHASE});
        }
      } else if (isa<qco::XXPlusYYOp, qco::XXMinusYYOp>(op)) {
        const bool minus = isa<qco::XXMinusYYOp>(op);
        basis({Z, a, nullptr, 0, params[1], minus ? -2 : 2});
        basis({CX, a, b});
        if (minus) {
          basis({X, b, nullptr, PI_PHASE});
        }
        primitives.push_back({CRX, b, a, 0, params[0]});
        undoBasis();
      } else {
        return op.emitError("unsupported QCO gate");
      }
    } else if (isa<qco::RCCXOp>(op)) {
      auto* a = &wire(gate.getInputTarget(0));
      auto* b = &wire(gate.getInputTarget(1));
      auto* t = &wire(gate.getInputTarget(2));
      llvm::append_range(primitives, rccx(a, b, t));
    } else {
      return op.emitError("unsupported QCO gate");
    }
    const auto emit = [&](Primitive p) {
      return failed(
          emitPrimitive(p, p.unconditional ? nullptr : control, inverse, op));
    };
    if (inverse ? llvm::any_of(llvm::reverse(primitives), emit)
                : llvm::any_of(primitives, emit)) {
      return op.emitError("phase overflow while lowering gate");
    }
    return success();
  }

  LogicalResult unitary(qco::UnitaryOpInterface gate, Wire* control = nullptr,
                        bool inverse = false, size_t depth = 0,
                        bool apply = true) {
    Operation& op = *gate.getOperation();
    if (!isa<qco::CtrlOp, qco::InvOp, qco::PowOp>(op)) {
      return apply ? standard(gate, control, inverse) : success();
    }
    if (depth >= budget.limits.maxCallDepth) {
      return interrupt(&op, "ZX expansion exceeded the call-depth limit");
    }
    // A validated single controlled Pauli has no classical side effects.
    // Avoid materializing inactive controls initialized to zero.
    if (auto ctrl = dyn_cast<qco::CtrlOp>(op); apply && ctrl) {
      if (auto* inner = qco::getSingleTargetGate(ctrl);
          isa_and_present<qco::XOp, qco::ZOp>(inner)) {
        const auto inactive =
            llvm::any_of(ctrl.getInputControls(), [&](Value input) {
              return !wires[position(input)].node;
            });
        const auto count =
            ctrl.getNumControls() + static_cast<size_t>(control != nullptr);
        if (inactive || (count != 0 && count <= 2)) {
          if (failed(consume(&op))) {
            return failure();
          }
          if (inactive) {
            return success();
          }
          const bool x = isa<qco::XOp>(inner);
          auto& target = wire(ctrl.getInputTarget(0));
          auto& first =
              control != nullptr ? *control : wire(ctrl.getInputControl(0));
          if (count == 1) {
            entangle(first, target, x);
            return success();
          }
          return ccz(first,
                     wire(ctrl.getInputControl(control != nullptr ? 0 : 1)),
                     target, x);
        }
      }
    }
    auto& region = op.getRegion(0).front();
    for (auto [arg, target] :
         llvm::zip_equal(region.getArguments(), gate.getInputTargets())) {
      layout.positions[arg] = position(target);
    }
    SmallVector<qco::UnitaryOpInterface> body;
    for (auto& nested : region.without_terminator()) {
      if (failed(consume(&nested))) {
        return failure();
      }
      if (auto inner = dyn_cast<qco::UnitaryOpInterface>(nested)) {
        body.push_back(inner);
        for (auto output : inner.getOutputQubits()) {
          layout.positions[output] = position(inner.getInputForOutput(output));
        }
      } else if (failed(lowerAngle(nested, builder, angles))) {
        return failure();
      }
    }
    uint64_t repetitions = 1;
    if (auto power = dyn_cast<qco::PowOp>(op)) {
      auto exponent = power.getExponentValue();
      if (!exponent || !mqt::isIntegerExponent(*exponent)) {
        return op.emitError("expected a literal integral power");
      }
      if (body.size() == 1) {
        exponent = mqt::reduceGateExponent(
            *exponent, mqt::getFixedGatePowerPeriod(
                           body.front()->getName().stripDialect()));
      }
      const auto count = std::abs(*exponent);
      if (count >= 0x1p64 || count > static_cast<double>(remaining)) {
        return interrupt(&op);
      }
      repetitions = static_cast<uint64_t>(count);
      inverse = inverse != (*exponent < 0);
    } else if (isa<qco::InvOp>(op)) {
      inverse = !inverse;
    }
    // QCO evaluates classical expressions even inside a zeroth power.
    if (!apply || repetitions == 0) {
      for (auto inner : body) {
        if (failed(unitary(inner, nullptr, false, depth + 1, false))) {
          return failure();
        }
      }
      return success();
    }
    SmallVector<Wire*> controls;
    if (control != nullptr) {
      controls.push_back(control);
    }
    for (auto input : gate.getInputControls()) {
      controls.push_back(&wire(input));
    }
    return conjunction(controls, op, [&](Wire* condition) {
      const auto emit = [&](qco::UnitaryOpInterface inner) {
        builder.setLoc(inner.getLoc());
        return failed(unitary(inner, condition, inverse, depth + 1));
      };
      for (uint64_t i = 0; i < repetitions; ++i) {
        // Count each extra body visit, including an empty repetition.
        if (i != 0 && failed(consume(&op, region.getOperations().size()))) {
          return failure();
        }
        if (inverse ? llvm::any_of(llvm::reverse(body), emit)
                    : llvm::any_of(body, emit)) {
          return failure();
        }
      }
      return success();
    });
  }

  LogicalResult consume(Operation* op, size_t count = 1) {
    if (remaining < count || budget.limits.stop.stop_requested()) {
      return interrupt(op);
    }
    remaining -= count;
    return success();
  }

  LogicalResult
  interrupt(Operation* op,
            StringRef reason = "ZX expansion exceeded the step limit") {
    budget.interrupted = true;
    return op->emitError(budget.limits.stop.stop_requested()
                             ? "ZX expansion cancelled"
                             : reason);
  }

  static bool supported(Type type) {
    return type.isF64() || qco::isLinearQubitType(type);
  }

  // Linearity already ties quantum results to their inputs. Rebind only
  // block arguments and angles, reusing the slots on each nonrecursive visit.
  void bind(ValueRange from, ValueRange to) {
    for (auto [input, output] : llvm::zip_equal(from, to)) {
      if (output.getType().isF64()) {
        angles[output] = angles.lookup(input);
      } else if (isa<BlockArgument>(output)) {
        layout.positions[output] = position(input);
      }
    }
  }

  LogicalResult call(CallOpInterface op) {
    auto callee =
        dyn_cast_or_null<func::FuncOp>(op.resolveCallableInTable(&symbols));
    if (!callee || !callee.getBody().hasOneBlock() ||
        !isa<func::ReturnOp>(callee.front().back()) ||
        llvm::is_contained(calls, callee) ||
        !llvm::all_of(callee.getArgumentTypes(), supported) ||
        !llvm::all_of(callee.getResultTypes(), supported)) {
      return op.emitError(
          "expected a nonrecursive call with qubits, registers and f64 angles");
    }
    if (calls.size() >= budget.limits.maxCallDepth) {
      return interrupt(op, "ZX expansion exceeded the call-depth limit");
    }
    bind(op.getArgOperands(), callee.getArguments());
    calls.push_back(callee);
    if (failed(block(callee.front()))) {
      return failure();
    }
    calls.pop_back();
    bind(callee.front().back().getOperands(), op->getResults());
    return success();
  }

  LogicalResult repeat(scf::ForOp loop) {
    auto start = getConstantAPIntValue(loop.getLowerBound());
    const auto step = getConstantAPIntValue(loop.getStep());
    const auto trips = loop.getStaticTripCount();
    if (!start || !step || step->first.isZero() ||
        (!loop.getUnsignedCmp() && step->first.isNegative()) || !trips ||
        qco::hasLinearQubitCapture(loop) ||
        !llvm::all_of(loop.getResultTypes(), supported)) {
      return loop.emitError(
          "expected a static loop carrying qubits, registers or f64 angles");
    }
    if (trips->ugt(remaining)) {
      return interrupt(loop);
    }
    if (trips->isZero()) {
      bind(loop.getInitArgs(), loop.getResults());
      return success();
    }
    bind(loop.getInitArgs(), loop.getRegionIterArgs());
    const bool carriesAngles = llvm::any_of(
        loop.getResultTypes(), [](Type type) { return type.isF64(); });
    auto iv = loop.getInductionVar();
    const bool usesIndex = iv.getType().isIndex() && !iv.use_empty();
    auto& value = start->first;
    for (auto n = trips->getZExtValue(); n != 0; --n) {
      if (usesIndex) {
        indices[iv] = value.getSExtValue();
      }
      if (failed(block(*loop.getBody()))) {
        return failure();
      }
      if (carriesAngles) {
        // Snapshot all yields before rebinding. Two angles can exchange places.
        bind(loop.getBody()->back().getOperands(), loop.getResults());
        bind(loop.getResults(), loop.getRegionIterArgs());
      }
      bool overflow = false;
      value = loop.getUnsignedCmp() ? value.uadd_ov(step->first, overflow)
                                    : value.sadd_ov(step->first, overflow);
      if (overflow) {
        return loop.emitError("induction variable would overflow");
      }
    }
    return success();
  }

  [[nodiscard]] std::optional<unsigned> slot(Value tensor, Value index) const {
    const auto iv = indices.find(index);
    const auto i = iv == indices.end() ? getConstantIntValue(index).value_or(-1)
                                       : iv->second;
    if (i < 0 || i >= cast<RankedTensorType>(tensor.getType()).getDimSize(0)) {
      return std::nullopt;
    }
    return position(tensor) + static_cast<unsigned>(i);
  }

  LogicalResult block(Block& body) {
    // Count the terminator as the block entry, including empty iterations.
    for (auto& op : body) {
      if (failed(consume(&op))) {
        return failure();
      }
      if (&op != &body.back() && failed(lower(op))) {
        return failure();
      }
      // Flat owned circuits skip origin analysis. Keep only the live wires.
      if (auto gate = dyn_cast<qco::WireOpInterface>(op);
          gate && layout.origins.empty()) {
        for (auto [input, output] :
             llvm::zip_equal(gate.getInputQubits(), gate.getOutputQubits())) {
          layout.positions[output] = layout.positions.at(input);
          layout.positions.erase(input);
        }
      }
    }
    return success();
  }

  LogicalResult lower(Operation& op) {
    // OpenQASM can leave a dead cast of the induction variable.
    if (isa<qco::SinkOp, qtensor::DeallocOp, arith::ConstantIndexOp,
            arith::ConstantIntOp>(op) ||
        (isa<arith::IndexCastOp>(op) && op.use_empty())) {
      return success();
    }
    if (isa<qco::AllocOp, qco::StaticOp, qtensor::AllocOp>(op)) {
      if (!layout.positions.contains(op.getResult(0))) {
        return op.emitError("expected a program wire");
      }
      return success();
    }
    if (auto extract = dyn_cast<qtensor::ExtractOp>(op)) {
      auto id = slot(extract.getTensor(), extract.getIndex());
      if (!id || extracted.test(*id)) {
        return op.emitError("expected an available register slot");
      }
      extracted.set(*id);
      layout.positions[extract.getResult()] = *id;
      return success();
    }
    if (auto insert = dyn_cast<qtensor::InsertOp>(op)) {
      auto id = slot(insert.getDest(), insert.getIndex());
      auto root = layout.origin(insert.getScalar());
      if (!id || !root.getDefiningOp<qtensor::ExtractOp>() ||
          position(root) != *id) {
        return op.emitError("expected the original register slot");
      }
      extracted.reset(*id);
      return success();
    }
    if (isa<func::CallOp, qco::CallOp>(op)) {
      return call(cast<CallOpInterface>(op));
    }
    if (auto loop = dyn_cast<scf::ForOp>(op)) {
      return repeat(loop);
    }
    builder.setLoc(op.getLoc());
    if (readout) {
      if (auto measure = dyn_cast<qco::MeasureOp>(op)) {
        const auto id = position(measure.getQubitIn());
        measured.resize(wires.size());
        measured.set(id);
        return readout(op, layout.outputs[id]);
      }
      if (auto store = dyn_cast<cbit::StoreOp>(op)) {
        return readout(op, indices.lookup(store.getIndex()));
      }
      if (auto load = dyn_cast<cbit::LoadOp>(op)) {
        return readout(op, indices.lookup(load.getIndex()));
      }
      if (isa<cbit::AllocOp, cbit::WriteOp>(op)) {
        return readout(op, 0);
      }
      if (!measured.empty() && !isa<qco::BarrierOp>(op)) {
        if (auto gate = dyn_cast<qco::UnitaryOpInterface>(op);
            gate && llvm::any_of(gate.getInputQubits(), [&](Value input) {
              return measured.test(position(input));
            })) {
          return op.emitError("gate on a measured wire");
        }
      }
    }
    if (isa<qco::DelayOp>(op)) {
      return success();
    }
    if (auto gate = dyn_cast<qco::UnitaryOpInterface>(op)) {
      return unitary(gate);
    }
    return lowerAngle(op, builder, angles);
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
  Operation* root = function;
  // Calls need module verification for symbol signatures and callee origins.
  auto calls = function.walk([](Operation* op) {
    return isa<func::CallOp, qco::CallOp>(op) ? WalkResult::interrupt()
                                              : WalkResult::advance();
  });
  if (calls.wasInterrupted()) {
    root = function->getParentOfType<ModuleOp>();
    if (root == nullptr) {
      function.emitError("expected an enclosing module for circuit calls");
      return {};
    }
  }
  if (failed(verify(root)) || failed(qco::verifyLinearity(root, origins))) {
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
  return zx::detail::Lowering{}.lower(function, layout);
}

OwningOpRef<DiagramOp>
mlir::zx::detail::Lowering::lower(func::FuncOp function, CircuitWires& layout,
                                  ReadoutVisitor readout) {
  if (!function.getBody().hasOneBlock() ||
      !isa<func::ReturnOp>(function.front().back())) {
    function.emitError("expected a single block returning its qubits");
    return {};
  }
  auto* context = function.getContext();
  context->getOrLoadDialect<ZXDialect>();
  Circuit circuit(function, layout, *this);
  circuit.readout = readout;
  auto& builder = circuit.builder;
  SmallVector<Attribute> signature;
  OwningOpRef<DiagramOp> diagram{DiagramOp::create(
      builder, builder.getArrayAttr({}), int64_t{0},
      builder.getDictionaryAttr({}), int64_t{0}, Attribute{})};
  builder.createBlock(&diagram->getBody());
  auto node = NodeType::get(context);
  const bool transpose = readout && zeroInputs.empty();
  const auto port = [&](unsigned index, bool input) {
    return input != transpose
               ? InputOp::create(builder, node, index).getNode()
               : OutputOp::create(builder, node, index).getNode();
  };
  // Omitted inputs start in |0>. Keep their data outputs open.
  unsigned nextInput = 0;
  for (auto [index, position] : llvm::enumerate(layout.inputs)) {
    if (zeroInputs.empty() || !zeroInputs[index]) {
      circuit.wires[position].node = port(nextInput++, true);
    }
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
    circuit.angles[arg] = {{builder.getDictionaryAttr(term), {}}};
  }
  diagram->setSignatureAttr(builder.getArrayAttr(signature));
  if (failed(circuit.block(function.front()))) {
    return {};
  }
  builder.setLoc(function.front().back().getLoc());
  for (auto [position, index] : llvm::enumerate(layout.outputs)) {
    const bool project = index >= layout.inputs.size();
    if (project && !circuit.wires[position].node) {
      continue;
    }
    auto& wire = circuit.wire(position);
    wire.flush(builder);
    auto output = project ? circuit.zero() : port(index, false);
    EdgeOp::create(builder, wire.node, output, wire.hadamard != project);
  }
  const auto scalar = circuit.scalar.get(builder);
  diagram->setScalarPiEighths(circuit.eighths);
  diagram->setScalarCoefficientsAttr(scalar.terms);
  diagram->setScalarRadianOffsetAttr(scalar.radians);
  diagram->setSqrt2Power(circuit.sqrt2Power);
  return diagram;
}
