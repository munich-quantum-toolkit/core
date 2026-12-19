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
#include "llvm/Support/MathExtras.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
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
      return op.emitError("unsupported angle scale");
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
  int64_t quarters = 0;
  AngleSum phase;

  void flush(ImplicitLocOpBuilder& builder, bool needSpider = false) {
    if (quarters == 0 && phase.empty() &&
        (!needSpider || (!hadamard && node.getDefiningOp<ZSpiderOp>()))) {
      return;
    }
    auto angle = phase.get(builder);
    auto next = ZSpiderOp::create(builder, node.getType(), 2 * quarters,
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
    if (angle.terms && failed(phase.add(angle, 2))) {
      flush(builder);
      if (failed(phase.add(angle, 2))) {
        // A whole-angle coefficient can require two half-unit spiders.
        [[maybe_unused]] auto added = phase.add(angle);
        assert(succeeded(added));
        flush(builder);
        added = phase.add(angle);
        assert(succeeded(added));
      }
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
          zx::detail::Lowering& limits)
      : builder(function.getLoc(), function.getContext()), layout(positions),
        budget(limits), calls{function}, remaining(limits.maxSteps),
        extracted(layout.outputs.size()), wires(layout.outputs.size()) {}

  [[nodiscard]] unsigned position(Value value) const {
    return layout.positions.at(layout.origin(value));
  }

  // A degree-one Z spider is |0> + |1>. Apply H and divide by √2
  // at each workspace boundary to prepare |0> or project onto <0|.
  Value zero() {
    --sqrt2Power;
    return ZSpiderOp::create(builder, NodeType::get(builder.getContext()),
                             int64_t{0}, builder.getDictionaryAttr({}),
                             Attribute{})
        .getNode();
  }

  // Materialize a zero input only when used. Idle workspace costs no nodes.
  Wire& wire(unsigned index) {
    auto& w = wires[index];
    if (!w.node) {
      w.node = zero();
      w.hadamard = true;
    }
    return w;
  }

  Wire& wire(Value value) { return wire(position(value)); }

  LogicalResult interrupt(Operation* op) {
    budget.interrupted = true;
    return op->emitError("ZX circuit expansion interrupted");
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
    if (calls.size() >= budget.maxCallDepth) {
      return interrupt(op);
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
      if (remaining == 0 || budget.stop.stop_requested()) {
        return interrupt(&op);
      }
      --remaining;
      if (&op != &body.back() && failed(lower(op))) {
        return failure();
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
    if (isa<qco::BarrierOp, qco::IdOp>(op)) {
      return success();
    }
    if (auto swap = dyn_cast<qco::SWAPOp>(op)) {
      std::swap(wires[position(swap.getInputTarget(0))],
                wires[position(swap.getInputTarget(1))]);
      return success();
    }
    if (auto ctrl = dyn_cast<qco::CtrlOp>(op)) {
      auto* gate = qco::getSingleTargetGate(ctrl);
      if (ctrl.getNumControls() != 1 ||
          !isa_and_present<qco::XOp, qco::ZOp>(gate)) {
        return op.emitError("expected a single controlled X or Z");
      }
      auto& control = wires[position(ctrl.getInputControl(0))];
      if (!control.node) {
        return success(); // An untouched zero control disables the gate.
      }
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
      if (angle.denominator > 2) {
        return op.emitError("expected a global phase modulo 2π");
      }
      if (failed(scalar.add(angle.numerator)) ||
          (angle.denominator == 1 && failed(scalar.add(angle.numerator)))) {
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
    } else if (isa<qco::POp, qco::RZOp, qco::RXOp, qco::RYOp, qco::UOp,
                   qco::U2Op, qco::ROp>(op)) {
      SmallVector<Angle, 3> params;
      for (auto parameter : gate.getParameters()) {
        const auto angle = angles.lookup(parameter);
        if (angle.denominator != 1) {
          return op.emitError("expected a gate angle modulo 4π");
        }
        params.push_back(angle.numerator);
      }
      if (isa<qco::U2Op>(op)) {
        // U2(phi, lambda) = P(phi) H Z P(lambda).
        w.append(builder, 4, params[1]);
        w.h(builder);
        w.append(builder, 0, params[0]);
        return success();
      }
      auto theta = params[0];
      if (!isa<qco::POp>(op) && failed(scalar.add(theta, -1))) {
        return op.emitError("scalar phase overflow");
      }
      if (isa<qco::UOp>(op)) {
        // U = P(phi) RY(theta) P(lambda), RY = S RX(theta) S†.
        w.append(builder, -2, params[2]);
        w.x(builder, 0, theta);
        w.append(builder, 2, params[1]);
      } else if (isa<qco::ROp>(op)) {
        AngleSum negative;
        if (failed(negative.add(params[1], -1))) {
          return op.emitError("phase overflow");
        }
        w.append(builder, 0, negative.get(builder));
        w.x(builder, 0, theta);
        w.append(builder, 0, params[1]);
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
  return zx::detail::Lowering{}.lower(function);
}

OwningOpRef<DiagramOp>
mlir::zx::detail::Lowering::lower(func::FuncOp function) {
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
  return lower(function, layout);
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
