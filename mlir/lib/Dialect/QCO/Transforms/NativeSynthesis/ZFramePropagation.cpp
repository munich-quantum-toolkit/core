/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "mqt/Compiler/Target.h"
#include "mqt/Dialect/MQT/Utils/Angles.h"
#include "mqt/Dialect/MQT/Utils/Modifiers.h"
#include "mqt/Dialect/MQT/Utils/Parameters.h"
#include "mqt/Dialect/QCO/IR/QCOInterfaces.h"
#include "mqt/Dialect/QCO/IR/QCOOps.h"
#include "mqt/Dialect/QCO/QCOUtils.h"
#include "mqt/Dialect/QCO/Transforms/Decomposition/Euler.h"
#include "mqt/Dialect/QCO/Transforms/NativeSynthesis/SingleQubitFusion.h"
#include "mqt/Dialect/QCO/Utils/Matrix.h"
#include "mqt/Dialect/QTensor/IR/QTensorOps.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Dominance.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/Visitors.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"

#include <array>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <numbers>
#include <optional>
#include <utility>
#include <variant>

namespace mlir::qco::decomposition {

static bool isZero(const RotationParameter& value) {
  const auto constant = mqt::parameterToConstantDouble(value);
  return constant && std::abs(*constant) <= mqt::PARAMETER_COMPARISON_TOLERANCE;
}

namespace {

struct ZFrame {
  // Keep native RZ terms intact until inverse angles can cancel. Equatorial
  // pulses need intermediate sums, so accumulate those in a binary tree.
  SmallVector<Value, 4> sums;
  double offset = 0.;
  size_t order = 0;
  ROp last{};

  [[nodiscard]] bool empty() const { return offset == 0. && sums.empty(); }

  void append(OpBuilder& builder, Location loc, RotationParameter angle) {
    if (auto literal = mqt::parameterToConstantDouble(angle)) {
      offset = mqt::reduceAngle(offset + *literal, 4. * std::numbers::pi);
      return;
    }
    auto term = std::get<Value>(angle);
    for (auto& partial : sums) {
      if (!partial) {
        partial = term;
        return;
      }
      term = arith::AddFOp::create(builder, loc, partial, term);
      partial = {};
    }
    sums.push_back(term);
  }

  Value emit(OpBuilder& builder, Location loc, Value wire,
             RotationParameter theta, RotationParameter axis) {
    last = ROp::create(builder, loc, wire,
                       mqt::variantToValue(builder, loc, theta),
                       mqt::variantToValue(builder, loc, axis));
    return last.getQubitOut();
  }

  /// Emit a pulse in the current frame and keep any residual Z rotation.
  Value pulse(RewriterBase& builder, Location loc, Value wire,
              SingleQubitBasis basis, RotationParameter theta,
              RotationParameter axis) {
    const auto add = [&](RotationParameter a, RotationParameter b) {
      return addRotationParameters(builder, loc, a, b);
    };
    const auto shifted = [&](double scale) {
      return empty() ? axis
                     : add(axis, mqt::scaleParameter(
                                     builder, loc, value(builder, loc), scale));
    };
    constexpr double pi = std::numbers::pi;
    constexpr double halfPi = pi / 2.;

    theta = normalizeRotationParameter(builder, loc, theta);
    // R(t,p) RZ(z) = RZ(z) R(t,p-z). Only combine a literal with a
    // runtime angle to avoid building long chains of symbolic sums.
    if (last && last.getQubitOut() == wire && sums.empty() &&
        mqt::valueToDouble(last.getTheta()).has_value() !=
            mqt::parameterToConstantDouble(theta).has_value()) {
      const auto previous = mqt::valueToDouble(last.getPhi());
      const auto current = mqt::parameterToConstantDouble(axis);
      const auto phase =
          previous && current
              ? mqt::classifyPhaseGate(*previous - *current + offset)
              : std::nullopt;
      if (phase == mqt::PhaseGate::Identity || phase == mqt::PhaseGate::Z) {
        const double sign = phase == mqt::PhaseGate::Z ? -1. : 1.;
        theta = add(theta,
                    mqt::scaleParameter(builder, loc, last.getTheta(), sign));
        wire = last.getQubitIn();
        builder.replaceOp(last, wire);
        last = {};
      }
    }
    if (const auto polar = mqt::parameterToConstantDouble(theta)) {
      const auto wrapped = mqt::normalizeAngle(*polar);
      emitGPhaseIfNeeded(builder, loc, (*polar - wrapped) / 2.);
      if (std::abs(wrapped) <= MATRIX_TOLERANCE) {
        return wire;
      }
      if (std::abs(std::abs(wrapped) - pi) <= MATRIX_TOLERANCE) {
        // R(pi,p) RZ(z) = R(pi,p-z/2).
        if (wrapped < 0.) {
          axis = add(axis, pi);
        }
        axis = shifted(-.5);
        sums.clear();
        offset = 0.;
        return emit(builder, loc, wire, pi, axis);
      }
      theta = wrapped;
    }
    axis = shifted(-1.);
    if (basis == SingleQubitBasis::R) {
      return emit(builder, loc, wire, theta, axis);
    }
    if (const auto polar = mqt::parameterToConstantDouble(theta);
        polar && std::abs(std::abs(*polar) - halfPi) <= MATRIX_TOLERANCE) {
      return emit(builder, loc, wire, halfPi,
                  *polar < 0. ? add(axis, pi) : axis);
    }
    // R(t,p) = RZ(-t) GPi2(p+t-pi/2) GPi2(p+pi/2).
    wire = emit(builder, loc, wire, halfPi, add(axis, halfPi));
    append(builder, loc, mqt::scaleParameter(builder, loc, theta, -1.));
    return emit(builder, loc, wire, halfPi, add(add(axis, -halfPi), theta));
  }

  RotationParameter nativeAngle(OpBuilder& builder, Location loc) const {
    if (sums.empty()) {
      return offset;
    }
    auto angle =
        sums.size() == 1 ? sums.front() : sumRotationAngles(builder, loc, sums);
    if (offset == 0.) {
      return angle;
    }
    return addRotationParameters(
        builder, loc, offset, normalizeRotationParameter(builder, loc, angle));
  }

  RotationParameter value(OpBuilder& builder, Location loc) const {
    RotationParameter result = offset;
    for (Value partial : llvm::reverse(sums)) {
      if (partial) {
        result = addRotationParameters(builder, loc, result, partial);
      }
    }
    return result;
  }
};

} // namespace

bool commutesWithZFrames(UnitaryOpInterface gate) {
  if (auto controlled = dyn_cast<CtrlOp>(gate.getOperation())) {
    auto body =
        mqt::getSoleBodyUnitary<UnitaryOpInterface>(*controlled.getBody());
    return body && isa<ZOp, RZOp, POp>(body.getOperation());
  }
  return isa<RZZOp>(gate.getOperation());
}

/// A controlled unitary leaves the computational basis of each control intact.
static bool commutesWithZFrameOn(UnitaryOpInterface gate, Value input) {
  return llvm::is_contained(gate.getInputControls(), input) ||
         commutesWithZFrames(gate) ||
         (isa<RZXOp>(gate) && gate.getInputQubit(0) == input);
}

// A Z half turn anticommutes with X and Y. Moving it through a Pauli
// rotation reverses the angle, which must be legal at every placement.
static bool canNegateAngle(Operation* op, std::optional<double> frameAngle,
                           const CompilerTarget& target) {
  if (!frameAngle || mqt::classifyPhaseGate(*frameAngle) != mqt::PhaseGate::Z) {
    return false;
  }
  using Gate = CompilerTarget::GateKind;
  return (isa<RXXOp>(op) && target.supportsUnrestricted(Gate::RXX)) ||
         (isa<RYYOp>(op) && target.supportsUnrestricted(Gate::RYY)) ||
         (isa<RZXOp>(op) && target.supportsUnrestricted(Gate::RZX));
}

// Reset and measurement leave a computational basis state, the latter in
// each classical branch. A fresh program input is zero before its first use.
static bool isBasisState(Value wire, bool freshInputs) {
  const auto known = [freshInputs](Value qubit) {
    auto* source = qubit.getDefiningOp();
    return isa_and_present<ResetOp, MeasureOp>(source) ||
           (freshInputs && isa_and_present<AllocOp, StaticOp>(source));
  };
  if (auto extract = wire.getDefiningOp<qtensor::ExtractOp>()) {
    auto tensor = extract.getTensor();
    if (auto slots = tensor.getDefiningOp<qtensor::FromElementsOp>()) {
      return llvm::all_of(slots.getElements(), known);
    }
    return freshInputs && tensor.getDefiningOp<qtensor::AllocOp>();
  }
  return known(wire);
}

LogicalResult propagateZFrames(RewriterBase& rewriter, ModuleOp moduleOp,
                               const CompilerTarget& target,
                               bool preserveUnitary, bool freshInputs) {
  const auto& basis = target.synthesisBasis();
  const bool equatorial = basis && basis->isEquatorial();
  const bool nativeRZ =
      target.supportsUnrestricted(CompilerTarget::GateKind::RZ);
  if (!equatorial && !nativeRZ) {
    return success();
  }
  DominanceInfo dominance;
  const WalkResult result = moduleOp->walk<
      WalkOrder::PreOrder>([&](Operation* parent) {
    // Modifier bodies and their phases belong to the enclosing unitary.
    if (isa<UnitaryOpInterface>(parent)) {
      return WalkResult::skip();
    }
    for (auto& region : parent->getRegions()) {
      for (auto& block : region) {
        DenseMap<Value, ZFrame> frames;
        size_t nextOrder = 0;
        const auto take = [&](Value wire) {
          auto found = frames.find(wire);
          if (found == frames.end()) {
            return ZFrame{.order = nextOrder++};
          }
          auto frame = std::move(found->second);
          frames.erase(found);
          return frame;
        };
        const auto flush = [&](Value wire, Location loc) {
          auto found = frames.find(wire);
          if (found == frames.end()) {
            return;
          }
          OpBuilder::InsertionGuard guard(rewriter);
          auto& frame = found->second;
          auto last = nativeRZ ? ROp{} : frame.last;
          if (last && last.getQubitOut() != wire) {
            if (llvm::all_of(frame.sums, [&](Value angle) {
                  return !angle || dominance.properlyDominates(angle, last);
                })) {
              wire = last.getQubitOut();
              rewriter.setInsertionPoint(last);
            } else {
              last = {};
            }
          }
          const auto angle = equatorial ? frame.value(rewriter, loc)
                                        : frame.nativeAngle(rewriter, loc);
          if (const auto turns = mqt::parameterToConstantDouble(angle);
              !nativeRZ && turns &&
              std::abs(std::sin(*turns / 2.)) < MATRIX_TOLERANCE) {
            emitGPhaseIfNeeded(rewriter, loc, *turns / 2.);
          } else if (!isZero(angle)) {
            auto& use = *wire.use_begin();
            Value output;
            if (nativeRZ) {
              output = RZOp::create(rewriter, loc, wire,
                                    mqt::variantToValue(rewriter, loc, angle));
            } else {
              // RZ(z) R(t,p) = R(pi,p+z/2) R(pi-t,p+pi). This uses the
              // pulse axis directly, even when it carries many runtime angles.
              constexpr double pi = std::numbers::pi;
              RotationParameter p = 0., flip = pi;
              if (last) {
                wire = last.getQubitIn();
                p = last.getPhi();
                flip = addRotationParameters(
                    rewriter, loc, pi,
                    mqt::scaleParameter(rewriter, loc, last.getTheta(), -1.));
              }
              if (!isZero(flip)) {
                wire = frame.emit(rewriter, loc, wire, flip,
                                  addRotationParameters(rewriter, loc, p, pi));
              }
              const auto half = mqt::scaleParameter(rewriter, loc, angle, .5);
              output =
                  frame.emit(rewriter, loc, wire, pi,
                             addRotationParameters(rewriter, loc, p, half));
            }
            rewriter.modifyOpInPlace(use.getOwner(), [&] { use.set(output); });
            if (last) {
              rewriter.eraseOp(last);
            }
          }
          frames.erase(found);
        };
        for (auto iterator = block.begin(); iterator != block.end();) {
          auto& operation = *iterator++;
          // Outside the equatorial basis only RZ can start a frame.
          if (!equatorial && frames.empty() && !isa<RZOp>(operation)) {
            continue;
          }
          rewriter.setInsertionPoint(&operation);
          auto loc = operation.getLoc();
          if (!preserveUnitary && isa<MeasureOp, ResetOp>(operation)) {
            // A Z frame changes only the phase of each measurement
            // branch; reset discards the previous state altogether.
            frames.erase(operation.getOperand(0));
            continue;
          }
          const auto normalized = [&](RotationParameter angle) {
            return normalizeRotationParameter(rewriter, loc, angle);
          };
          auto gate = dyn_cast<UnitaryOpInterface>(operation);
          const bool exchange = !equatorial && isa<SWAPOp, iSWAPOp>(operation);
          if (gate &&
              (exchange || gate.isControlled() ||
               (gate.isTwoQubit() && isSingleAngleRotation(&operation)))) {
            bool negate = false;
            for (auto [i, input] : llvm::enumerate(gate.getInputQubits())) {
              const auto found = frames.find(input);
              if (found == frames.end()) {
                continue;
              }
              if (!exchange && !commutesWithZFrameOn(gate, input)) {
                // Keep a frame with its preceding pulse when they can fuse.
                const auto& frame = found->second;
                if (frame.last || !frame.sums.empty() ||
                    !canNegateAngle(&operation, frame.offset, target)) {
                  flush(input, loc);
                  continue;
                }
                negate = !negate;
              }
              auto output = gate.getOutputQubit(exchange ? 1 - i : i);
              frames.try_emplace(output, take(input));
            }
            if (negate) {
              auto angle = rewriter.createOrFold<arith::NegFOp>(
                  loc, gate.getParameter(0));
              rewriter.modifyOpInPlace(&operation, [&] {
                operation.setOperand(
                    gate.getParameters().getBeginOperandIndex(), angle);
              });
            }
            continue;
          }
          if (gate && gate.isSingleQubit() && !isa<BarrierOp>(operation) &&
              (equatorial || isa<RZOp>(operation))) {
            auto wire = gate.getInputQubit(0);
            // A Z rotation only changes the phase of a basis state.
            const bool phaseOnly =
                !preserveUnitary && isBasisState(wire, freshInputs);
            if (isa<RZOp>(operation) &&
                (phaseOnly || (!preserveUnitary &&
                               isa<MeasureOp, ResetOp>(
                                   *gate.getOutputQubit(0).user_begin())))) {
              rewriter.replaceOp(&operation, wire);
              continue;
            }
            if (!equatorial && !frames.contains(wire)) {
              auto next = dyn_cast<UnitaryOpInterface>(
                  *gate.getOutputQubit(0).user_begin());
              // Leave isolated native rotations and their angles intact.
              if (!next ||
                  (!isa<SWAPOp, iSWAPOp>(next.getOperation()) &&
                   !commutesWithZFrameOn(next, gate.getOutputQubit(0)) &&
                   !canNegateAngle(next.getOperation(),
                                   getLiteralRotationAngle(&operation),
                                   target))) {
                continue;
              }
            }
            auto tail = gate;
            std::optional<std::array<RotationParameter, 4>> fusedAngles;
            if (equatorial) {
              if (auto composed = gate.getUnitaryMatrix<Matrix2x2>()) {
                auto next = dyn_cast<UnitaryOpInterface>(
                    *tail.getOutputQubit(0).user_begin());
                while (next && next->getBlock() == &block &&
                       next.isSingleQubit() && !isa<BarrierOp>(next)) {
                  const auto matrix = next.getUnitaryMatrix<Matrix2x2>();
                  if (!matrix) {
                    break;
                  }
                  composed->premultiplyBy(*matrix);
                  tail = next;
                  next = dyn_cast<UnitaryOpInterface>(
                      *tail.getOutputQubit(0).user_begin());
                }
                if (tail != gate) {
                  const auto angles =
                      anglesFromUnitary(*composed, SingleQubitBasis::ZYZ);
                  // Matrix resynthesis uses the same tolerance as Euler
                  // emission.
                  fusedAngles = {
                      std::abs(angles.theta) <= MATRIX_TOLERANCE ? 0.
                                                                 : angles.theta,
                      angles.phi,
                      angles.lambda,
                      angles.phase,
                  };
                }
              }
            }
            if (nativeRZ && !fusedAngles && isa<ROp>(operation) &&
                !frames.contains(wire) &&
                isSingleQubitBasisGate(&operation, *basis) &&
                !isa<ROp, RZOp>(*gate.getOutputQubit(0).user_begin())) {
              continue;
            }
            auto frame = take(wire);
            if (auto rotation = dyn_cast<RZOp>(operation);
                rotation && !fusedAngles) {
              auto theta = mqt::foldParameter(rotation.getTheta());
              if (!equatorial && std::holds_alternative<Value>(theta)) {
                frame.sums.push_back(std::get<Value>(theta));
              } else {
                frame.append(rewriter, loc, normalized(theta));
              }
            } else if (auto rotation = dyn_cast<ROp>(operation);
                       rotation && !fusedAngles) {
              wire = frame.pulse(rewriter, loc, wire, basis->singleQubit,
                                 rotation.getTheta(),
                                 normalized(rotation.getPhi()));
            } else {
              auto angles = fusedAngles
                                ? fusedAngles
                                : zyzAnglesFromOperation(rewriter, loc, gate);
              if (!angles) {
                operation.emitError("equatorial synthesis requires a known "
                                    "single-qubit unitary");
                return WalkResult::interrupt();
              }
              auto [theta, phi, lambda, phase] = *angles;
              if (!phaseOnly) {
                frame.append(rewriter, loc,
                             addRotationParameters(rewriter, loc, lambda, phi));
              }
              if (!isZero(theta)) {
                // RZ(p) RY(t) RZ(l) = R(t,p+pi/2) RZ(p+l).
                wire =
                    frame.pulse(rewriter, loc, wire, basis->singleQubit, theta,
                                addRotationParameters(rewriter, loc, phi,
                                                      std::numbers::pi / 2.));
              }
              if (!isZero(phase)) {
                GPhaseOp::create(rewriter, loc,
                                 mqt::variantToValue(rewriter, loc, phase));
              }
            }
            if (tail != gate) {
              rewriter.replaceAllUsesWith(tail.getOutputQubit(0), wire);
              while (tail != gate) {
                auto previous =
                    tail.getInputQubit(0).getDefiningOp<UnitaryOpInterface>();
                // The next block operation can be a member of this wire's run.
                if (iterator != block.end() &&
                    &*iterator == tail.getOperation()) {
                  ++iterator;
                }
                rewriter.eraseOp(tail);
                tail = previous;
              }
            }
            rewriter.replaceOp(&operation, wire);
            if (!frame.empty() || frame.last) {
              frames.try_emplace(wire, std::move(frame));
            }
            continue;
          }
          // Frames are local to this block. A successor can use a wire
          // directly without passing it as a branch operand.
          if (operation.getNumRegions() != 0 ||
              operation.getNumSuccessors() != 0) {
            SmallVector<std::pair<size_t, Value>> pending;
            for (const auto& [wire, frame] : frames) {
              pending.emplace_back(frame.order, wire);
            }
            llvm::sort(pending, [](const auto& a, const auto& b) {
              return a.first < b.first;
            });
            for (const auto& [order, wire] : pending) {
              flush(wire, loc);
            }
          } else {
            for (auto operand : llvm::to_vector(operation.getOperands())) {
              flush(operand, loc);
            }
          }
        }
        assert(frames.empty() && "all frames must reach a wire boundary");
      }
    }
    return WalkResult::advance();
  });
  return failure(result.wasInterrupted());
}

} // namespace mlir::qco::decomposition
