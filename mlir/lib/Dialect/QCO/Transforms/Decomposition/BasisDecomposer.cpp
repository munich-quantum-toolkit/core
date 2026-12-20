/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "mqt/Dialect/MQT/Utils/Angles.h"
#include "mqt/Dialect/QCO/IR/QCOOps.h"
#include "mqt/Dialect/QCO/Transforms/Decomposition/Euler.h"
#include "mqt/Dialect/QCO/Transforms/Decomposition/Pauli.h"
#include "mqt/Dialect/QCO/Transforms/Decomposition/Weyl.h"
#include "mqt/Dialect/QCO/Utils/Matrix.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Support/LLVM.h"

#include "llvm/ADT/SmallVector.h"

#include <array>
#include <cmath>
#include <complex>
#include <cstdint>
#include <numbers>
#include <optional>

namespace mlir::qco::decomposition {

using namespace std::complex_literals;

static constexpr double BASIS_PI = std::numbers::pi;
static constexpr double BASIS_PI_OVER_4 = BASIS_PI / 4.0;
static constexpr double INV_SQRT2 = 1.0 / std::numbers::sqrt2;

static constexpr Matrix2x2 K12_R_ARR = Matrix2x2::fromElements(
    Complex{0.0, INV_SQRT2}, INV_SQRT2, -INV_SQRT2, Complex{0.0, -INV_SQRT2});
static constexpr Matrix2x2 K12_L_ARR =
    Matrix2x2::fromElements(Complex{0.5, 0.5}, Complex{0.5, 0.5},
                            Complex{-0.5, 0.5}, Complex{0.5, -0.5});
static constexpr Matrix2x2 K22_L =
    Matrix2x2::fromElements(INV_SQRT2, -INV_SQRT2, INV_SQRT2, INV_SQRT2);
static constexpr Matrix2x2 K22_R = Matrix2x2::fromElements(0, 1, -1, 0);

//===----------------------------------------------------------------------===//
// TwoQubitBasisDecomposer
//===----------------------------------------------------------------------===//

std::optional<TwoQubitBasisDecomposer>
TwoQubitBasisDecomposer::create(const Matrix4x4& basisMatrix) {
  const auto basisWeyl = TwoQubitWeylDecomposition::create(basisMatrix, 1.);
  if (!basisWeyl ||
      std::abs(basisWeyl->a() - BASIS_PI_OVER_4) >
          WEYL_DIAGONALIZATION_TOLERANCE ||
      std::abs(basisWeyl->c()) > WEYL_DIAGONALIZATION_TOLERANCE) {
    return std::nullopt;
  }

  TwoQubitBasisDecomposer decomposer;
  decomposer.basisWeyl = *basisWeyl;
  const auto b = basisWeyl->b();
  const Complex expMinusB = std::exp(-1i * b);
  const Complex expPlusB = std::exp(1i * b);
  const Complex expMinus2B = expMinusB * expMinusB;
  const Complex expPlus2B = expPlusB * expPlusB;
  const double cos2B = expPlus2B.real();
  const double sin2B = expPlus2B.imag();
  const Complex minusIExpMinusB = -1i * expMinusB;
  const Complex minusIExpPlusB = -1i * expPlusB;
  const Complex iExpMinusB = 1i * expMinusB;
  const Complex iSin2B = 1i * sin2B;
  const Complex minusIExpMinus2B = -1i * expMinus2B;
  const Complex iExpPlus2B = 1i * expPlus2B;

  Complex temp{0.5, -0.5};
  const Matrix2x2 k11l =
      Matrix2x2::fromElements(temp * minusIExpMinusB, temp * expMinusB,
                              temp * minusIExpPlusB, temp * -expPlusB);
  const Matrix2x2 k11r =
      Matrix2x2::fromElements(INV_SQRT2 * iExpMinusB, INV_SQRT2 * -expMinusB,
                              INV_SQRT2 * expPlusB, INV_SQRT2 * minusIExpPlusB);
  const Matrix2x2 k32lK21l = Matrix2x2::fromElements(
      INV_SQRT2 * Complex{1., cos2B}, INV_SQRT2 * iSin2B, INV_SQRT2 * iSin2B,
      INV_SQRT2 * Complex{1., -cos2B});
  temp = Complex{0.5, 0.5};
  const Matrix2x2 k21r =
      Matrix2x2::fromElements(temp * minusIExpMinus2B, temp * expMinus2B,
                              temp * iExpPlus2B, temp * expPlus2B);
  const Matrix2x2 k31l =
      Matrix2x2::fromElements(INV_SQRT2 * expMinusB, INV_SQRT2 * expMinusB,
                              INV_SQRT2 * -expPlusB, INV_SQRT2 * expPlusB);
  const Matrix2x2 k31r =
      Matrix2x2::fromElements(1i * expPlusB, 0, 0, -1i * expMinusB);
  const Matrix2x2 k32r =
      Matrix2x2::fromElements(temp * expPlusB, temp * -expMinusB,
                              temp * minusIExpPlusB, temp * minusIExpMinusB);

  const auto k1lDagger = basisWeyl->k1l().adjoint();
  const auto k1rDagger = basisWeyl->k1r().adjoint();
  const auto k2lDagger = basisWeyl->k2l().adjoint();
  const auto k2rDagger = basisWeyl->k2r().adjoint();

  const Matrix2x2 k11lK1lDagger = k11l * k1lDagger;
  const Matrix2x2 k11rK1rDagger = k11r * k1rDagger;
  const Matrix2x2 k2lDaggerK12l = k2lDagger * K12_L_ARR;
  const Matrix2x2 k2rDaggerK12r = k2rDagger * K12_R_ARR;
  const Matrix2x2 iPauliZ = Complex{0.0, 1.0} * ZOp::getUnitaryMatrix();

  decomposer.smb = TwoQubitBasisDecomposer::SmbPrecomputed{
      .u0l = k31l * k1lDagger,
      .u0r = k31r * k1rDagger,
      .u1l = k2lDagger * k32lK21l * k1lDagger,
      .u1ra = k2rDagger * k32r,
      .u1rb = k21r * k1rDagger,
      .u2la = k2lDagger * K22_L,
      .u2lb = k11lK1lDagger,
      .u2ra = k2rDagger * K22_R,
      .u2rb = k11rK1rDagger,
      .u3l = k2lDaggerK12l,
      .u3r = k2rDaggerK12r,
      .q0l = K12_L_ARR.adjoint() * k1lDagger,
      .q0r = K12_R_ARR.adjoint() * iPauliZ * k1rDagger,
      .q1la = k2lDagger * k11l.adjoint(),
      .q1ra = k2rDagger * iPauliZ * k11r.adjoint(),
  };
  return decomposer;
}

uint8_t TwoQubitBasisDecomposer::numBasisGates(
    std::array<double, 3> coordinates) const {
  const auto [a, b, c] = coordinates;
  constexpr double eps = WEYL_DIAGONALIZATION_TOLERANCE;
  if (std::abs(a) <= eps && std::abs(b) <= eps && std::abs(c) <= eps) {
    return 0;
  }
  if (std::abs(a - basisWeyl.a()) <= eps &&
      std::abs(b - basisWeyl.b()) <= eps &&
      std::abs(c - basisWeyl.c()) <= eps) {
    return 1;
  }
  return std::abs(c) <= eps ? 2 : 3;
}

TwoQubitNativeDecomposition TwoQubitBasisDecomposer::twoQubitDecompose(
    const TwoQubitWeylDecomposition& target) const {
  const auto count = numBasisGates(target.coordinates());
  TwoQubitNativeDecomposition result;
  result.globalPhase = mqt::normalizeAngle(target.globalPhase() -
                                           count * basisWeyl.globalPhase() +
                                           (count == 2 ? BASIS_PI : 0.));
  if (count == 0) {
    result.initial = {target.k1l() * target.k2l(), target.k1r() * target.k2r()};
  } else if (count == 1) {
    result.initial = {
        basisWeyl.k2l().adjoint() * target.k2l(),
        basisWeyl.k2r().adjoint() * target.k2r(),
    };
    result.steps.emplace_back().after = {
        target.k1l() * basisWeyl.k1l().adjoint(),
        target.k1r() * basisWeyl.k1r().adjoint(),
    };
  } else {
    result.initial = {smb.u3l * target.k2l(), smb.u3r * target.k2r()};
    result.steps.reserve(count);
    const auto& left = count == 2 ? smb.q1la : smb.u2la;
    const auto& right = count == 2 ? smb.q1ra : smb.u2ra;
    result.steps.emplace_back().after = {
        left * RZOp::unitaryMatrix(-2. * target.a()) * smb.u2lb,
        right * RZOp::unitaryMatrix(2. * target.b()) * smb.u2rb,
    };
    if (count == 3) {
      result.steps.emplace_back().after = {
          smb.u1l,
          smb.u1ra * RZOp::unitaryMatrix(-2. * target.c()) * smb.u1rb,
      };
    }
    result.steps.emplace_back().after = {
        target.k1l() * (count == 2 ? smb.q0l : smb.u0l),
        target.k1r() * (count == 2 ? smb.q0r : smb.u0r),
    };
  }
  return result;
}

SmallVector<Value, 2> TwoQubitBasisDecomposer::emitCartan(
    RewriterBase& rewriter, Location loc, Value qubit0, Value qubit1,
    std::array<Value, 3> angles, const std::array<Matrix2x2, 2>& frames,
    const CompilerTarget::SynthesisBasis& basis, bool swapped) const {
  // Absorb the three quarter turns of SWAP without shifting runtime
  // angles. The second rotation enters this decomposition negated.
  const auto turn = RZOp::unitaryMatrix(BASIS_PI / 2.);
  // Split the same three-gate template at its parameterized RZ factors.
  using Local = TwoQubitNativeDecomposition::Local;
  const auto stage = [](const Local& initial, const Local& after) {
    return TwoQubitNativeDecomposition{
        .initial = initial,
        .steps = {{.after = after}},
    };
  };
  const std::array stages{
      stage(
          {
              smb.u3l * frames[swapped ? 1 : 0].adjoint(),
              smb.u3r * frames[swapped ? 0 : 1].adjoint(),
          },
          {
              swapped ? turn * smb.u2lb : smb.u2lb,
              swapped ? turn.adjoint() * smb.u2rb : smb.u2rb,
          }),
      stage({smb.u2la, smb.u2ra},
            {smb.u1l, swapped ? turn * smb.u1rb : smb.u1rb}),
      stage({Matrix2x2::identity(), smb.u1ra},
            {frames[0] * smb.u0l, frames[1] * smb.u0r}),
  };
  double phase =
      (swapped ? BASIS_PI_OVER_4 : 0.) - 3. * basisWeyl.globalPhase();
  std::array wires{qubit0, qubit1};
  for (size_t i = 0; i < stages.size(); ++i) {
    const auto result =
        emitUnitary2QWeyl(rewriter, loc, wires[0], wires[1], stages[i], basis);
    wires = {result.qubit0, result.qubit1};
    phase += result.globalPhase;
    if (i == 0) {
      wires[0] = synthesizePauliRotation1Q(rewriter, loc, wires[0],
                                           PauliAxis::Z, angles[0], basis);
      if (angles[1]) {
        wires[1] = synthesizePauliRotation1Q(
            rewriter, loc, wires[1], PauliAxis::Z,
            rewriter.createOrFold<arith::NegFOp>(loc, angles[1]), basis);
      }
    } else if (i == 1 && angles[2]) {
      wires[1] = synthesizePauliRotation1Q(rewriter, loc, wires[1],
                                           PauliAxis::Z, angles[2], basis);
    }
  }
  emitGPhaseIfNeeded(rewriter, loc, phase);
  return {wires[0], wires[1]};
}

} // namespace mlir::qco::decomposition
