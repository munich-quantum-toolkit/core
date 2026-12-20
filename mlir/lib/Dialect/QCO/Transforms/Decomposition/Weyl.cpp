/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "mqt/Dialect/QCO/Transforms/Decomposition/Weyl.h"

#include "mqt/Compiler/Target.h"
#include "mqt/Dialect/MQT/Utils/Modifiers.h"
#include "mqt/Dialect/MQT/Utils/Parameters.h"
#include "mqt/Dialect/QCO/IR/QCOOps.h"
#include "mqt/Dialect/QCO/Transforms/Decomposition/Euler.h"
#include "mqt/Dialect/QCO/Transforms/Decomposition/Pauli.h"
#include "mqt/Dialect/QCO/Utils/Matrix.h"
#include "mqt/Support/RandomSeed.h"

#include "mlir/IR/Builders.h"
#include "mlir/IR/Location.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/Support/LLVM.h"

#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/FormatVariadic.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <numbers>
#include <optional>
#include <random>
#include <tuple>
#include <utility>

namespace mlir::qco::decomposition {

using namespace std::complex_literals;

namespace {

enum class Specialization : std::uint8_t {
  General,
  IdEquiv,
  SWAPEquiv,
  PartialSWAPEquiv,
  PartialSWAPFlipEquiv,
  ControlledEquiv,
  MirrorControlledEquiv,
  FSimaabEquiv,
  FSimabbEquiv,
  FSimabmbEquiv,
};

struct ChamberState {
  std::array<double, 3> cs{};
  Matrix2x2 k1l;
  Matrix2x2 k1r;
  Matrix2x2 k2l;
  Matrix2x2 k2r;
  double globalPhase{};
  double a{};
  double b{};
  double c{};
};

} // namespace

static constexpr double WEYL_PI = std::numbers::pi;
static constexpr double WEYL_PI_OVER_4 = WEYL_PI / 4.0;
/// CX with the control on the first (high-bit) qubit.
static constexpr Matrix4x4 CANONICAL_CONTROLLED_X =
    Matrix4x4::fromElements(1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0,
                            0.0, 1.0, 0.0, 0.0, 1.0, 0.0);

static constexpr Matrix4x4 CANONICAL_CONTROLLED_Z =
    Matrix4x4::fromDiagonal(1., 1., 1., -1.);

const TwoQubitBasisDecomposer&
cachedNativeBasisDecomposer(const CompilerTarget::GateKind entangler) {
  using GateKind = CompilerTarget::GateKind;
  const auto create = [](const Matrix4x4& matrix) {
    const auto decomposer = TwoQubitBasisDecomposer::create(matrix);
    if (!decomposer) {
      llvm::reportFatalInternalError("invalid native synthesis basis");
    }
    return *decomposer;
  };
  switch (entangler) {
  case GateKind::RXX: {
    static const auto DECOMPOSER =
        create(RXXOp::unitaryMatrix(std::numbers::pi / 2.0));
    return DECOMPOSER;
  }
  case GateKind::RYY: {
    static const auto DECOMPOSER =
        create(RYYOp::unitaryMatrix(std::numbers::pi / 2.0));
    return DECOMPOSER;
  }
  case GateKind::RZX: {
    static const auto DECOMPOSER =
        create(RZXOp::unitaryMatrix(std::numbers::pi / 2.0));
    return DECOMPOSER;
  }
  case GateKind::RZZ: {
    static const auto DECOMPOSER =
        create(RZZOp::unitaryMatrix(std::numbers::pi / 2.0));
    return DECOMPOSER;
  }
  case GateKind::ISWAP: {
    static const auto DECOMPOSER = create(iSWAPOp::getUnitaryMatrix());
    return DECOMPOSER;
  }
  case GateKind::CP:
  case GateKind::CZ: {
    static const auto DECOMPOSER = create(CANONICAL_CONTROLLED_Z);
    return DECOMPOSER;
  }
  case GateKind::CX: {
    static const auto DECOMPOSER = create(CANONICAL_CONTROLLED_X);
    return DECOMPOSER;
  }
  case GateKind::ECR: {
    static const auto DECOMPOSER = create(ECROp::getUnitaryMatrix());
    return DECOMPOSER;
  }
  default:
    llvm_unreachable("unsupported native synthesis entangler");
  }
}

static constexpr Matrix2x2 I_PAULI_X = Matrix2x2::fromElements(0, 1i, 1i, 0);
static constexpr Matrix2x2 I_PAULI_Y = Matrix2x2::fromElements(0, 1, -1, 0);
static constexpr Matrix2x2 I_PAULI_Z = Matrix2x2::fromElements(1i, 0, 0, -1i);

static constexpr Matrix4x4 MAGIC_BASIS_NON_NORMALIZED =
    Matrix4x4::fromElements( //
        1, 1i, 0, 0,         //
        0, 0, 1i, 1,         //
        0, 0, 1i, -1,        //
        1, -1i, 0, 0);
static constexpr Matrix4x4 MAGIC_BASIS_NON_NORMALIZED_DAGGER =
    Matrix4x4::fromElements(                          //
        0.5, 0, 0, 0.5,                               //
        Complex{0.0, -0.5}, 0, 0, Complex{0.0, 0.5},  //
        0, Complex{0.0, -0.5}, Complex{0.0, -0.5}, 0, //
        0, 0.5, -0.5, 0);

static Matrix4x4 magicBasisTransform(const Matrix4x4& unitary,
                                     bool outOfMagicBasis) {
  if (outOfMagicBasis) {
    return MAGIC_BASIS_NON_NORMALIZED_DAGGER * unitary *
           MAGIC_BASIS_NON_NORMALIZED;
  }
  return MAGIC_BASIS_NON_NORMALIZED * unitary *
         MAGIC_BASIS_NON_NORMALIZED_DAGGER;
}

static double closestPartialSwap(double a, double b, double c) {
  const auto m = (a + b + c) / 3.;
  const auto am = a - m;
  const auto bm = b - m;
  const auto cm = c - m;
  const auto ab = a - b;
  const auto bc = b - c;
  const auto ca = c - a;
  return m + (am * bm * cm * (6. + (ab * ab) + (bc * bc) + (ca * ca)) / 18.);
}

/// Uniform sample in `(0, 1]` from `std::mt19937`.
static double uniformOpenUnit(std::mt19937& rng) {
  return (static_cast<double>(rng()) + 0.5) /
         (static_cast<double>(std::mt19937::max()) + 1.0);
}

/// Standard-normal sample via Box-Muller.
static double normalSample(std::mt19937& rng) {
  const double u1 = uniformOpenUnit(rng);
  const double u2 = uniformOpenUnit(rng);
  return std::sqrt(-2.0 * std::log(u1)) * std::cos(2.0 * std::numbers::pi * u2);
}

static std::optional<std::pair<Matrix4x4, std::array<Complex, 4>>>
diagonalizeComplexSymmetric(const Matrix4x4& m, uint64_t seed) {
  std::optional<std::mt19937> state;
  std::optional<std::pair<Matrix4x4, std::array<Complex, 4>>> fallback;

  const auto mReal = m.realPart();
  const auto mImag = m.imagPart();

  constexpr auto maxDiagonalizationAttempts = 100;
  for (int i = 0; i < maxDiagonalizationAttempts; ++i) {
    double randA{};
    double randB{};
    // Fixed perturbation coefficients for the first diagonalization attempt,
    // carried over from Qiskit's two-qubit Weyl decomposition (legacy Python
    // RNG values). The loop usually succeeds on this trial; hard-coding them
    // keeps the common path independent of any RNG.
    if (i == 0) {
      randA = 1.2602066112249388;
      randB = 0.22317849046722027;
    } else {
      if (!state) {
        state = makeMt19937(seed);
      }
      randA = normalSample(*state);
      randB = normalSample(*state);
    }
    std::array<double, 16> m2Real{};
    for (std::size_t k = 0; k < m2Real.size(); ++k) {
      m2Real[k] = (randA * mReal[k]) + (randB * mImag[k]);
    }
    const Matrix4x4 p = Matrix4x4::fromRealRowMajor(m2Real)
                            .symmetricEigenDecomposition()
                            .eigenvectors;
    const auto diagonalized = p.transpose() * m * p;
    const std::array<Complex, 4> d = diagonalized.diagonal();

    const auto compare = p * Matrix4x4::fromDiagonal(d) * p.transpose();
    if (compare.isApprox(m, MATRIX_TOLERANCE)) {
      return std::pair{p, d};
    }
    if (fallback) {
      break;
    }
    if (compare.isApprox(m, WEYL_DIAGONALIZATION_TOLERANCE)) {
      // One more projection can resolve a small eigenvalue gap, while the
      // current basis already satisfies the diagonalization tolerance.
      fallback.emplace(p, d);
    }
  }
  return fallback;
}

static std::optional<std::tuple<Matrix2x2, Matrix2x2, double>>
decomposeTwoQubitProductGate(const Matrix4x4& specialUnitary) {
  Matrix2x2 r =
      Matrix2x2::fromElements(specialUnitary(0, 0), specialUnitary(0, 1),
                              specialUnitary(1, 0), specialUnitary(1, 1));
  auto detR = r.determinant();
  if (std::abs(detR) < 0.1) {
    r = Matrix2x2::fromElements(specialUnitary(2, 0), specialUnitary(2, 1),
                                specialUnitary(3, 0), specialUnitary(3, 1));
    detR = r.determinant();
  }
  if (std::abs(detR) < 0.1) {
    return std::nullopt;
  }
  r *= 1.0 / std::sqrt(detR);
  const auto first = std::conj(r(0, 0));
  const auto second = std::conj(r(0, 1));
  // Extract the even rows and columns of U(I ⊗ R†).
  const auto entry = [&](size_t row, size_t col) {
    return specialUnitary(row, col) * first +
           specialUnitary(row, col + 1) * second;
  };
  auto l = Matrix2x2::fromElements(entry(0, 0), entry(0, 2), entry(2, 0),
                                   entry(2, 2));
  auto detL = l.determinant();
  if (std::abs(detL) < 0.9) {
    return std::nullopt;
  }
  l *= 1.0 / std::sqrt(detL);
  const auto phase = std::arg(detL) / 2.;

  return std::tuple{l, r, phase};
}

static std::complex<double> getTrace(double a, double b, double c, double ap,
                                     double bp, double cp) {
  const auto da = a - ap;
  const auto db = b - bp;
  const auto dc = c - cp;
  return 4. * std::complex<double>{std::cos(da) * std::cos(db) * std::cos(dc),
                                   std::sin(da) * std::sin(db) * std::sin(dc)};
}

static Specialization
bestSpecialization(const TwoQubitWeylDecomposition& decomposition,
                   double requestedFidelity) {
  auto isClose = [&](double ap, double bp, double cp) -> bool {
    if (requestedFidelity == 1.) {
      // Fidelity rounds to one for resolvable differences in interaction
      // angles.
      return std::abs(decomposition.a() - ap) <=
                 WEYL_DIAGONALIZATION_TOLERANCE &&
             std::abs(decomposition.b() - bp) <=
                 WEYL_DIAGONALIZATION_TOLERANCE &&
             std::abs(decomposition.c() - cp) <= WEYL_DIAGONALIZATION_TOLERANCE;
    }
    const auto tr = getTrace(decomposition.a(), decomposition.b(),
                             decomposition.c(), ap, bp, cp);
    return traceToFidelity(tr) >= requestedFidelity;
  };

  if (isClose(0., 0., 0.)) {
    return Specialization::IdEquiv;
  }
  if (isClose(WEYL_PI_OVER_4, WEYL_PI_OVER_4, WEYL_PI_OVER_4) ||
      isClose(WEYL_PI_OVER_4, WEYL_PI_OVER_4, -WEYL_PI_OVER_4)) {
    return Specialization::SWAPEquiv;
  }
  if (const auto closestAbc = closestPartialSwap(
          decomposition.a(), decomposition.b(), decomposition.c());
      isClose(closestAbc, closestAbc, closestAbc)) {
    return Specialization::PartialSWAPEquiv;
  }
  if (const auto closestAbMinusC = closestPartialSwap(
          decomposition.a(), decomposition.b(), -decomposition.c());
      isClose(closestAbMinusC, closestAbMinusC, -closestAbMinusC)) {
    return Specialization::PartialSWAPFlipEquiv;
  }
  if (isClose(decomposition.a(), 0., 0.)) {
    return Specialization::ControlledEquiv;
  }
  if (isClose(WEYL_PI_OVER_4, WEYL_PI_OVER_4, decomposition.c())) {
    return Specialization::MirrorControlledEquiv;
  }
  if (isClose((decomposition.a() + decomposition.b()) / 2.,
              (decomposition.a() + decomposition.b()) / 2.,
              decomposition.c())) {
    return Specialization::FSimaabEquiv;
  }
  if (isClose(decomposition.a(), (decomposition.b() + decomposition.c()) / 2.,
              (decomposition.b() + decomposition.c()) / 2.)) {
    return Specialization::FSimabbEquiv;
  }
  if (isClose(decomposition.a(), (decomposition.b() - decomposition.c()) / 2.,
              (decomposition.c() - decomposition.b()) / 2.)) {
    return Specialization::FSimabmbEquiv;
  }
  return Specialization::General;
}

static std::pair<Matrix4x4, double> projectToSU4(const Matrix4x4& unitary) {
  auto u = unitary;
  const auto detU = u.determinant();
  u *= std::pow(detU, -0.25);
  return {u, std::arg(detU) / 4.0};
}

static std::optional<std::tuple<Matrix4x4, Matrix4x4, std::array<double, 3>,
                                std::array<double, 4>>>
computeOrderedWeylCoordinates(const Matrix4x4& u, uint64_t seed) {
  const auto uP = magicBasisTransform(u, /*outOfMagicBasis=*/true);
  const Matrix4x4 m2 = uP.transpose() * uP;
  auto diagonalized = diagonalizeComplexSymmetric(m2, seed);
  if (!diagonalized) {
    return std::nullopt;
  }
  auto& [p, d] = *diagonalized;

  std::array<double, 4> dReal{};
  for (std::size_t i = 0; i < d.size(); ++i) {
    dReal[i] = -std::arg(d[i]) / 2.0;
  }
  dReal[3] = -dReal[0] - dReal[1] - dReal[2];

  std::array<double, 3> cs{};
  for (std::size_t i = 0; i < cs.size(); ++i) {
    cs[i] = remEuclid((dReal[i] + dReal[3]) / 2.0, 2.0 * WEYL_PI);
  }

  // Sort coordinates by min(x mod π/2, π/2 - x mod π/2).
  std::array<double, 3> cstemp{};
  for (std::size_t i = 0; i < cs.size(); ++i) {
    const auto tmp = remEuclid(cs[i], WEYL_PI / 2.0);
    cstemp[i] = std::min(tmp, (WEYL_PI / 2.0) - tmp);
  }
  std::array<std::size_t, 3> order{0, 1, 2};
  std::ranges::sort(order, [&](auto a, auto b) {
    return std::pair{cstemp[a], a} < std::pair{cstemp[b], b};
  });
  order = {order[1], order[2], order[0]};
  cs = {cs[order[0]], cs[order[1]], cs[order[2]]};
  {
    const std::array<double, 3> reordered{
        dReal[order[0]],
        dReal[order[1]],
        dReal[order[2]],
    };
    dReal[0] = reordered[0];
    dReal[1] = reordered[1];
    dReal[2] = reordered[2];
  }

  const Matrix4x4 pOrig = p;
  for (std::size_t i = 0; i < order.size(); ++i) {
    p.setColumn(i, pOrig.column(order[i]));
  }
  if (p.determinant().real() < 0.0) {
    auto lastColumn = p.column(3);
    for (auto& entry : lastColumn) {
      entry = -entry;
    }
    p.setColumn(3, lastColumn);
  }
  return std::tuple{uP, p, cs, dReal};
}

/// Without factors, the chamber keeps identity single-qubit factors and
/// only its coordinates are meaningful.
static std::optional<ChamberState>
buildChamberState(const Matrix4x4& uP, const Matrix4x4& p,
                  std::array<double, 3> cs, const std::array<double, 4>& dReal,
                  double globalPhase, bool withFactors) {
  std::optional<std::tuple<Matrix2x2, Matrix2x2, double>> factors1{
      std::tuple{Matrix2x2::identity(), Matrix2x2::identity(), 0.}};
  auto factors2 = factors1;
  if (withFactors) {
    const Matrix4x4 temp = Matrix4x4::fromDiagonal(
        std::exp(1i * dReal[0]), std::exp(1i * dReal[1]),
        std::exp(1i * dReal[2]), std::exp(1i * dReal[3]));
    const auto k1 =
        magicBasisTransform(uP * p * temp, /*outOfMagicBasis=*/false);
    const auto k2 = magicBasisTransform(p.adjoint(), /*outOfMagicBasis=*/false);
    factors1 = decomposeTwoQubitProductGate(k1);
    factors2 = decomposeTwoQubitProductGate(k2);
  }
  if (!factors1 || !factors2) {
    return std::nullopt;
  }
  auto& [k1l, k1r, phaseL] = *factors1;
  auto& [k2l, k2r, phaseR] = *factors2;
  globalPhase += phaseL + phaseR;

  if (cs[0] > (WEYL_PI / 2.0)) {
    cs[0] -= 3.0 * (WEYL_PI / 2.0);
    k1l = k1l * I_PAULI_Y;
    k1r = k1r * I_PAULI_Y;
    globalPhase += (WEYL_PI / 2.0);
  }
  if (cs[1] > (WEYL_PI / 2.0)) {
    cs[1] -= 3.0 * (WEYL_PI / 2.0);
    k1l = k1l * I_PAULI_X;
    k1r = k1r * I_PAULI_X;
    globalPhase += (WEYL_PI / 2.0);
  }
  auto conjs = 0;
  if (cs[0] > WEYL_PI_OVER_4) {
    cs[0] = (WEYL_PI / 2.0) - cs[0];
    k1l = k1l * I_PAULI_Y;
    k2r = I_PAULI_Y * k2r;
    conjs += 1;
    globalPhase -= (WEYL_PI / 2.0);
  }
  if (cs[1] > WEYL_PI_OVER_4) {
    cs[1] = (WEYL_PI / 2.0) - cs[1];
    k1l = k1l * I_PAULI_X;
    k2r = I_PAULI_X * k2r;
    conjs += 1;
    globalPhase += (WEYL_PI / 2.0);
    if (conjs == 1) {
      globalPhase -= WEYL_PI;
    }
  }
  if (cs[2] > (WEYL_PI / 2.0)) {
    cs[2] -= 3.0 * (WEYL_PI / 2.0);
    k1l = k1l * I_PAULI_Z;
    k1r = k1r * I_PAULI_Z;
    globalPhase += (WEYL_PI / 2.0);
    if (conjs == 1) {
      globalPhase -= WEYL_PI;
    }
  }
  if (conjs == 1) {
    cs[2] = (WEYL_PI / 2.0) - cs[2];
    k1l = k1l * I_PAULI_Z;
    k2r = I_PAULI_Z * k2r;
    globalPhase += (WEYL_PI / 2.0);
  }
  if (cs[2] > WEYL_PI_OVER_4) {
    cs[2] -= (WEYL_PI / 2.0);
    k1l = k1l * I_PAULI_Z;
    k1r = k1r * I_PAULI_Z;
    globalPhase -= (WEYL_PI / 2.0);
  }

  ChamberState chamber;
  chamber.cs = cs;
  chamber.k1l = k1l;
  chamber.k1r = k1r;
  chamber.k2l = k2l;
  chamber.k2r = k2r;
  chamber.globalPhase = globalPhase;
  chamber.a = cs[1];
  chamber.b = cs[0];
  chamber.c = cs[2];
  return chamber;
}

//===----------------------------------------------------------------------===//
// TwoQubitWeylDecomposition
//===----------------------------------------------------------------------===//

static void checkFidelity(std::optional<double> fidelity) {
  if (fidelity &&
      (!std::isfinite(*fidelity) || *fidelity < 0.0 || *fidelity > 1.0)) {
    llvm::reportFatalInternalError(llvm::formatv(
        "TwoQubitWeylDecomposition: fidelity must be finite and in [0, 1] "
        "(got {0})",
        *fidelity));
  }
}

static std::optional<ChamberState> chamberOf(const Matrix4x4& unitaryMatrix,
                                             uint64_t seed, bool withFactors) {
  const auto [u, globalPhase0] = projectToSU4(unitaryMatrix);
  const auto coordinates = computeOrderedWeylCoordinates(u, seed);
  if (!coordinates) {
    return std::nullopt;
  }
  const auto& [uP, p, cs, dReal] = *coordinates;
  return buildChamberState(uP, p, cs, dReal, globalPhase0, withFactors);
}

std::optional<TwoQubitWeylDecomposition>
TwoQubitWeylDecomposition::create(const Matrix4x4& unitaryMatrix,
                                  std::optional<double> fidelity,
                                  uint64_t seed) {
  checkFidelity(fidelity);
  const auto chamber = chamberOf(unitaryMatrix, seed, /*withFactors=*/true);
  if (!chamber) {
    return std::nullopt;
  }
  TwoQubitWeylDecomposition decomposition;
  decomposition.a_ = chamber->a;
  decomposition.b_ = chamber->b;
  decomposition.c_ = chamber->c;
  decomposition.globalPhase_ = chamber->globalPhase;
  decomposition.k1l_ = chamber->k1l;
  decomposition.k2l_ = chamber->k2l;
  decomposition.k1r_ = chamber->k1r;
  decomposition.k2r_ = chamber->k2r;

  // Near-unitary inputs can satisfy the dense-matrix contract without meeting
  // every exact-unitarity assumption in the intermediate factors.
  if (!decomposition.unitaryMatrix().isApprox(unitaryMatrix, WEYL_TOLERANCE)) {
    return std::nullopt;
  }

  if (fidelity && !decomposition.applySpecialization(*fidelity)) {
    return std::nullopt;
  }

  return decomposition;
}

std::optional<std::array<double, 3>>
TwoQubitWeylDecomposition::weylCoordinates(const Matrix4x4& unitaryMatrix,
                                           std::optional<double> fidelity,
                                           uint64_t seed) {
  checkFidelity(fidelity);
  // Without factors there is no reconstruction to check. Reject the
  // near-unitary inputs that @ref create rejects by testing unitarity.
  if (!(unitaryMatrix * unitaryMatrix.adjoint()).isIdentity(WEYL_TOLERANCE)) {
    return std::nullopt;
  }
  const auto chamber = chamberOf(unitaryMatrix, seed, /*withFactors=*/false);
  if (!chamber) {
    return std::nullopt;
  }
  // Specialization only adjusts the identity factors here.
  TwoQubitWeylDecomposition decomposition;
  decomposition.a_ = chamber->a;
  decomposition.b_ = chamber->b;
  decomposition.c_ = chamber->c;
  decomposition.k1l_ = chamber->k1l;
  decomposition.k2l_ = chamber->k2l;
  decomposition.k1r_ = chamber->k1r;
  decomposition.k2r_ = chamber->k2r;
  if (fidelity && !decomposition.applySpecialization(*fidelity)) {
    return std::nullopt;
  }
  return decomposition.coordinates();
}

Matrix4x4 TwoQubitWeylDecomposition::unitaryMatrix() const {
  return Matrix4x4::kron(k1l_, k1r_) * getCanonicalMatrix() *
         Matrix4x4::kron(k2l_, k2r_) * std::polar(1.0, globalPhase_);
}

Matrix4x4 unitaryMatrix(const TwoQubitNativeDecomposition& decomposition,
                        const Matrix4x4& basisGate) {
  const auto requiredFactors =
      singleQubitFactorCount(decomposition.numBasisUses);
  if (decomposition.singleQubitFactors.size() < requiredFactors) {
    llvm::reportFatalInternalError(llvm::formatv(
        "unitaryMatrix: expected at least {0} single-qubit factors for "
        "numBasisUses = {1}, got {2}",
        requiredFactors, decomposition.numBasisUses,
        decomposition.singleQubitFactors.size()));
  }
  const auto& factors = decomposition.singleQubitFactors;
  const auto layer = [&](const std::size_t i) {
    return Matrix4x4::kron(factors[(2 * i) + 1], factors[2 * i]);
  };
  Matrix4x4 matrix = layer(0);
  assert((decomposition.entanglerParameters.empty() ||
          decomposition.entanglerParameters.size() ==
              decomposition.numBasisUses) &&
         "one parameter is required per entangler");
  for (std::uint8_t i = 0; i < decomposition.numBasisUses; ++i) {
    auto gate = basisGate;
    if (!decomposition.entanglerParameters.empty()) {
      // For a Pauli product P, R_P(theta) = I cos(theta/2) - i P sin(theta/2).
      const auto halfAngle = decomposition.entanglerParameters[i] / 2.;
      const auto sine = std::sin(halfAngle);
      gate = basisGate * (std::numbers::sqrt2 * sine);
      for (size_t diagonal = 0; diagonal < 4; ++diagonal) {
        gate(diagonal, diagonal) += std::cos(halfAngle) - sine;
      }
    }
    matrix = gate * matrix;
    matrix = layer(static_cast<std::size_t>(i) + 1) * matrix;
  }
  return matrix * std::polar(1.0, decomposition.globalPhase);
}

Matrix4x4 TwoQubitWeylDecomposition::getCanonicalMatrix(double a, double b,
                                                        double c) {
  const auto zero = Complex{0.0, 0.0};
  const auto expPlusC = std::exp(Complex{0.0, c});
  const auto expMinusC = std::exp(Complex{0.0, -c});
  const auto cosAMinusB = std::cos(a - b);
  const auto cosAPlusB = std::cos(a + b);
  const auto iSinAMinusB = Complex{0.0, 1.0} * std::sin(a - b);
  const auto iSinAPlusB = Complex{0.0, 1.0} * std::sin(a + b);

  // Closed form of RZZ(-2c) * RYY(-2b) * RXX(-2a) = exp(-i(a XX + b YY + c
  // ZZ)).
  return Matrix4x4::fromElements(
      cosAMinusB * expPlusC, zero, zero, iSinAMinusB * expPlusC, //
      zero, cosAPlusB * expMinusC, iSinAPlusB * expMinusC, zero, //
      zero, iSinAPlusB * expMinusC, cosAPlusB * expMinusC, zero, //
      iSinAMinusB * expPlusC, zero, zero, cosAMinusB * expPlusC);
}

bool TwoQubitWeylDecomposition::applySpecialization(double requestedFidelity) {
  const auto [originalA, originalB, originalC] = coordinates();
  bool flippedFromOriginal = false;
  switch (bestSpecialization(*this, requestedFidelity)) {
  case Specialization::IdEquiv:
    a_ = 0.;
    b_ = 0.;
    c_ = 0.;
    k1l_ = k1l_ * k2l_;
    k2l_ = Matrix2x2::identity();
    k1r_ = k1r_ * k2r_;
    k2r_ = Matrix2x2::identity();
    break;
  case Specialization::SWAPEquiv:
    if (c_ > 0.) {
      k1l_ = k1l_ * k2r_;
      k1r_ = k1r_ * k2l_;
      k2l_ = Matrix2x2::identity();
      k2r_ = Matrix2x2::identity();
    } else {
      flippedFromOriginal = true;
      globalPhase_ += (WEYL_PI / 2.0);
      k1l_ = k1l_ * I_PAULI_Z * k2r_;
      k1r_ = k1r_ * I_PAULI_Z * k2l_;
      k2l_ = Matrix2x2::identity();
      k2r_ = Matrix2x2::identity();
    }
    a_ = WEYL_PI_OVER_4;
    b_ = WEYL_PI_OVER_4;
    c_ = WEYL_PI_OVER_4;
    break;
  case Specialization::PartialSWAPEquiv: {
    const auto closest = closestPartialSwap(a_, b_, c_);
    const auto k2lDagger = k2l_.adjoint();
    a_ = closest;
    b_ = closest;
    c_ = closest;
    k1l_ = k1l_ * k2l_;
    k1r_ = k1r_ * k2l_;
    k2r_ = k2lDagger * k2r_;
    k2l_ = Matrix2x2::identity();
    break;
  }
  case Specialization::PartialSWAPFlipEquiv: {
    const auto closest = closestPartialSwap(a_, b_, -c_);
    const auto k2lDagger = k2l_.adjoint();
    a_ = closest;
    b_ = closest;
    c_ = -closest;
    k1l_ = k1l_ * k2l_;
    k1r_ = k1r_ * I_PAULI_Z * k2l_ * I_PAULI_Z;
    k2r_ = I_PAULI_Z * k2lDagger * I_PAULI_Z * k2r_;
    k2l_ = Matrix2x2::identity();
    break;
  }
  case Specialization::ControlledEquiv: {
    const auto [k2ltheta, k2lphi, k2llambda, k2lphase] =
        anglesFromUnitary(k2l_, SingleQubitBasis::XYX);
    const auto [k2rtheta, k2rphi, k2rlambda, k2rphase] =
        anglesFromUnitary(k2r_, SingleQubitBasis::XYX);
    b_ = 0.;
    c_ = 0.;
    globalPhase_ = globalPhase_ + k2lphase + k2rphase;
    k1l_ = k1l_ * RXOp::unitaryMatrix(k2lphi);
    k2l_ = RYOp::unitaryMatrix(k2ltheta) * RXOp::unitaryMatrix(k2llambda);
    k1r_ = k1r_ * RXOp::unitaryMatrix(k2rphi);
    k2r_ = RYOp::unitaryMatrix(k2rtheta) * RXOp::unitaryMatrix(k2rlambda);
    break;
  }
  case Specialization::MirrorControlledEquiv: {
    const auto [k2ltheta, k2lphi, k2llambda, k2lphase] =
        anglesFromUnitary(k2l_, SingleQubitBasis::ZYZ);
    const auto [k2rtheta, k2rphi, k2rlambda, k2rphase] =
        anglesFromUnitary(k2r_, SingleQubitBasis::ZYZ);
    a_ = WEYL_PI_OVER_4;
    b_ = WEYL_PI_OVER_4;
    globalPhase_ = globalPhase_ + k2lphase + k2rphase;
    k1l_ = k1l_ * RZOp::unitaryMatrix(k2rphi);
    k2l_ = RYOp::unitaryMatrix(k2ltheta) * RZOp::unitaryMatrix(k2llambda);
    k1r_ = k1r_ * RZOp::unitaryMatrix(k2lphi);
    k2r_ = RYOp::unitaryMatrix(k2rtheta) * RZOp::unitaryMatrix(k2rlambda);
    break;
  }
  case Specialization::FSimaabEquiv: {
    const auto [k2ltheta, k2lphi, k2llambda, k2lphase] =
        anglesFromUnitary(k2l_, SingleQubitBasis::ZYZ);
    const auto ab = (a_ + b_) / 2.;
    a_ = ab;
    b_ = ab;
    globalPhase_ += k2lphase;
    k1l_ = k1l_ * RZOp::unitaryMatrix(k2lphi);
    k2l_ = RYOp::unitaryMatrix(k2ltheta) * RZOp::unitaryMatrix(k2llambda);
    k1r_ = k1r_ * RZOp::unitaryMatrix(k2lphi);
    k2r_ = RZOp::unitaryMatrix(-k2lphi) * k2r_;
    break;
  }
  case Specialization::FSimabbEquiv: {
    const auto [k2ltheta, k2lphi, k2llambda, k2lphase] =
        anglesFromUnitary(k2l_, SingleQubitBasis::XYX);
    const auto bc = (b_ + c_) / 2.;
    b_ = bc;
    c_ = bc;
    globalPhase_ += k2lphase;
    k1l_ = k1l_ * RXOp::unitaryMatrix(k2lphi);
    k2l_ = RYOp::unitaryMatrix(k2ltheta) * RXOp::unitaryMatrix(k2llambda);
    k1r_ = k1r_ * RXOp::unitaryMatrix(k2lphi);
    k2r_ = RXOp::unitaryMatrix(-k2lphi) * k2r_;
    break;
  }
  case Specialization::FSimabmbEquiv: {
    const auto [k2ltheta, k2lphi, k2llambda, k2lphase] =
        anglesFromUnitary(k2l_, SingleQubitBasis::XYX);
    const auto bc = (b_ - c_) / 2.;
    b_ = bc;
    c_ = -bc;
    globalPhase_ += k2lphase;
    k1l_ = k1l_ * RXOp::unitaryMatrix(k2lphi);
    k2l_ = RYOp::unitaryMatrix(k2ltheta) * RXOp::unitaryMatrix(k2llambda);
    k1r_ = k1r_ * I_PAULI_Z * RXOp::unitaryMatrix(k2lphi) * I_PAULI_Z;
    k2r_ = I_PAULI_Z * RXOp::unitaryMatrix(-k2lphi) * I_PAULI_Z * k2r_;
    break;
  }
  case Specialization::General:
    return true;
  }
  const auto trace =
      flippedFromOriginal
          ? getTrace(WEYL_PI / 2. - originalA, originalB, -originalC, a_, b_,
                     c_)
          : getTrace(originalA, originalB, originalC, a_, b_, c_);
  if (traceToFidelity(trace) + WEYL_DIAGONALIZATION_TOLERANCE <
      requestedFidelity) {
    return false;
  }
  globalPhase_ += std::arg(trace);
  return true;
}

constexpr double EIGHTH_PI = std::numbers::pi / 8.;

/// Attach U's outer local factors to a synthesis of its canonical matrix.
static void attachLocalFactors(TwoQubitNativeDecomposition& result,
                               const TwoQubitWeylDecomposition& target) {
  auto& factors = result.singleQubitFactors;
  factors[0] = factors[0] * target.k2r();
  factors[1] = factors[1] * target.k2l();
  factors[factors.size() - 2] = target.k1r() * factors[factors.size() - 2];
  factors.back() = target.k1l() * factors.back();
  result.globalPhase += target.globalPhase();
}

/// Convert a circuit locally equivalent to target to an exact realization.
static void align(TwoQubitNativeDecomposition& result,
                  const TwoQubitWeylDecomposition& circuit,
                  const TwoQubitWeylDecomposition& target) {
  auto& factors = result.singleQubitFactors;
  factors[0] = factors[0] * circuit.k2r().adjoint();
  factors[1] = factors[1] * circuit.k2l().adjoint();
  factors[factors.size() - 2] =
      circuit.k1r().adjoint() * factors[factors.size() - 2];
  factors.back() = circuit.k1l().adjoint() * factors.back();
  result.globalPhase -= circuit.globalPhase();
  // On x=π/4, opposite signs of z denote the same local class. Y on the left
  // qubit reverses XX and ZZ; i(XX) then shifts -π/4 back to π/4. Their
  // product is -(Z tensor X).
  if (circuit.c() * target.c() < 0. &&
      std::abs(circuit.a() - std::numbers::pi / 4.) <= WEYL_TOLERANCE &&
      std::abs(target.a() - std::numbers::pi / 4.) <= WEYL_TOLERANCE) {
    const auto x = Matrix2x2::fromElements(0., 1., 1., 0.);
    const auto y =
        Matrix2x2::fromElements(0., Complex(0., -1.), Complex(0., 1.), 0.);
    const auto minusZ = Matrix2x2::fromElements(-1., 0., 0., 1.);
    factors[1] = factors[1] * y;
    factors[factors.size() - 2] = x * factors[factors.size() - 2];
    factors.back() = minusZ * factors.back();
  }
  attachLocalFactors(result, target);
}

static TwoQubitNativeDecomposition
oneGate(const TwoQubitWeylDecomposition& target) {
  const auto identity = Matrix2x2::identity();
  TwoQubitNativeDecomposition result{
      .numBasisUses = 1,
      .singleQubitFactors = {identity, identity, identity, identity},
      .globalPhase = 0.,
  };
  attachLocalFactors(result, target);
  return result;
}

/// See supplemental Eqs. (3), (5)-(7): doi:10.1103/PhysRevLett.130.070601.
static std::optional<TwoQubitNativeDecomposition>
twoGates(const TwoQubitWeylDecomposition& target, uint64_t seed) {
  const auto x = target.a(), y = target.b();
  // The two-gate region includes its boundary up to WEYL_TOLERANCE.
  const double limit = std::max(0., x - y);
  const auto z = std::clamp(target.c(), -limit, limit);
  // Recover the sines of the two half angles from the sum and product
  // identities. This form keeps the smaller root accurate near zero.
  const auto sum = std::sin(x + y);
  const auto diff = std::sin(limit);
  const auto sinZ = std::abs(std::sin(z));
  const auto zz = sinZ * sinZ;
  const auto split =
      std::sqrt(std::max(0., (sum * sum - zz) * (diff * diff - zz)));
  const auto sinB = std::sqrt(sum * diff + zz + split);
  const auto sinA = sinB > 0. ? (sum + diff) * sinZ / sinB : 0.;
  // The smaller angle is at most pi/4. Compute cos(B) from
  // cos(A) cos(B) exp(i gamma) to retain precision near CNOT.
  const auto cosA = std::sqrt(1. - sinA * sinA);
  const auto t = (sum - diff) * std::cos(z);
  const auto w = std::cos(2. * x) * std::cos(2. * y) * std::cos(2. * z);
  const Complex phase{z < 0. ? -t : t, std::sqrt(std::max(0., w))};
  const auto cosB = std::abs(phase) / cosA;
  const auto a = cosB > 0. ? phase / cosB : Complex(cosA);
  const Complex b{0., sinA};
  const auto left = Matrix2x2::fromElements(a, b, b, std::conj(a));
  const auto right =
      Matrix2x2::fromElements(cosB, Complex(0., sinB), Complex(0., sinB), cosB);
  const auto identity = Matrix2x2::identity();
  TwoQubitNativeDecomposition result{
      .numBasisUses = 2,
      .singleQubitFactors =
          {
              identity,
              identity,
              right,
              left,
              identity,
              identity,
          },
      .globalPhase = 0.,
  };
  const auto gate = XXPlusYYOp::unitaryMatrix(-WEYL_PI / 2., 0.);
  const auto sandwich = gate * Matrix4x4::kron(left, right) * gate;
  const auto circuit =
      TwoQubitWeylDecomposition::create(sandwich, std::nullopt, seed);
  if (!circuit) {
    return std::nullopt;
  }
  align(result, *circuit, target);
  return result;
}

namespace {

struct SqrtISwapPrefix {
  Matrix4x4 gate;
  std::optional<TwoQubitWeylDecomposition> decomposition;
};

} // namespace

static const SqrtISwapPrefix& sqrtISwapPrefix(bool lowA, bool negativeC) {
  // These four matrices diagonalize on the fixed first attempt, without a seed.
  static const auto PREFIXES = [] {
    std::array<SqrtISwapPrefix, 4> result;
    for (size_t i = 0; i < result.size(); ++i) {
      auto& prefix = result[i];
      prefix.gate = TwoQubitWeylDecomposition::getCanonicalMatrix(
          i / 2 != 0 ? -EIGHTH_PI : 0., i / 2 != 0 ? 0. : EIGHTH_PI,
          i % 2 != 0 ? -EIGHTH_PI : EIGHTH_PI);
      prefix.decomposition =
          TwoQubitWeylDecomposition::create(prefix.gate, std::nullopt);
    }
    return result;
  }();
  return PREFIXES[2 * static_cast<size_t>(lowA) +
                  static_cast<size_t>(negativeC)];
}

static uint8_t numSqrtISwapGates(std::array<double, 3> coordinates) {
  const auto [a, b, c] = coordinates;
  if (a <= WEYL_TOLERANCE) {
    return 0;
  }
  if (std::abs(a - EIGHTH_PI) <= WEYL_TOLERANCE &&
      std::abs(b - EIGHTH_PI) <= WEYL_TOLERANCE &&
      std::abs(c) <= WEYL_TOLERANCE) {
    return 1;
  }
  // The two-gate region is a >= b + |c|; all other classes need three gates.
  return a - b - std::abs(c) >= -WEYL_TOLERANCE ? 2 : 3;
}

static std::optional<TwoQubitNativeDecomposition>
decomposeSqrtISwap(const TwoQubitWeylDecomposition& kak, uint64_t seed) {
  const auto count = numSqrtISwapGates(kak.coordinates());
  if (count == 0) {
    TwoQubitNativeDecomposition result{
        .numBasisUses = 0,
        .singleQubitFactors = {Matrix2x2::identity(), Matrix2x2::identity()},
        .globalPhase = 0.,
    };
    attachLocalFactors(result, kak);
    return result;
  }
  if (count == 1) {
    return oneGate(kak);
  }
  if (count == 2) {
    return twoGates(kak, seed);
  }

  // Lemma 2 in the supplement puts this residual in the two-gate region.
  const auto& prefix = sqrtISwapPrefix(kak.a() <= EIGHTH_PI, kak.c() < 0.);
  const auto residual = TwoQubitWeylDecomposition::create(
      kak.getCanonicalMatrix() * prefix.gate.adjoint(), std::nullopt, seed);
  if (!residual || !prefix.decomposition) {
    return std::nullopt;
  }
  auto before = oneGate(*prefix.decomposition);
  const auto after = twoGates(*residual, seed);
  if (!after) {
    return std::nullopt;
  }
  auto& factors = before.singleQubitFactors;
  factors[2] = after->singleQubitFactors[0] * factors[2];
  factors[3] = after->singleQubitFactors[1] * factors[3];
  factors.append(after->singleQubitFactors.begin() + 2,
                 after->singleQubitFactors.end());
  before.numBasisUses = 3;
  before.globalPhase += after->globalPhase;
  attachLocalFactors(before, kak);
  return before;
}

static auto pauliRotations(std::array<double, 3> coordinates) {
  SmallVector<std::pair<double, PauliAxis>, 3> rotations;
  for (const auto& rotation : {
           std::pair{coordinates[0], PauliAxis::X},
           std::pair{coordinates[1], PauliAxis::Y},
           std::pair{coordinates[2], PauliAxis::Z},
       }) {
    if (std::abs(rotation.first) > WEYL_TOLERANCE) {
      rotations.push_back(rotation);
    }
  }
  return rotations;
}

/// Realize the three commuting Cartan rotations using one native axis pair.
static std::optional<TwoQubitNativeDecomposition>
decomposePauliRotations(const TwoQubitWeylDecomposition& kak,
                        CompilerTarget::Entangler entangler) {
  const auto identity = Matrix2x2::identity();
  const auto axes = pauliAxes(entangler.gate);
  const auto rotations = pauliRotations(kak.coordinates());
  TwoQubitNativeDecomposition result{
      .numBasisUses = static_cast<uint8_t>(rotations.size()),
  };
  result.singleQubitFactors.reserve(
      singleQubitFactorCount(result.numBasisUses));
  result.singleQubitFactors.append({identity, identity});
  for (const auto& [coordinate, axis] : rotations) {
    auto left = pauliFrame(axis, axes[0]);
    double angle = -2. * coordinate;
    if (entangler.angles == CompilerTarget::AngleSupport::ZeroToHalfPi &&
        angle < 0.) {
      // Cartan angles already lie in [-pi/2, pi/2]. A Pauli conjugation
      // changes the sign without changing the native interaction count.
      const auto flip = axes[0] == PauliAxis::Z ? XOp::getUnitaryMatrix()
                                                : ZOp::getUnitaryMatrix();
      left = left * flip;
      angle = -angle;
    }
    const auto right = pauliFrame(axis, axes[1]);
    auto& factors = result.singleQubitFactors;
    factors[factors.size() - 2] = right.adjoint() * factors[factors.size() - 2];
    factors.back() = left.adjoint() * factors.back();
    factors.push_back(right);
    factors.push_back(left);
    result.entanglerParameters.push_back(angle);
  }
  attachLocalFactors(result, kak);
  return result;
}

std::optional<TwoQubitNativeDecomposition>
decomposeUnitary2QWeyl(const Matrix4x4& target,
                       CompilerTarget::Entangler entangler, uint64_t seed) {
  const auto kak =
      TwoQubitWeylDecomposition::create(target, WEYL_DEFAULT_FIDELITY, seed);
  return kak ? decomposeUnitary2QWeyl(*kak, entangler, seed) : std::nullopt;
}

std::optional<TwoQubitNativeDecomposition>
decomposeUnitary2QWeyl(const TwoQubitWeylDecomposition& target,
                       CompilerTarget::Entangler entangler, uint64_t seed) {
  if (entangler.parameterized()) {
    return decomposePauliRotations(target, entangler);
  }
  if (entangler.gate == CompilerTarget::GateKind::SQRTISWAP) {
    return decomposeSqrtISwap(target, seed);
  }
  auto result =
      cachedNativeBasisDecomposer(entangler.gate).twoQubitDecompose(target);
  // Factor out a basis permutation before CZ. It commutes through CZ
  // with a Z on the opposite wire for a flip. Fuse it into the next layer.
  if (entangler.gate == CompilerTarget::GateKind::CZ &&
      result.numBasisUses == 1) {
    auto& factors = result.singleQubitFactors;
    for (size_t i : {0U, 1U}) {
      auto prefix = Matrix2x2::identity();
      auto frame = factors[i];
      if (std::abs(frame(0, 0)) > MATRIX_TOLERANCE &&
          std::abs(frame(0, 1)) > MATRIX_TOLERANCE) {
        prefix = SXOp::getUnitaryMatrix();
        frame = frame * prefix.adjoint();
      }
      if (std::abs(frame(0, 0)) <= MATRIX_TOLERANCE) {
        factors[3 - i] = factors[3 - i] * ZOp::getUnitaryMatrix();
      } else if (std::abs(frame(0, 1)) > MATRIX_TOLERANCE) {
        continue;
      }
      factors[i + 2] = factors[i + 2] * frame;
      factors[i] = prefix;
    }
  }
  return result;
}

uint8_t countUnitary2QWeyl(std::array<double, 3> coordinates,
                           CompilerTarget::Entangler entangler) {
  if (entangler.parameterized()) {
    return static_cast<uint8_t>(pauliRotations(coordinates).size());
  }
  if (entangler.gate == CompilerTarget::GateKind::SQRTISWAP) {
    return numSqrtISwapGates(coordinates);
  }
  return cachedNativeBasisDecomposer(entangler.gate).numBasisGates(coordinates);
}

SynthesizedUnitary2Q
emitUnitary2QWeyl(OpBuilder& builder, Location loc, Value qubit0, Value qubit1,
                  const TwoQubitNativeDecomposition& decomposition,
                  const CompilerTarget::SynthesisBasis& basis,
                  function_ref<Value(double)> constant) {
  if (!basis.entangler) {
    llvm::reportFatalInternalError(
        "two-qubit emission requires a synthesis-basis entangler");
  }
  double globalPhase = decomposition.globalPhase;

  Value wire0 = qubit0;
  Value wire1 = qubit1;
  const auto& factors = decomposition.singleQubitFactors;
  const std::uint8_t numBasisUses = decomposition.numBasisUses;
  const std::size_t requiredFactors = singleQubitFactorCount(numBasisUses);
  if (factors.size() != requiredFactors) {
    llvm::reportFatalInternalError(llvm::formatv(
        "emitUnitary2QWeyl: expected {0} single-qubit factors for "
        "numBasisUses = {1}, got {2}",
        requiredFactors, numBasisUses, factors.size()));
  }
  const auto emitFactor = [&](Value& wire, std::size_t index) {
    const auto synthesized = synthesizeUnitary1QEuler(
        builder, loc, wire, factors[index], /*runSize=*/0,
        /*hasNonBasisGate=*/true, basis, std::nullopt, constant);
    wire = synthesized->qubit;
    globalPhase += synthesized->globalPhase;
  };
  const auto parameter = [&](double angle) {
    return constant ? constant(angle)
                    : mqt::constantFromScalar(builder, loc, angle);
  };
  const auto emitEntangler = [&](uint8_t layer) -> Operation* {
    const double angle = decomposition.entanglerParameters.empty()
                             ? WEYL_PI / 2.
                             : decomposition.entanglerParameters[layer];
    switch (basis.entangler->gate) {
    case CompilerTarget::GateKind::RXX:
    case CompilerTarget::GateKind::RYY:
    case CompilerTarget::GateKind::RZX:
    case CompilerTarget::GateKind::RZZ:
      return emitPauliRotation2Q(builder, loc, wire0, wire1,
                                 basis.entangler->gate, parameter(angle));
    case CompilerTarget::GateKind::SQRTISWAP:
      return XXPlusYYOp::create(builder, loc, wire0, wire1,
                                parameter(-WEYL_PI / 2.), parameter(0.));
    case CompilerTarget::GateKind::ISWAP:
      return iSWAPOp::create(builder, loc, wire0, wire1);
    case CompilerTarget::GateKind::CP:
      return mqt::createControlledPhase<CtrlOp, POp>(
          builder, loc, ValueRange{wire0, wire1}, parameter(WEYL_PI));
    case CompilerTarget::GateKind::CZ:
    case CompilerTarget::GateKind::CX:
      return CtrlOp::create(builder, loc, wire0, wire1, [&](Value targetQubit) {
        if (basis.entangler->gate == CompilerTarget::GateKind::CZ) {
          return ZOp::create(builder, loc, targetQubit).getOutputQubit(0);
        }
        return XOp::create(builder, loc, targetQubit).getOutputQubit(0);
      });
    case CompilerTarget::GateKind::ECR:
      return ECROp::create(builder, loc, wire0, wire1);
    default:
      llvm_unreachable("unsupported native synthesis entangler");
    }
  };

  for (std::uint8_t layer = 0; layer <= numBasisUses; ++layer) {
    emitFactor(wire1, static_cast<std::size_t>(2 * layer));
    emitFactor(wire0, static_cast<std::size_t>((2 * layer) + 1));
    if (layer < numBasisUses) {
      auto* entangler = emitEntangler(layer);
      wire0 = entangler->getResult(0);
      wire1 = entangler->getResult(1);
    }
  }

  return SynthesizedUnitary2Q{
      .qubit0 = wire0,
      .qubit1 = wire1,
      .globalPhase = globalPhase,
  };
}

} // namespace mlir::qco::decomposition
