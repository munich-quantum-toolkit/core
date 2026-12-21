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

/// Euclidean remainder mapping `a` into `[0, |b|)` for a nonzero constant `b`.
static double remEuclid(double a, double b) {
  const auto r = std::fmod(a, b);
  return (r < 0.0) ? r + std::abs(b) : r;
}

using namespace std::complex_literals;

namespace {

enum class Specialization : std::uint8_t {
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

struct Projection {
  Specialization kind;
  double a;
  double b;
  double c;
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
    std::ranges::transform(
        m.entries(), m2Real.begin(), [randA, randB](Complex value) {
          return (randA * value.real()) + (randB * value.imag());
        });
    const Matrix4x4 p = symmetricEigenDecomposition4x4(m2Real).eigenvectors;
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

static std::optional<std::pair<Projection, Complex>>
bestSpecialization(const std::array<double, 3>& coordinates,
                   double requestedFidelity) {
  const auto [a, b, c] = coordinates;
  constexpr auto q = WEYL_PI_OVER_4;
  const auto partial = closestPartialSwap(a, b, c);
  const auto flipped = closestPartialSwap(a, b, -c);
  const auto ab = (a + b) / 2.;
  const auto bc = (b + c) / 2.;
  using enum Specialization;
  // The first admissible family determines both the estimate and the factors.
  const auto candidates = std::to_array<Projection>({
      {.kind = IdEquiv, .a = 0., .b = 0., .c = 0.},
      {.kind = SWAPEquiv, .a = q, .b = q, .c = q},
      {.kind = SWAPEquiv, .a = q, .b = q, .c = -q},
      {.kind = PartialSWAPEquiv, .a = partial, .b = partial, .c = partial},
      {.kind = PartialSWAPFlipEquiv, .a = flipped, .b = flipped, .c = -flipped},
      {.kind = ControlledEquiv, .a = a, .b = 0., .c = 0.},
      {.kind = MirrorControlledEquiv, .a = q, .b = q, .c = c},
      {.kind = FSimaabEquiv, .a = ab, .b = ab, .c = c},
      {.kind = FSimabbEquiv, .a = a, .b = bc, .c = bc},
      {.kind = FSimabmbEquiv, .a = a, .b = (b - c) / 2., .c = (c - b) / 2.},
  });
  for (const auto& candidate : candidates) {
    // Fidelity can round to one for resolvable angle differences.
    if (requestedFidelity == 1. &&
        !(std::abs(a - candidate.a) <= WEYL_DIAGONALIZATION_TOLERANCE &&
          std::abs(b - candidate.b) <= WEYL_DIAGONALIZATION_TOLERANCE &&
          std::abs(c - candidate.c) <= WEYL_DIAGONALIZATION_TOLERANCE)) {
      continue;
    }
    const auto trace = getTrace(a, b, c, candidate.a, candidate.b, candidate.c);
    if (requestedFidelity == 1. ||
        traceToFidelity(trace) >= requestedFidelity) {
      return std::pair{candidate, trace};
    }
  }
  return std::nullopt;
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
  dReal = {dReal[order[0]], dReal[order[1]], dReal[order[2]], dReal[3]};

  const Matrix4x4 pOrig = p;
  for (std::size_t row = 0; row < Matrix4x4::K_ROWS; ++row) {
    for (std::size_t col = 0; col < order.size(); ++col) {
      p(row, col) = pOrig(row, order[col]);
    }
  }
  if (p.determinant().real() < 0.0) {
    for (std::size_t row = 0; row < Matrix4x4::K_ROWS; ++row) {
      auto& entry = p(row, 3);
      entry = -entry;
    }
  }
  return std::tuple{uP, p, cs, dReal};
}

bool TwoQubitWeylDecomposition::decompose(const Matrix4x4& unitary,
                                          std::optional<double> fidelity,
                                          uint64_t seed, bool withFactors) {
  if (fidelity && !(*fidelity >= 0.0 && *fidelity <= 1.0)) {
    llvm::reportFatalInternalError(llvm::formatv(
        "TwoQubitWeylDecomposition: fidelity must be finite and in [0, 1] "
        "(got {0})",
        *fidelity));
  }
  // A coordinate-only estimate cannot check the reconstruction below.
  if (!withFactors &&
      !(unitary * unitary.adjoint()).isIdentity(WEYL_TOLERANCE)) {
    return false;
  }
  const auto [u, phase] = projectToSU4(unitary);
  auto ordered = computeOrderedWeylCoordinates(u, seed);
  if (!ordered) {
    return false;
  }
  auto& [uP, p, cs, dReal] = *ordered;
  if (withFactors) {
    const Matrix4x4 temp = Matrix4x4::fromDiagonal(
        std::exp(1i * dReal[0]), std::exp(1i * dReal[1]),
        std::exp(1i * dReal[2]), std::exp(1i * dReal[3]));
    const auto k1 =
        magicBasisTransform(uP * p * temp, /*outOfMagicBasis=*/false);
    const auto k2 = magicBasisTransform(p.adjoint(), /*outOfMagicBasis=*/false);
    const auto left = decomposeTwoQubitProductGate(k1);
    const auto right = decomposeTwoQubitProductGate(k2);
    if (!left || !right) {
      return false;
    }
    double phaseL = 0., phaseR = 0.;
    std::tie(k1l_, k1r_, phaseL) = *left;
    std::tie(k2l_, k2r_, phaseR) = *right;
    globalPhase_ = phase + (phaseL + phaseR);
  }

  constexpr auto halfPi = WEYL_PI / 2.;
  int reflections = 0;
  const auto shift = [&](double& angle, const Matrix2x2& pauli) {
    if (angle > halfPi) {
      angle -= 3. * halfPi;
      if (withFactors) {
        k1l_ = k1l_ * pauli;
        k1r_ = k1r_ * pauli;
      }
      globalPhase_ += halfPi;
      if (reflections == 1) {
        globalPhase_ -= WEYL_PI;
      }
    }
  };
  const auto reflect = [&](double& angle, const Matrix2x2& pauli) {
    angle = halfPi - angle;
    if (withFactors) {
      k1l_ = k1l_ * pauli;
      k2r_ = pauli * k2r_;
    }
  };
  auto& [b, a, c] = cs;
  shift(b, I_PAULI_Y);
  shift(a, I_PAULI_X);
  if (b > WEYL_PI_OVER_4) {
    reflect(b, I_PAULI_Y);
    ++reflections;
    globalPhase_ -= halfPi;
  }
  if (a > WEYL_PI_OVER_4) {
    reflect(a, I_PAULI_X);
    ++reflections;
    globalPhase_ += halfPi;
    if (reflections == 1) {
      globalPhase_ -= WEYL_PI;
    }
  }
  shift(c, I_PAULI_Z);
  if (reflections == 1) {
    reflect(c, I_PAULI_Z);
    globalPhase_ += halfPi;
  }
  if (c > WEYL_PI_OVER_4) {
    c -= halfPi;
    if (withFactors) {
      k1l_ = k1l_ * I_PAULI_Z;
      k1r_ = k1r_ * I_PAULI_Z;
    }
    globalPhase_ -= halfPi;
  }
  a_ = a;
  b_ = b;
  c_ = c;
  // Near-unitary inputs can fail the stricter local-factor postcondition.
  if (withFactors && !unitaryMatrix().isApprox(unitary, WEYL_TOLERANCE)) {
    return false;
  }
  return !fidelity || applySpecialization(*fidelity, withFactors);
}

std::optional<TwoQubitWeylDecomposition>
TwoQubitWeylDecomposition::create(const Matrix4x4& unitaryMatrix,
                                  std::optional<double> fidelity,
                                  uint64_t seed) {
  TwoQubitWeylDecomposition result;
  if (!result.decompose(unitaryMatrix, fidelity, seed, /*withFactors=*/true)) {
    return std::nullopt;
  }
  return result;
}

std::optional<std::array<double, 3>>
TwoQubitWeylDecomposition::weylCoordinates(const Matrix4x4& unitaryMatrix,
                                           std::optional<double> fidelity,
                                           uint64_t seed) {
  TwoQubitWeylDecomposition result;
  if (!result.decompose(unitaryMatrix, fidelity, seed, /*withFactors=*/false)) {
    return std::nullopt;
  }
  return result.coordinates();
}

Matrix4x4 TwoQubitWeylDecomposition::unitaryMatrix() const {
  return Matrix4x4::kron(k1l_, k1r_) * getCanonicalMatrix() *
         Matrix4x4::kron(k2l_, k2r_) * std::polar(1.0, globalPhase_);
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

bool TwoQubitWeylDecomposition::applySpecialization(double requestedFidelity,
                                                    bool withFactors) {
  auto selected = bestSpecialization(coordinates(), requestedFidelity);
  if (!selected) {
    return true;
  }
  auto& [projection, trace] = *selected;
  auto& [kind, a, b, c] = projection;
  // Both corners map to the positive SWAP, with different local corrections.
  const bool flipped = kind == Specialization::SWAPEquiv && c_ <= 0.;
  if (kind == Specialization::SWAPEquiv) {
    c = WEYL_PI_OVER_4;
    trace = flipped ? getTrace(WEYL_PI / 2. - a_, b_, -c_, a, b, c)
                    : getTrace(a_, b_, c_, a, b, c);
  }
  if (traceToFidelity(trace) + WEYL_DIAGONALIZATION_TOLERANCE <
      requestedFidelity) {
    return false;
  }
  a_ = a;
  b_ = b;
  c_ = c;
  if (!withFactors) {
    return true;
  }
  switch (kind) {
  case Specialization::SWAPEquiv:
    if (flipped) {
      globalPhase_ += WEYL_PI / 2.;
      k1l_ = k1l_ * I_PAULI_Z;
      k1r_ = k1r_ * I_PAULI_Z;
    }
    std::swap(k2l_, k2r_);
    [[fallthrough]];
  case Specialization::IdEquiv:
    k1l_ = k1l_ * k2l_;
    k1r_ = k1r_ * k2r_;
    k2l_ = Matrix2x2::identity();
    k2r_ = Matrix2x2::identity();
    break;
  case Specialization::PartialSWAPEquiv:
  case Specialization::PartialSWAPFlipEquiv:
    k1l_ = k1l_ * k2l_;
    if (kind == Specialization::PartialSWAPEquiv) {
      k1r_ = k1r_ * k2l_;
      k2r_ = k2l_.adjoint() * k2r_;
    } else {
      k1r_ = k1r_ * I_PAULI_Z * k2l_ * I_PAULI_Z;
      k2r_ = I_PAULI_Z * k2l_.adjoint() * I_PAULI_Z * k2r_;
    }
    k2l_ = Matrix2x2::identity();
    break;
  case Specialization::ControlledEquiv: {
    const auto [k2ltheta, k2lphi, k2llambda, k2lphase] =
        anglesFromUnitary(k2l_, SingleQubitBasis::XYX);
    const auto [k2rtheta, k2rphi, k2rlambda, k2rphase] =
        anglesFromUnitary(k2r_, SingleQubitBasis::XYX);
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
    globalPhase_ += k2lphase;
    k1l_ = k1l_ * RZOp::unitaryMatrix(k2lphi);
    k2l_ = RYOp::unitaryMatrix(k2ltheta) * RZOp::unitaryMatrix(k2llambda);
    k1r_ = k1r_ * RZOp::unitaryMatrix(k2lphi);
    k2r_ = RZOp::unitaryMatrix(-k2lphi) * k2r_;
    break;
  }
  case Specialization::FSimabbEquiv:
  case Specialization::FSimabmbEquiv: {
    const auto [theta, phi, lambda, phase] =
        anglesFromUnitary(k2l_, SingleQubitBasis::XYX);
    globalPhase_ += phase;
    k1l_ = k1l_ * RXOp::unitaryMatrix(phi);
    k2l_ = RYOp::unitaryMatrix(theta) * RXOp::unitaryMatrix(lambda);
    if (kind == Specialization::FSimabbEquiv) {
      k1r_ = k1r_ * RXOp::unitaryMatrix(phi);
      k2r_ = RXOp::unitaryMatrix(-phi) * k2r_;
    } else {
      k1r_ = k1r_ * I_PAULI_Z * RXOp::unitaryMatrix(phi) * I_PAULI_Z;
      k2r_ = I_PAULI_Z * RXOp::unitaryMatrix(-phi) * I_PAULI_Z * k2r_;
    }
    break;
  }
  }
  globalPhase_ += std::arg(trace);
  return true;
}

constexpr double EIGHTH_PI = std::numbers::pi / 8.;

static auto& lastLocal(TwoQubitNativeDecomposition& result) {
  return result.steps.empty() ? result.initial : result.steps.back().after;
}

/// Attach U's outer local factors to a synthesis of its canonical matrix.
static void attachLocalFactors(TwoQubitNativeDecomposition& result,
                               const TwoQubitWeylDecomposition& target) {
  result.initial.q0 = result.initial.q0 * target.k2l();
  result.initial.q1 = result.initial.q1 * target.k2r();
  auto& last = lastLocal(result);
  last.q0 = target.k1l() * last.q0;
  last.q1 = target.k1r() * last.q1;
  result.globalPhase += target.globalPhase();
}

/// Convert a circuit locally equivalent to target to an exact realization.
static void align(TwoQubitNativeDecomposition& result,
                  const TwoQubitWeylDecomposition& circuit,
                  const TwoQubitWeylDecomposition& target) {
  result.initial.q0 = result.initial.q0 * circuit.k2l().adjoint();
  result.initial.q1 = result.initial.q1 * circuit.k2r().adjoint();
  auto& last = lastLocal(result);
  last.q0 = circuit.k1l().adjoint() * last.q0;
  last.q1 = circuit.k1r().adjoint() * last.q1;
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
    result.initial.q0 = result.initial.q0 * y;
    last.q1 = x * last.q1;
    last.q0 = minusZ * last.q0;
  }
  attachLocalFactors(result, target);
}

static TwoQubitNativeDecomposition
oneGate(const TwoQubitWeylDecomposition& target) {
  TwoQubitNativeDecomposition result;
  result.steps.emplace_back();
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
  TwoQubitNativeDecomposition result{.steps = {{.after = {left, right}}, {}}};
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
    TwoQubitNativeDecomposition result;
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
  auto& middle = before.steps.back().after;
  middle.q0 = after->initial.q0 * middle.q0;
  middle.q1 = after->initial.q1 * middle.q1;
  before.steps.append(after->steps);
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
  const auto axes = pauliAxes(entangler.gate);
  const auto rotations = pauliRotations(kak.coordinates());
  TwoQubitNativeDecomposition result;
  result.steps.reserve(rotations.size());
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
    auto& last = lastLocal(result);
    last.q0 = left.adjoint() * last.q0;
    last.q1 = right.adjoint() * last.q1;
    result.steps.push_back({.after = {left, right}, .angle = angle});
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
      result.steps.size() == 1) {
    const auto commute = [](Matrix2x2& before, Matrix2x2& after,
                            Matrix2x2& opposite) {
      auto prefix = Matrix2x2::identity();
      auto frame = before;
      if (std::abs(frame(0, 0)) > MATRIX_TOLERANCE &&
          std::abs(frame(0, 1)) > MATRIX_TOLERANCE) {
        prefix = SXOp::getUnitaryMatrix();
        frame = frame * prefix.adjoint();
      }
      if (std::abs(frame(0, 0)) <= MATRIX_TOLERANCE) {
        opposite = opposite * ZOp::getUnitaryMatrix();
      } else if (std::abs(frame(0, 1)) > MATRIX_TOLERANCE) {
        return;
      }
      after = after * frame;
      before = prefix;
    };
    auto& after = result.steps.front().after;
    commute(result.initial.q1, after.q1, after.q0);
    commute(result.initial.q0, after.q0, after.q1);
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
  const auto emitFactor = [&](Value& wire, const Matrix2x2& factor) {
    const auto synthesized = synthesizeUnitary1QEuler(
        builder, loc, wire, factor, /*runSize=*/0,
        /*hasNonBasisGate=*/true, basis, std::nullopt, constant);
    wire = synthesized->qubit;
    globalPhase += synthesized->globalPhase;
  };
  const auto parameter = [&](double angle) {
    return constant ? constant(angle)
                    : mqt::constantFromScalar(builder, loc, angle);
  };
  const auto emitEntangler = [&](double angle) -> Operation* {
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

  emitFactor(wire1, decomposition.initial.q1);
  emitFactor(wire0, decomposition.initial.q0);
  for (const auto& step : decomposition.steps) {
    auto* entangler = emitEntangler(step.angle);
    wire0 = entangler->getResult(0);
    wire1 = entangler->getResult(1);
    emitFactor(wire1, step.after.q1);
    emitFactor(wire0, step.after.q0);
  }

  return SynthesizedUnitary2Q{
      .qubit0 = wire0,
      .qubit1 = wire1,
      .globalPhase = globalPhase,
  };
}

} // namespace mlir::qco::decomposition
