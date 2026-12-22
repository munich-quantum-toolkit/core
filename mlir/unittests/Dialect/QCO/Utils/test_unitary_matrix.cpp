/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "mqt/Dialect/QCO/Utils/Matrix.h"

#include "gtest/gtest.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numbers>
#include <random>
#include <utility>

using namespace std::complex_literals;

namespace mlir::qco {

static_assert(SupportedMatrix<Matrix2x2>);
static_assert(SupportedMatrix<Matrix4x4>);
static_assert(SupportedMatrix<DynamicMatrix>);
static_assert(!SupportedMatrix<int>);

[[nodiscard]] static constexpr Matrix2x2 pauliX() {
  return Matrix2x2::fromElements(0, 1, 1, 0);
}

[[nodiscard]] static constexpr Matrix4x4 swapMatrix() {
  return Matrix4x4::fromElements(1, 0, 0, 0,  // row 0
                                 0, 0, 1, 0,  // row 1
                                 0, 1, 0, 0,  // row 2
                                 0, 0, 0, 1); // row 3
}

[[nodiscard]] static DynamicMatrix cyclicPermutation(const int64_t dim) {
  DynamicMatrix matrix(dim);
  for (int64_t row = 0; row < dim; ++row) {
    matrix(row, (row + 1) % dim) = 1.0;
  }
  return matrix;
}

[[nodiscard]] static DynamicMatrix diagonalUnitary(const int64_t dim) {
  DynamicMatrix matrix(dim);
  for (int64_t i = 0; i < dim; ++i) {
    matrix(i, i) = std::exp(1i * (0.1 * static_cast<double>(i)));
  }
  return matrix;
}

[[nodiscard]] static Matrix4x4 nonDiagonalTestMatrix4x4() {
  return Matrix4x4::fromElements(1.0, 0.5, -0.25, 0.0,  // row 0
                                 -1.0, 2.0, 0.75, 0.25, // row 1
                                 0.5, -0.5, 1.5, -1.0,  // row 2
                                 0.0, 1.0, 0.5, -2.0);  // row 3
}

TEST(UnitaryMatrix2x2, IdentityAndAccess) {
  const Matrix2x2 identity = Matrix2x2::identity();
  EXPECT_TRUE(identity.isApprox(Matrix2x2::fromElements(1, 0, 0, 1)));
  EXPECT_EQ(identity(0, 1), 0.0);
  Matrix2x2 mutableMatrix = identity;
  mutableMatrix(1, 1) = 2.0;
  EXPECT_EQ(mutableMatrix(1, 1), 2.0);
}

TEST(UnitaryMatrix2x2, RejectsOffDiagonalNaN) {
  auto matrix = Matrix2x2::identity();
  matrix(0, 1) = {0., std::numeric_limits<double>::quiet_NaN()};
  EXPECT_FALSE(matrix.isIdentity());
  EXPECT_FALSE(DynamicMatrix(matrix).isIdentity());
}

TEST(UnitaryMatrix2x2, MultiplyAdjointTraceDeterminant) {
  const Matrix2x2 x = pauliX();
  const Matrix2x2 identity = Matrix2x2::identity();

  EXPECT_TRUE((x * x).isApprox(identity));
  EXPECT_TRUE((identity * x).isApprox(x));
  EXPECT_TRUE((x * std::exp(1i * 0.5))
                  .isApprox(Matrix2x2::fromElements(0, std::exp(1i * 0.5),
                                                    std::exp(1i * 0.5), 0)));
  Matrix2x2 scaled = x;
  scaled *= std::exp(1i * 0.5);
  EXPECT_TRUE(scaled.isApprox(x * std::exp(1i * 0.5)));
  EXPECT_TRUE(x.adjoint().isApprox(x));
  EXPECT_EQ(x.trace(), Complex(0.0, 0.0));
  EXPECT_EQ(identity.trace(), Complex(2.0, 0.0));
  EXPECT_EQ(x.determinant(), Complex(-1.0, 0.0));
  EXPECT_EQ(identity.determinant(), Complex(1.0, 0.0));
}

TEST(UnitaryMatrix2x2, PremultiplyBy) {
  const Matrix2x2 x = pauliX();
  const Matrix2x2 y = Matrix2x2::fromElements(1, 0, 0, std::exp(1i * 0.5));
  Matrix2x2 acc = Matrix2x2::identity();
  acc.premultiplyBy(x);
  acc.premultiplyBy(y);
  EXPECT_TRUE(acc.isApprox(y * x));
}

TEST(UnitaryMatrix2x2, IsApprox) {
  const Matrix2x2 a = Matrix2x2::identity();
  Matrix2x2 b = a;
  b(0, 0) += 1e-15;
  EXPECT_TRUE(a.isApprox(b));
  EXPECT_FALSE(a.isApprox(pauliX()));
  b(0, 1) = {3., 4.};
  EXPECT_TRUE(a.isApprox(b, 5.));
  EXPECT_FALSE(a.isApprox(b, 4.5));
}

TEST(UnitaryMatrix4x4, IdentityAndAccess) {
  const Matrix4x4 identity = Matrix4x4::identity();
  EXPECT_TRUE(identity.isApprox(Matrix4x4::fromElements(1, 0, 0, 0,    // row 0
                                                        0, 1, 0, 0,    // row 1
                                                        0, 0, 1, 0,    // row 2
                                                        0, 0, 0, 1))); // row 3
  EXPECT_EQ(identity(2, 2), 1.0);
  EXPECT_TRUE((swapMatrix() * 2.0)(0, 0) == 2.0);
}

TEST(UnitaryMatrix4x4, MultiplyAdjointTraceDeterminant) {
  const Matrix4x4 swap = swapMatrix();
  const Matrix4x4 identity = Matrix4x4::identity();

  EXPECT_TRUE((swap * swap).isApprox(identity));
  EXPECT_TRUE(swap.adjoint().isApprox(swap));
  Matrix4x4 scaled = swap;
  scaled *= 2.0;
  EXPECT_TRUE(scaled.isApprox(swap * 2.0));
  EXPECT_EQ(identity.trace(), Complex(4.0, 0.0));
  EXPECT_EQ(identity.determinant(), Complex(1.0, 0.0));
  EXPECT_EQ(swap.determinant(), Complex(-1.0, 0.0));
}

TEST(UnitaryMatrix4x4, PremultiplyBy) {
  const Matrix4x4 swap = swapMatrix();
  const Matrix4x4 phase = Matrix4x4::identity() * std::exp(1i * 0.25);
  Matrix4x4 acc = Matrix4x4::identity();
  acc.premultiplyBy(swap);
  acc.premultiplyBy(phase);
  EXPECT_TRUE(acc.isApprox(phase * swap));
}

TEST(UnitaryMatrix4x4, PremultiplyByEmbedded1Q) {
  const auto gate = Matrix2x2::fromElements(0.6, 0.8i, 0.8, -0.6i);
  const auto input = Matrix4x4::kron(gate, gate.adjoint()) * swapMatrix();
  for (size_t wire = 0; wire < 2; ++wire) {
    auto product = input;
    product.premultiplyByEmbedded1Q(gate, wire);
    EXPECT_TRUE(product.isApprox(gate.embedInTwoQubit(wire) * input));
  }
}

TEST(UnitaryMatrix4x4, IsApprox) {
  const Matrix4x4 a = Matrix4x4::identity();
  Matrix4x4 b = a;
  b(3, 3) += 1e-15;
  EXPECT_TRUE(a.isApprox(b));
  EXPECT_FALSE(a.isApprox(swapMatrix()));
}

TEST(DynamicMatrix, DefaultAndSizedConstruction) {
  const DynamicMatrix empty;
  EXPECT_EQ(empty.rows(), 0);
  EXPECT_EQ(empty.cols(), 0);

  const DynamicMatrix sized(2);
  EXPECT_EQ(sized.rows(), 2);
  EXPECT_EQ(sized(0, 0), 0.0);
  EXPECT_EQ(sized(1, 1), 0.0);
}

TEST(DynamicMatrix, CopyMoveAssign) {
  DynamicMatrix original(2);
  original(0, 0) = 1.0;
  original(1, 1) = 1.0;

  DynamicMatrix copied(original);
  EXPECT_TRUE(copied.isApprox(original));

  DynamicMatrix moved(std::move(copied));
  EXPECT_TRUE(moved.isApprox(original));

  copied = original;
  EXPECT_TRUE(copied.isApprox(original));

  DynamicMatrix moveAssigned(1);
  moveAssigned = std::move(moved);
  EXPECT_TRUE(moveAssigned.isApprox(original));
  moved = original;
  moved(0, 0) = 2.0;
  EXPECT_EQ(original(0, 0), 1.0);
}

TEST(DynamicMatrix, IdentityAndElementAccess) {
  const DynamicMatrix identity = DynamicMatrix::identity(3);
  EXPECT_EQ(identity.rows(), 3);
  EXPECT_EQ(identity.cols(), 3);
  EXPECT_EQ(identity(0, 0), 1.0);
  EXPECT_EQ(identity(1, 2), 0.0);
  EXPECT_EQ(identity(2, 2), 1.0);
  EXPECT_TRUE(identity.isIdentity());

  DynamicMatrix mutableMatrix = identity;
  mutableMatrix(1, 1) = 0.5;
  EXPECT_EQ(mutableMatrix(1, 1), 0.5);
}

TEST(DynamicMatrix, FromFixedMatrix) {
  const Matrix2x2 x = pauliX();
  EXPECT_TRUE(DynamicMatrix(x).adjoint().isApprox(x.adjoint()));
  const Complex global = std::polar(1.0, 0.25);
  EXPECT_TRUE(
      DynamicMatrix(x * global).adjoint().isApprox((x * global).adjoint()));
  EXPECT_TRUE(DynamicMatrix(x).isApprox(x));
  EXPECT_TRUE(DynamicMatrix(swapMatrix()).isApprox(swapMatrix()));
}

TEST(DynamicMatrix, ScalarMultiplyAssign) {
  DynamicMatrix matrix = DynamicMatrix::identity(2);
  matrix *= std::exp(Complex{0.0, 0.5});
  EXPECT_TRUE(matrix.isApprox(DynamicMatrix::identity(2) *
                              std::exp(Complex{0.0, 0.5})));
}

TEST(DynamicMatrix, PremultiplyBy) {
  const DynamicMatrix x(pauliX());
  const auto y =
      DynamicMatrix(Matrix2x2::fromElements(1, 0, 0, std::exp(1i * 0.5)));
  DynamicMatrix acc = DynamicMatrix::identity(2);
  acc.premultiplyBy(x);
  acc.premultiplyBy(y);
  EXPECT_TRUE(acc.isApprox(y * x));
}

TEST(DynamicMatrix, PremultiplyByEmbeddedMatchesDense) {
  const Matrix2x2 x = pauliX();
  const auto gate = nonDiagonalTestMatrix4x4();
  for (const size_t numQubits : {1U, 2U, 3U}) {
    const auto dim = static_cast<int64_t>(uint64_t{1} << numQubits);
    for (size_t q0 = 0; q0 < numQubits; ++q0) {
      const auto input = x.embedInNqubit(numQubits, q0);
      auto single = DynamicMatrix::identity(dim);
      single.premultiplyByEmbedded1Q(x, numQubits, q0);
      EXPECT_TRUE(single.isApprox(input));
      for (size_t q1 = 0; q1 < numQubits; ++q1) {
        if (q0 == q1) {
          continue;
        }
        auto product = input;
        product.premultiplyByEmbedded2Q(gate, numQubits, q0, q1);
        EXPECT_TRUE(
            product.isApprox(gate.embedInNqubit(numQubits, q0, q1) * input));
      }
    }
  }
}

TEST(DynamicMatrix, AssignFrom) {
  DynamicMatrix dynamic;

  dynamic.assignFrom(Complex{0.25, 0.5});
  EXPECT_EQ(dynamic.rows(), 1);
  EXPECT_EQ(dynamic(0, 0), (Complex{0.25, 0.5}));

  dynamic.assignFrom(pauliX());
  EXPECT_TRUE(dynamic.isApprox(pauliX()));

  dynamic.assignFrom(swapMatrix());
  EXPECT_TRUE(dynamic.isApprox(swapMatrix()));
}

TEST(DynamicMatrix, SetBottomRightCorner) {
  const Matrix2x2 x = pauliX();
  const Matrix4x4 swap = swapMatrix();

  DynamicMatrix with2x2 = DynamicMatrix::identity(4);
  with2x2.setBottomRightCorner(DynamicMatrix(x));
  EXPECT_EQ(with2x2(0, 0), 1.0);
  EXPECT_EQ(with2x2(2, 2), 0.0);
  EXPECT_EQ(with2x2(2, 3), 1.0);
  EXPECT_EQ(with2x2(3, 2), 1.0);

  DynamicMatrix with4x4 = DynamicMatrix::identity(6);
  with4x4.setBottomRightCorner(DynamicMatrix(swap));
  EXPECT_EQ(with4x4(0, 0), 1.0);
  EXPECT_EQ(with4x4(1, 1), 1.0);
  EXPECT_EQ(with4x4(2, 2), 1.0);
  EXPECT_EQ(with4x4(3, 4), 1.0);
  EXPECT_EQ(with4x4(4, 3), 1.0);
  EXPECT_EQ(with4x4(5, 5), 1.0);

  DynamicMatrix block = DynamicMatrix::identity(2);
  block(0, 1) = 1i;
  DynamicMatrix withDynamic = DynamicMatrix::identity(3);
  withDynamic.setBottomRightCorner(block);
  EXPECT_EQ(withDynamic(1, 1), 1.0);
  EXPECT_EQ(withDynamic(1, 2), 1i);
  EXPECT_EQ(withDynamic(2, 1), 0.0);
}

TEST(DynamicMatrix, Adjoint) {
  DynamicMatrix matrix(2);
  matrix(0, 0) = 1.0;
  matrix(0, 1) = 1i;
  matrix(1, 0) = 0.0;
  matrix(1, 1) = 1.0;

  const DynamicMatrix adjoint = matrix.adjoint();
  EXPECT_EQ(adjoint(0, 0), 1.0);
  EXPECT_EQ(adjoint(0, 1), 0.0);
  EXPECT_EQ(adjoint(1, 0), -1i);
  EXPECT_EQ(adjoint(1, 1), 1.0);
}

TEST(DynamicMatrix, IsApproxRejectsMismatchedExtents) {
  EXPECT_FALSE(DynamicMatrix::identity(1).isApprox(DynamicMatrix::identity(2)));
}

TEST(DynamicMatrix, IsApproxOverloads) {
  const Matrix2x2 x = pauliX();
  const Matrix4x4 swap = swapMatrix();

  const DynamicMatrix as2x2(x);
  EXPECT_TRUE(as2x2.isApprox(x));
  EXPECT_FALSE(as2x2.isApprox(Matrix2x2::identity()));

  const DynamicMatrix as4x4(swap);
  EXPECT_TRUE(as4x4.isApprox(swap));
  EXPECT_FALSE(as4x4.isApprox(Matrix4x4::identity()));

  DynamicMatrix wrongDim = DynamicMatrix::identity(3);
  EXPECT_FALSE(wrongDim.isApprox(x));
  EXPECT_FALSE(wrongDim.isApprox(swap));

  const DynamicMatrix a = DynamicMatrix::identity(2);
  DynamicMatrix b = a;
  b(1, 0) += 1e-15;
  EXPECT_TRUE(a.isApprox(b));
  EXPECT_FALSE(a.isApprox(DynamicMatrix::identity(3)));
}

TEST(Matrix2x2, AssignFromDynamicMatrix) {
  const Matrix2x2 x = pauliX();

  DynamicMatrix dynamic;
  dynamic.assignFrom(x);

  Matrix2x2 out = Matrix2x2::identity();
  EXPECT_TRUE(out.assignFrom(dynamic));
  EXPECT_TRUE(out.isApprox(x));
  EXPECT_FALSE(out.assignFrom(DynamicMatrix::identity(3)));
}

TEST(Matrix4x4, AssignFromDynamicMatrix) {
  const Matrix4x4 swap = swapMatrix();

  DynamicMatrix dynamic;
  dynamic.assignFrom(swap);

  Matrix4x4 out = Matrix4x4::identity();
  EXPECT_TRUE(out.assignFrom(dynamic));
  EXPECT_TRUE(out.isApprox(swap));
  EXPECT_FALSE(out.assignFrom(DynamicMatrix::identity(2)));
  EXPECT_TRUE(out.isApprox(swap));
}

TEST(UnitaryMatrix2x2, TransposeAndIsIdentity) {
  const Matrix2x2 m = Matrix2x2::fromElements(1, 2i, 3, 4);
  EXPECT_TRUE(m.transpose().isApprox(Matrix2x2::fromElements(1, 3, 2i, 4)));
  EXPECT_TRUE(Matrix2x2::identity().isIdentity());
  EXPECT_FALSE(pauliX().isIdentity());
  Matrix2x2 nearIdentity = Matrix2x2::identity();
  nearIdentity(0, 1) = 1e-15;
  EXPECT_TRUE(nearIdentity.isIdentity());
  nearIdentity(0, 1) = 1.0;
  EXPECT_FALSE(nearIdentity.isIdentity());
}

TEST(UnitaryMatrix4x4, TransposeAndIsIdentity) {
  Matrix4x4 m = Matrix4x4::identity();
  m(0, 3) = 2i;
  m(3, 0) = 5.0;
  const Matrix4x4 t = m.transpose();
  EXPECT_EQ(t(3, 0), 2i);
  EXPECT_EQ(t(0, 3), 5.0);
  EXPECT_TRUE(Matrix4x4::identity().isIdentity());
  EXPECT_FALSE(swapMatrix().isIdentity());
}

TEST(UnitaryMatrix4x4, Diagonal) {
  const Matrix4x4 m = Matrix4x4::fromElements(Complex{1, 1}, 0, 0, 0,  // row 0
                                              0, Complex{2, 2}, 0, 0,  // row 1
                                              0, 0, Complex{3, 3}, 0,  // row 2
                                              0, 0, 0, Complex{4, 4}); // row 3
  const auto diag = m.diagonal();
  EXPECT_EQ(diag[0], (Complex{1, 1}));
  EXPECT_EQ(diag[3], (Complex{4, 4}));
  EXPECT_TRUE(Matrix4x4::fromDiagonal(diag).isApprox(m));
}

TEST(UnitaryMatrix4x4, KroneckerProduct) {
  const Matrix2x2 x = pauliX();
  // X (x) I should swap the high bit.
  const Matrix4x4 xi = Matrix4x4::kron(x, Matrix2x2::identity());
  EXPECT_TRUE(xi.isApprox(Matrix4x4::fromElements(0, 0, 1, 0, // row 0
                                                  0, 0, 0, 1, // row 1
                                                  1, 0, 0, 0, // row 2
                                                  0, 1, 0, 0)));
  // I (x) X swaps the low bit.
  const Matrix4x4 ix = Matrix4x4::kron(Matrix2x2::identity(), x);
  EXPECT_TRUE(ix.isApprox(Matrix4x4::fromElements(0, 1, 0, 0, // row 0
                                                  1, 0, 0, 0, // row 1
                                                  0, 0, 0, 1, // row 2
                                                  0, 0, 1, 0)));
}

TEST(UnitaryMatrix4x4, ReorderTwoQubitMatrix) {
  const Matrix2x2 x = pauliX();
  const Matrix4x4 onHigh = Matrix4x4::kron(x, Matrix2x2::identity());
  const Matrix4x4 onLow = Matrix4x4::kron(Matrix2x2::identity(), x);

  EXPECT_TRUE(onHigh.reorderForQubits(0, 1).isApprox(onHigh));
  EXPECT_TRUE(onHigh.reorderForQubits(1, 0).isApprox(onLow));
  EXPECT_TRUE(onLow.reorderForQubits(1, 0).isApprox(onHigh));
}

TEST(UnitaryDynamicMatrix, NQubitEmbedMatchesTwoQubitSpecialization) {
  const Matrix2x2 x = pauliX();
  constexpr Matrix4x4 cx = Matrix4x4::fromElements(1, 0, 0, 0, //
                                                   0, 1, 0, 0, //
                                                   0, 0, 0, 1, //
                                                   0, 0, 1, 0);
  EXPECT_TRUE(x.embedInNqubit(2, 0).isApprox(
      Matrix4x4::kron(x, Matrix2x2::identity())));
  EXPECT_TRUE(x.embedInNqubit(2, 1).isApprox(
      Matrix4x4::kron(Matrix2x2::identity(), x)));
  EXPECT_TRUE(cx.embedInNqubit(2, 0, 1).isApprox(cx.reorderForQubits(0, 1)));
  EXPECT_TRUE(cx.embedInNqubit(2, 1, 0).isApprox(cx.reorderForQubits(1, 0)));
  const DynamicMatrix cxOn01 = cx.embedInNqubit(3, 0, 1);
  const DynamicMatrix cxOn12 = cx.embedInNqubit(3, 1, 2);
  EXPECT_EQ(cxOn01.rows(), 8);
  EXPECT_EQ(cxOn12.rows(), 8);
  EXPECT_FALSE(cxOn01.isApprox(cxOn12));
}

TEST(UnitaryDynamicMatrix, EmbedSingleQubitOnMiddleWire) {
  const Matrix2x2 x = pauliX();
  const DynamicMatrix embedded = x.embedInNqubit(3, 1);
  EXPECT_EQ(embedded.rows(), 8);
  EXPECT_FALSE(embedded.isIdentity());

  const DynamicMatrix product = embedded * embedded;
  EXPECT_TRUE(product.isIdentity());
  EXPECT_NEAR(product.trace().real(), 8.0, MATRIX_TOLERANCE);
}

TEST(UnitaryDynamicMatrix, MultiplyTraceAndScalar) {
  const Matrix2x2 x = pauliX();
  const DynamicMatrix embedded = x.embedInNqubit(2, 0);
  EXPECT_FALSE(embedded.isIdentity());
  const Complex scalar = std::exp(1i * 0.3);
  EXPECT_TRUE((scalar * embedded).isApprox(embedded * scalar));
  const DynamicMatrix product = embedded * embedded;
  EXPECT_TRUE(product.isIdentity());
  EXPECT_NEAR(product.trace().real(), 4.0, MATRIX_TOLERANCE);
}

TEST(DynamicMatrix, MultiplyAdjointTraceAt4) {
  const auto swap = DynamicMatrix(swapMatrix());
  EXPECT_EQ(swap.rows(), 4);

  const DynamicMatrix product = swap * swap;
  EXPECT_TRUE(product.isIdentity());
  EXPECT_NEAR(product.trace().real(), 4.0, MATRIX_TOLERANCE);

  const DynamicMatrix adjoint = swap.adjoint();
  EXPECT_TRUE(adjoint.isApprox(swapMatrix()));
}

TEST(DynamicMatrix, MultiplyAt2) {
  const DynamicMatrix x(pauliX());
  EXPECT_EQ(x.rows(), 2);
  const DynamicMatrix product = x * x;
  EXPECT_TRUE(product.isIdentity());
  EXPECT_NEAR(product.trace().real(), 2.0, MATRIX_TOLERANCE);
  EXPECT_TRUE(product.isApprox(pauliX() * pauliX()));
}

TEST(DynamicMatrix, IsIdentityOffDiagonal) {
  DynamicMatrix matrix = DynamicMatrix::identity(2);
  matrix(0, 1) = 1.0;
  EXPECT_FALSE(matrix.isIdentity());
}

TEST(UnitaryMatrix2x2, ScalarLeftMultiply) {
  const Matrix2x2 x = pauliX();
  const Complex scalar = std::exp(1i * 0.5);
  EXPECT_TRUE((scalar * x).isApprox(x * scalar));
}

TEST(UnitaryMatrix4x4, ScalarLeftMultiply) {
  const Matrix4x4 swap = swapMatrix();
  const Complex scalar = std::exp(1i * 0.25);
  EXPECT_TRUE((scalar * swap).isApprox(swap * scalar));
}

TEST(SymmetricEigensolver, DiagonalMatrix) {
  std::array<double, 16> a{};
  a[0] = 3.0;
  a[5] = 1.0;
  a[10] = 4.0;
  a[15] = 2.0;
  const SymmetricEigenDecomposition4x4 result =
      symmetricEigenDecomposition4x4(a);
  EXPECT_NEAR(result.eigenvalues[0], 1.0, MATRIX_TOLERANCE);
  EXPECT_NEAR(result.eigenvalues[1], 2.0, MATRIX_TOLERANCE);
  EXPECT_NEAR(result.eigenvalues[2], 3.0, MATRIX_TOLERANCE);
  EXPECT_NEAR(result.eigenvalues[3], 4.0, MATRIX_TOLERANCE);
}

TEST(SymmetricEigensolver, ReconstructsRandomSymmetric) {
  std::mt19937 rng(0xC0FFEE);
  std::uniform_real_distribution dist(-2.0, 2.0);
  for (int trial = 0; trial < 50; ++trial) {
    std::array<double, 16> a{};
    for (size_t i = 0; i < 4; ++i) {
      for (size_t j = i; j < 4; ++j) {
        const double value = dist(rng);
        a[(i * 4) + j] = value;
        a[(j * 4) + i] = value;
      }
    }
    const SymmetricEigenDecomposition4x4 result =
        symmetricEigenDecomposition4x4(a);

    // Eigenvalues are ascending.
    for (size_t i = 0; i + 1 < 4; ++i) {
      EXPECT_LE(result.eigenvalues[i],
                result.eigenvalues[i + 1] + MATRIX_TOLERANCE);
    }

    // Eigenvectors are orthonormal: V^T V == I.
    const Matrix4x4& v = result.eigenvectors;
    EXPECT_TRUE((v.transpose() * v).isIdentity());

    // Reconstruction: V D V^T == A.
    const Matrix4x4 d = Matrix4x4::fromDiagonal({
        result.eigenvalues[0],
        result.eigenvalues[1],
        result.eigenvalues[2],
        result.eigenvalues[3],
    });
    const Matrix4x4 reconstructed = v * d * v.transpose();
    const Matrix4x4 original =
        Matrix4x4::fromElements(a[0], a[1], a[2], a[3],      // row 0
                                a[4], a[5], a[6], a[7],      // row 1
                                a[8], a[9], a[10], a[11],    // row 2
                                a[12], a[13], a[14], a[15]); // row 3
    EXPECT_TRUE(reconstructed.isApprox(original));
  }
}

TEST(SymmetricEigensolver, HandlesDegenerateSpectrum) {
  // A scalar multiple of the identity: every vector is an eigenvector, but the
  // returned basis must still be orthonormal.
  std::array<double, 16> a{};
  for (size_t i = 0; i < 4; ++i) {
    a[(i * 4) + i] = 2.5;
  }
  const SymmetricEigenDecomposition4x4 result =
      symmetricEigenDecomposition4x4(a);
  for (const double value : result.eigenvalues) {
    EXPECT_NEAR(value, 2.5, MATRIX_TOLERANCE);
  }
  const Matrix4x4& v = result.eigenvectors;
  EXPECT_TRUE((v.transpose() * v).isIdentity());
}

TEST(SymmetricEigensolver, SparseCornerElement) {
  std::array<double, 16> sparse{};
  sparse[15] = 7.0;
  const SymmetricEigenDecomposition4x4 fromArray =
      symmetricEigenDecomposition4x4(sparse);
  EXPECT_NEAR(fromArray.eigenvalues[3], 7.0, MATRIX_TOLERANCE);
  for (size_t i = 0; i + 1 < 4; ++i) {
    EXPECT_NEAR(fromArray.eigenvalues[i], 0.0, MATRIX_TOLERANCE);
  }
}

TEST(UnitaryPower, RejectsInvalidInputs) {
  EXPECT_FALSE(powerUnitary({}, .5));
  EXPECT_FALSE(powerUnitary(DynamicMatrix::identity(2),
                            std::numeric_limits<double>::infinity()));
}

TEST(UnitaryPower, PositiveIntegralPowersPreservePermutationsAndPhase) {
  const auto cycle = cyclicPermutation(8) * 1i;
  // 1017 = 1 mod 8. No rounding is necessary for this matrix.
  const auto power = powerUnitary(cycle, 1017.);
  ASSERT_TRUE(power);
  EXPECT_TRUE(power->isApprox(cycle, 0.));
}

TEST(UnitaryPower, PrincipalRoots) {
  for (const auto& matrix : {
           diagonalUnitary(1),
           diagonalUnitary(2),
           diagonalUnitary(4),
           diagonalUnitary(8),
           DynamicMatrix(swapMatrix()),
           cyclicPermutation(8),
       }) {
    const auto root = powerUnitary(matrix, .5);
    ASSERT_TRUE(root);
    EXPECT_TRUE((*root * *root).isApprox(matrix));
    EXPECT_TRUE((*root * root->adjoint()).isIdentity());
  }
  // The alternating eigenvector of an even cycle has eigenvalue -1.
  const auto root = powerUnitary(cyclicPermutation(8), .5);
  ASSERT_TRUE(root);
  Complex sum{};
  for (int64_t j = 0; j < 8; ++j) {
    sum += (j % 2 == 0 ? 1. : -1.) * (*root)(0, j);
  }
  EXPECT_NEAR(std::abs(sum - 1i), 0., MATRIX_TOLERANCE);
}

TEST(UnitaryPower, AdjointOnNegativeRealAxis) {
  DynamicMatrix matrix(2);
  matrix(0, 0) = -1.;
  matrix(1, 1) = Complex(-1., 1.e-16);
  const auto root = powerUnitary(matrix.adjoint(), .5);
  ASSERT_TRUE(root);
  EXPECT_NEAR(std::abs((*root)(0, 0) - 1i), 0., MATRIX_TOLERANCE);
  EXPECT_NEAR(std::abs((*root)(1, 1) + 1i), 0., MATRIX_TOLERANCE);
}

TEST(UnitaryPower, OppositeSidesOfNegativeRealAxis) {
  for (const double gap : {1.e-6, 1.e-12, 1.e-15}) {
    const auto angle = std::numbers::pi - gap;
    for (const int64_t n : {2, 4}) {
      const auto rotation = [n](double theta) {
        auto matrix = DynamicMatrix::identity(n);
        matrix(0, 0) = matrix(n - 1, n - 1) = std::cos(theta);
        matrix(0, n - 1) = matrix(n - 1, 0) = 1i * std::sin(theta);
        return matrix;
      };
      const auto root = powerUnitary(rotation(angle), .5);
      ASSERT_TRUE(root);
      EXPECT_TRUE(root->isApprox(rotation(angle / 2.)));
    }
  }
}

TEST(UnitaryPower, IsolatedPhaseBelowNegativeRealAxis) {
  const auto mixed = [](double theta, double idle) {
    const auto a = std::polar(.5, idle);
    const auto b = std::polar(.5, theta);
    return DynamicMatrix(Matrix2x2::fromElements(a + b, a - b, a - b, a + b));
  };
  const auto angle = -std::numbers::pi + 1.e-15;
  const auto root = powerUnitary(mixed(angle, .9), .5);
  ASSERT_TRUE(root);
  EXPECT_TRUE(root->isApprox(mixed(angle / 2., .45)));
  EXPECT_FALSE(powerUnitary(mixed(-std::numbers::pi, .9), .5));
}

TEST(UnitaryPower, UnresolvedRotationAxisAtBranchCut) {
  const auto angle = std::numbers::pi - 1.e-12;
  const auto c = std::cos(angle);
  const auto s = std::sin(angle);
  // Rounding the composed matrix can change the ratio of the two axes.
  const auto rotation =
      Matrix2x2::fromElements(c + .6i * s, .8i * s, .8i * s, c - .6i * s);
  EXPECT_FALSE(powerUnitary(DynamicMatrix(rotation), .5));
}

TEST(UnitaryPower, ControlledRotationWithIdlePhase) {
  const auto basis = Matrix2x2::fromElements(1, 1, 1, -1).embedInNqubit(2, 0);
  const auto rotation = [&](double theta, double idlePhase = 0.,
                            bool mix = true) {
    DynamicMatrix body(4);
    body(0, 0) = body(1, 1) = std::polar(1., idlePhase);
    body(2, 2) = body(3, 3) = std::cos(theta);
    body(2, 3) = body(3, 2) = 1i * std::sin(theta);
    return mix ? .5 * (basis * body * basis) : body;
  };
  const auto theta = std::numbers::pi - 1.e-12;
  const auto root = powerUnitary(rotation(theta), .5);
  ASSERT_TRUE(root);
  EXPECT_TRUE(root->isApprox(rotation(theta / 2.)));
  EXPECT_FALSE(powerUnitary(rotation(theta, .9), .5));

  const auto unmixed = powerUnitary(rotation(theta, .9, false), .5);
  ASSERT_TRUE(unmixed);
  EXPECT_TRUE(unmixed->isApprox(rotation(theta / 2., .45, false)));
}

} // namespace mlir::qco
