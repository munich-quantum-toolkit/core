/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#pragma once

#include <array>
#include <cassert>
#include <complex>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace mlir::qco {

/// Complex scalar type used for matrix entries.
using Complex = std::complex<double>;

/// Default absolute tolerance for matrix comparisons.
inline constexpr double MATRIX_TOLERANCE = 1e-14;

class DynamicMatrix;
template <size_t N> struct SmallMatrix;
using Matrix2x2 = SmallMatrix<2>;
using Matrix4x4 = SmallMatrix<4>;

/// Row-major matrix for a one- or two-qubit gate. Wire zero labels the high
/// bit.
template <size_t N> struct SmallMatrix {
  static_assert(N == 2 || N == 4);
  static constexpr size_t DIM = N;
  std::array<Complex, N * N> data{};

  /// Row-major coefficients. Accept complex brace initializers in every
  /// position.
  [[nodiscard]] static constexpr SmallMatrix
  fromElements(const Complex& m00, const Complex& m01, const Complex& m10,
               const Complex& m11)
    requires(N == 2)
  {
    return {{m00, m01, m10, m11}};
  }

  [[nodiscard]] static constexpr SmallMatrix
  fromElements(const Complex& m00, const Complex& m01, const Complex& m02,
               const Complex& m03, const Complex& m10, const Complex& m11,
               const Complex& m12, const Complex& m13, const Complex& m20,
               const Complex& m21, const Complex& m22, const Complex& m23,
               const Complex& m30, const Complex& m31, const Complex& m32,
               const Complex& m33)
    requires(N == 4)
  {
    return {{m00, m01, m02, m03, m10, m11, m12, m13, m20, m21, m22, m23, m30,
             m31, m32, m33}};
  }

  [[nodiscard]] static constexpr SmallMatrix identity() {
    SmallMatrix result;
    for (size_t i = 0; i < N; ++i) {
      result(i, i) = Complex{1., 0.};
    }
    return result;
  }

  [[nodiscard]] constexpr Complex& operator()(size_t row, size_t col) {
    assert(row < N && col < N && "matrix index out of bounds");
    return data[(row * N) + col];
  }

  [[nodiscard]] constexpr Complex operator()(size_t row, size_t col) const {
    assert(row < N && col < N && "matrix index out of bounds");
    return data[(row * N) + col];
  }

  [[nodiscard]] std::span<const Complex, N * N> entries() const noexcept {
    return data;
  }

  [[nodiscard]] SmallMatrix operator*(const SmallMatrix& rhs) const;
  void premultiplyBy(const SmallMatrix& lhs) { *this = lhs * *this; }

  [[nodiscard]] SmallMatrix operator*(const Complex& scalar) const {
    SmallMatrix result = *this;
    result *= scalar;
    return result;
  }

  SmallMatrix& operator*=(const Complex& scalar) {
    for (auto& entry : data) {
      entry *= scalar;
    }
    return *this;
  }

  [[nodiscard]] SmallMatrix adjoint() const;
  [[nodiscard]] SmallMatrix transpose() const;
  [[nodiscard]] Complex trace() const;
  [[nodiscard]] Complex determinant() const;

  /// Use an absolute tolerance on the complex modulus of each difference.
  [[nodiscard]] bool isIdentity(double tol = MATRIX_TOLERANCE) const;
  [[nodiscard]] bool isApprox(const SmallMatrix& other,
                              double tol = MATRIX_TOLERANCE) const;

  /// Copy the entries of @p src, leaving this matrix unchanged on a size
  /// mismatch.
  [[nodiscard]] bool assignFrom(const DynamicMatrix& src);

  [[nodiscard]] std::array<Complex, N> diagonal() const {
    std::array<Complex, N> result;
    for (size_t i = 0; i < N; ++i) {
      result[i] = (*this)(i, i);
    }
    return result;
  }

  [[nodiscard]] static constexpr SmallMatrix
  fromDiagonal(const std::array<Complex, N>& entries) {
    SmallMatrix result;
    for (size_t i = 0; i < N; ++i) {
      result(i, i) = entries[i];
    }
    return result;
  }

  /// Act on the given wire and as identity on the remaining wires.
  [[nodiscard]] DynamicMatrix embedInNqubit(size_t numQubits,
                                            size_t qubitIndex) const
    requires(N == 2);
  [[nodiscard]] Matrix4x4 embedInTwoQubit(size_t qubitIndex) const
    requires(N == 2);

  /// The high bit of the pair acts on @p q0Index and the low bit on @p q1Index.
  [[nodiscard]] DynamicMatrix embedInNqubit(size_t numQubits, size_t q0Index,
                                            size_t q1Index) const
    requires(N == 4);
  [[nodiscard]] SmallMatrix reorderForQubits(size_t q0Index,
                                             size_t q1Index) const
    requires(N == 4);

  /// Apply @p gate to one wire without materializing its tensor product.
  void premultiplyByEmbedded1Q(const Matrix2x2& gate, size_t qubitIndex)
    requires(N == 4);

  /// Kronecker product with @p lhs acting on the high bit.
  [[nodiscard]] static SmallMatrix kron(const Matrix2x2& lhs,
                                        const Matrix2x2& rhs)
    requires(N == 4);
};

/// Fixed-size matrices supported by the unitary operation interface.
template <typename T>
concept FixedMatrix = std::same_as<T, Matrix2x2> || std::same_as<T, Matrix4x4>;

/// Matrix types supported by the unitary operation interface.
template <typename T>
concept SupportedMatrix = FixedMatrix<T> || std::same_as<T, DynamicMatrix>;

/// Square matrix with runtime dimension.
///
/// Used when the Hilbert-space dimension depends on the operation, for example,
/// in controlled gates (`CtrlOp`) and inverses (`InvOp`). Entries are stored in
/// row-major order.
class DynamicMatrix {
public:
  /// Creates an empty 0x0 matrix.
  DynamicMatrix() = default;

  /// Creates a zero-initialized square matrix.
  ///
  /// @param dim Side length of the square matrix.
  explicit DynamicMatrix(int64_t dim);

  /// Copy a fixed-size matrix into dynamic storage.
  template <FixedMatrix Matrix> explicit DynamicMatrix(const Matrix& src) {
    assignFrom(src);
  }

  /// Returns a square identity matrix of the given dimension.
  ///
  /// @param dim Side length of the identity matrix.
  /// @return Identity matrix with ones on the diagonal.
  [[nodiscard]] static DynamicMatrix identity(int64_t dim);

  /// Returns the number of rows.
  ///
  /// @return Matrix dimension.
  [[nodiscard]] int64_t rows() const;

  /// Returns the number of columns.
  ///
  /// @return Matrix dimension.
  [[nodiscard]] int64_t cols() const;

  /// Mutable element access.
  ///
  /// @param row Row index in `[0, dim)`.
  /// @param col Column index in `[0, dim)`.
  /// @return Reference to the element at `(row, col)`.
  [[nodiscard]] Complex& operator()(int64_t row, int64_t col);

  /// Const element access.
  ///
  /// @param row Row index in `[0, dim)`.
  /// @param col Column index in `[0, dim)`.
  /// @return Copy of the element at `(row, col)`.
  [[nodiscard]] Complex operator()(int64_t row, int64_t col) const;

  /// Return the matrix entries in row-major order.
  [[nodiscard]] std::span<const Complex> entries() const noexcept;

  /// Copy a square block into the bottom-right corner of this matrix.
  ///
  /// The block must fit in this matrix.
  void setBottomRightCorner(const DynamicMatrix& block);

  /// Returns the conjugate transpose (adjoint) of this matrix.
  ///
  /// @return Adjoint matrix `A†`.
  [[nodiscard]] DynamicMatrix adjoint() const;

  /// Replace this matrix with a single entry, as for a global phase.
  void assignFrom(Complex scalar) {
    data_.assign(1, scalar);
    dim_ = 1;
  }

  /// Replace this matrix with a copy of a fixed-size matrix.
  template <FixedMatrix Matrix> void assignFrom(const Matrix& src) {
    const auto values = src.entries();
    data_.assign(values.begin(), values.end());
    dim_ = Matrix::DIM;
  }

  /// Check that dimensions match and each entry differs by at most @p tol.
  template <SupportedMatrix Matrix>
  [[nodiscard]] bool isApprox(const Matrix& other,
                              double tol = MATRIX_TOLERANCE) const {
    return isApproxEntries(other.entries(), tol);
  }

  /// Returns the trace of this matrix.
  ///
  /// @return Sum of diagonal entries.
  [[nodiscard]] Complex trace() const;

  /// Matrix product `*this * rhs`.
  ///
  /// @param rhs Right-hand factor.
  /// @return Product of the two matrices.
  [[nodiscard]] DynamicMatrix operator*(const DynamicMatrix& rhs) const;

  /// Premultiplies by a matrix: `*this = lhs * *this`.
  ///
  /// @param lhs Left-hand factor.
  void premultiplyBy(const DynamicMatrix& lhs);

  /// Premultiply by a row-major gate on distinct MSB-first wires.
  ///
  /// The last target varies fastest. All controls must be set.
  void premultiplyByEmbedded(std::span<const Complex> gate,
                             std::span<const uint16_t> targets,
                             std::span<const uint16_t> controls);

  /// Premultiplies by a single-qubit gate embedded on @p qubitIndex.
  ///
  /// Uses the same MSB-first wire convention as @ref Matrix2x2::embedInNqubit.
  ///
  /// @param gate Single-qubit unitary.
  /// @param numQubits Number of qubits in this matrix.
  /// @param qubitIndex Target wire index.
  void premultiplyByEmbedded1Q(const Matrix2x2& gate, size_t numQubits,
                               size_t qubitIndex);

  /// Premultiplies by a two-qubit gate embedded on @p q0Index and @p
  /// q1Index.
  ///
  /// Uses the same MSB-first wire convention as @ref Matrix4x4::embedInNqubit.
  ///
  /// @param gate Two-qubit unitary.
  /// @param numQubits Number of qubits in this matrix.
  /// @param q0Index First target wire index.
  /// @param q1Index Second target wire index.
  void premultiplyByEmbedded2Q(const Matrix4x4& gate, size_t numQubits,
                               size_t q0Index, size_t q1Index);

  /// Element-wise scaling by a complex scalar.
  ///
  /// @param scalar Factor applied to every matrix entry.
  /// @return Scaled copy of this matrix.
  [[nodiscard]] DynamicMatrix operator*(const Complex& scalar) const;

  /// Element-wise in-place scaling by a complex scalar.
  ///
  /// @param scalar Factor applied to every matrix entry.
  /// @return Reference to this matrix.
  DynamicMatrix& operator*=(const Complex& scalar);

  /// Checks whether this matrix is approximately the identity.
  ///
  /// @param tol Maximum allowed complex modulus of each off-diagonal entry and
  /// each diagonal deviation from one.
  /// @return True when the matrix is close to the identity.
  [[nodiscard]] bool isIdentity(double tol = MATRIX_TOLERANCE) const;

private:
  [[nodiscard]] bool isApproxEntries(std::span<const Complex> other,
                                     double tol) const;

  std::vector<Complex> data_;
  int64_t dim_ = 0;
};

/// Scale fixed and dynamic matrices from either side.
template <SupportedMatrix Matrix>
[[nodiscard]] Matrix operator*(const Complex& scalar, const Matrix& matrix) {
  return matrix * scalar;
}

/// Eigenvalues and eigenvectors of a real symmetric `4x4` matrix.
///
/// `eigenvalues` are sorted ascending and `eigenvectors` holds the
/// corresponding orthonormal eigenvectors as columns (column `j` is the
/// eigenvector for `eigenvalues[j]`).
struct SymmetricEigenDecomposition4x4 {
  /// Eigenvalues in ascending order.
  std::array<double, 4> eigenvalues{};
  /// Orthonormal eigenvectors as columns (column `j` matches `eigenvalues[j]`).
  Matrix4x4 eigenvectors{};
};

/// Compute the eigenpairs of a real symmetric 4x4 matrix in row-major order.
/// Only the lower triangle, including the diagonal, is read.
[[nodiscard]] SymmetricEigenDecomposition4x4
symmetricEigenDecomposition4x4(std::span<const double, 16> symmetric);

/// Compute a unitary matrix's principal power, preserving the global phase.
/// @pre The matrix is unitary.
/// @return No result for an empty matrix, non-finite exponent, failed
/// diagonalization or an unresolved phase at the principal branch cut.
[[nodiscard]] std::optional<DynamicMatrix> powerUnitary(DynamicMatrix matrix,
                                                        double exponent);

} // namespace mlir::qco
