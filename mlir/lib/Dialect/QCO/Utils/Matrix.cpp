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

#include "mqt/Dialect/MQT/Utils/GatePowering.h"

#include "mlir/Support/LLVM.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/Sequence.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/ErrorHandling.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <utility>

namespace mlir::qco {

/// Returns true if @p lhs and @p rhs differ by at most @p tol (complex
/// modulus).
[[nodiscard]] static bool entryIsApprox(const Complex& lhs, const Complex& rhs,
                                        const double tol) {
  return std::abs(lhs - rhs) <= tol;
}

/// Returns true if every entry pair differs by at most @p tol (complex
/// modulus).
[[nodiscard]] static bool entriesAreApprox(std::span<const Complex> lhs,
                                           std::span<const Complex> rhs,
                                           double tol) {
  return llvm::equal(lhs, rhs, [tol](const Complex& a, const Complex& b) {
    return entryIsApprox(a, b, tol);
  });
}

/// Writes the conjugate transpose of @p in into @p out (square, row-major).
static void adjointInto(ArrayRef<Complex> in, MutableArrayRef<Complex> out,
                        const size_t dim) {
  for (size_t row = 0; row < dim; ++row) {
    for (size_t col = 0; col < dim; ++col) {
      out[(row * dim) + col] = std::conj(in[(col * dim) + row]);
    }
  }
}

static bool assignFixed(const DynamicMatrix& src, std::span<Complex> dst) {
  const auto entries = src.entries();
  if (entries.size() != dst.size()) {
    return false;
  }
  llvm::copy(entries, dst.begin());
  return true;
}

/// Writes the row-major product `lhs * rhs` into @p out (2x2, fully unrolled).
static void multiply2x2(const ArrayRef<Complex> lhs,
                        const ArrayRef<Complex> rhs,
                        const MutableArrayRef<Complex> out) {
  assert(lhs.size() == Matrix2x2::K_SIZE_AT_COMPILE_TIME &&
         rhs.size() == Matrix2x2::K_SIZE_AT_COMPILE_TIME &&
         out.size() == Matrix2x2::K_SIZE_AT_COMPILE_TIME);
  out[0] = lhs[0] * rhs[0] + lhs[1] * rhs[2];
  out[1] = lhs[0] * rhs[1] + lhs[1] * rhs[3];
  out[2] = lhs[2] * rhs[0] + lhs[3] * rhs[2];
  out[3] = lhs[2] * rhs[1] + lhs[3] * rhs[3];
}

/// Writes the row-major product `lhs * rhs` into @p out (4x4, unrolled rows).
static void multiply4x4(const ArrayRef<Complex> lhs,
                        const ArrayRef<Complex> rhs,
                        const MutableArrayRef<Complex> out) {
  assert(lhs.size() == Matrix4x4::K_SIZE_AT_COMPILE_TIME &&
         rhs.size() == Matrix4x4::K_SIZE_AT_COMPILE_TIME &&
         out.size() == Matrix4x4::K_SIZE_AT_COMPILE_TIME);
  for (size_t row = 0; row < Matrix4x4::K_ROWS; ++row) {
    const size_t rowBase = row * Matrix4x4::K_COLS;
    const Complex& a0 = lhs[rowBase + 0];
    const Complex& a1 = lhs[rowBase + 1];
    const Complex& a2 = lhs[rowBase + 2];
    const Complex& a3 = lhs[rowBase + 3];
    out[rowBase + 0] = a0 * rhs[0] + a1 * rhs[4] + a2 * rhs[8] + a3 * rhs[12];
    out[rowBase + 1] = a0 * rhs[1] + a1 * rhs[5] + a2 * rhs[9] + a3 * rhs[13];
    out[rowBase + 2] = a0 * rhs[2] + a1 * rhs[6] + a2 * rhs[10] + a3 * rhs[14];
    out[rowBase + 3] = a0 * rhs[3] + a1 * rhs[7] + a2 * rhs[11] + a3 * rhs[15];
  }
}

/// Left-applies a 2x2 gate to a row pair (`out = gate * [a; b]`).
static void apply2x2LeftToRowPair(const ArrayRef<Complex> gate, Complex& a,
                                  Complex& b) {
  assert(gate.size() == Matrix2x2::K_SIZE_AT_COMPILE_TIME);
  const Complex newA = gate[0] * a + gate[1] * b;
  const Complex newB = gate[2] * a + gate[3] * b;
  a = newA;
  b = newB;
}

/// Wire zero is the most significant bit.
[[nodiscard]] static size_t qubitMask(size_t numQubits, size_t qubitIndex) {
  assert(qubitIndex < numQubits &&
         numQubits <= std::numeric_limits<size_t>::digits);
  return size_t{1} << (numQubits - 1 - qubitIndex);
}

[[nodiscard]] static std::array<size_t, Matrix4x4::K_ROWS>
twoQubitOffsets(size_t numQubits, size_t q0Index, size_t q1Index) {
  assert(q0Index != q1Index);
  const auto high = qubitMask(numQubits, q0Index);
  const auto low = qubitMask(numQubits, q1Index);
  return {0, low, high, high | low};
}

/// Apply a single-qubit gate to the row pairs that differ in its target bit.
static void applyEmbedded1Q(MutableArrayRef<Complex> data, size_t dim,
                            const Matrix2x2& gate, size_t numQubits,
                            size_t qubitIndex) {
  const size_t mask = qubitMask(numQubits, qubitIndex);
  const size_t step = mask << 1U;
  for (size_t chunk = 0; chunk < dim; chunk += step) {
    for (size_t inner = 0; inner < mask; ++inner) {
      const size_t base = chunk | inner;
      const size_t row1 = base | mask;
      for (size_t col = 0; col < dim; ++col) {
        const size_t idx0 = (base * dim) + col;
        const size_t idx1 = (row1 * dim) + col;
        apply2x2LeftToRowPair(gate.data, data[idx0], data[idx1]);
      }
    }
  }
}

/// Left-applies a 4x4 gate to a column 4-vector (`[a; b; c; d] = gate *
/// [a; b; c; d]`).
static void apply4x4LeftToColumn(const ArrayRef<Complex> gate, Complex& a,
                                 Complex& b, Complex& c, Complex& d) {
  assert(gate.size() == Matrix4x4::K_SIZE_AT_COMPILE_TIME);
  const Complex newA = gate[0] * a + gate[1] * b + gate[2] * c + gate[3] * d;
  const Complex newB = gate[4] * a + gate[5] * b + gate[6] * c + gate[7] * d;
  const Complex newC = gate[8] * a + gate[9] * b + gate[10] * c + gate[11] * d;
  const Complex newD =
      gate[12] * a + gate[13] * b + gate[14] * c + gate[15] * d;
  a = newA;
  b = newB;
  c = newC;
  d = newD;
}

/// Returns true if @p data is approximately the @p dim x @p dim identity
/// matrix.
[[nodiscard]] static bool
isIdentityEntries(ArrayRef<Complex> data, const size_t dim, const double tol) {
  assert(data.size() >= dim * dim);
  for (size_t row = 0; row < dim; ++row) {
    for (size_t col = 0; col < dim; ++col) {
      const Complex& entry = data[(row * dim) + col];
      if (row == col) {
        if (!entryIsApprox(entry, Complex{1.0, 0.0}, tol)) {
          return false;
        }
      } else if (std::abs(entry) > tol) {
        return false;
      }
    }
  }
  return true;
}

/// Returns @p dim as `size_t` after asserting it is non-negative and squarable.
[[nodiscard]] static size_t checkedDim(const int64_t dim) {
  assert(dim >= 0 && "DynamicMatrix dimension must be non-negative");
  const auto udim = static_cast<size_t>(dim);
  assert((udim == 0 || udim <= std::numeric_limits<size_t>::max() / udim) &&
         "DynamicMatrix dimension is too large to allocate storage");
  return udim;
}

/// Returns the flat row-major index for `(row, col)` after bounds checking.
[[nodiscard]] static size_t checkedFlatIndex(const size_t row, const size_t col,
                                             const size_t dim) {
  assert(row < dim && col < dim && "matrix index out of bounds");
  return (row * dim) + col;
}

[[nodiscard]] static int64_t
checkedFlatIndex(const int64_t row, const int64_t col, const int64_t dim) {
  assert(row >= 0 && col >= 0 && row < dim && col < dim &&
         "matrix index out of bounds");
  return (row * dim) + col;
}

[[nodiscard]] static size_t checkedStorageSize(const int64_t dim) {
  const auto udim = checkedDim(dim);
  return udim * udim;
}

/// Returns `2^numQubits` as `int64_t` after checking it fits.
[[nodiscard]] static int64_t checkedHilbertDim(const size_t numQubits) {
  assert(numQubits < std::numeric_limits<int64_t>::digits &&
         "Hilbert-space dimension must fit in int64_t");
  return static_cast<int64_t>(uint64_t{1} << numQubits);
}

/// For each assignment of the spectator wires, place one copy of the gate.
/// The last offset has all target bits set, so it also serves as the mask.
template <typename Matrix>
[[nodiscard]] static DynamicMatrix
embedGate(const Matrix& gate, const size_t numQubits,
          const std::array<size_t, Matrix::K_ROWS>& offsets) {
  const auto dim = checkedHilbertDim(numQubits);
  DynamicMatrix out(dim);
  for (size_t base = 0; base < checkedDim(dim); ++base) {
    if ((base & offsets.back()) != 0) {
      continue;
    }
    for (size_t row = 0; row < offsets.size(); ++row) {
      for (size_t col = 0; col < offsets.size(); ++col) {
        out(static_cast<int64_t>(base | offsets[row]),
            static_cast<int64_t>(base | offsets[col])) = gate(row, col);
      }
    }
  }
  return out;
}

Complex& Matrix2x2::operator()(const size_t row, const size_t col) {
  return data[checkedFlatIndex(row, col, K_COLS)];
}

Complex Matrix2x2::operator()(const size_t row, const size_t col) const {
  return data[checkedFlatIndex(row, col, K_COLS)];
}

Matrix2x2 Matrix2x2::operator*(const Matrix2x2& rhs) const {
  Matrix2x2 out{};
  multiply2x2(data, rhs.data, out.data);
  return out;
}

void Matrix2x2::premultiplyBy(const Matrix2x2& lhs) { *this = lhs * *this; }

Matrix2x2 Matrix2x2::operator*(const Complex& scalar) const {
  Matrix2x2 out = *this;
  out *= scalar;
  return out;
}

Matrix2x2& Matrix2x2::operator*=(const Complex& scalar) {
  for (Complex& entry : data) {
    entry *= scalar;
  }
  return *this;
}

Matrix2x2 Matrix2x2::adjoint() const {
  return fromElements(std::conj(data[0]), std::conj(data[2]),
                      std::conj(data[1]), std::conj(data[3]));
}

Matrix2x2 Matrix2x2::transpose() const {
  return fromElements(data[0], data[2], data[1], data[3]);
}

Complex Matrix2x2::trace() const { return data[0] + data[3]; }

Complex Matrix2x2::determinant() const {
  return data[0] * data[3] - data[1] * data[2];
}

bool Matrix2x2::isIdentity(const double tol) const {
  return isIdentityEntries(data, K_ROWS, tol);
}

bool Matrix2x2::isApprox(const Matrix2x2& other, const double tol) const {
  return entriesAreApprox(data, other.data, tol);
}

bool Matrix2x2::assignFrom(const DynamicMatrix& src) {
  return assignFixed(src, data);
}

DynamicMatrix Matrix2x2::embedInNqubit(const size_t numQubits,
                                       const size_t qubitIndex) const {
  if (numQubits == 2) {
    return DynamicMatrix(embedInTwoQubit(qubitIndex));
  }
  return embedGate(*this, numQubits, {0, qubitMask(numQubits, qubitIndex)});
}

Matrix4x4 Matrix2x2::embedInTwoQubit(const size_t qubitIndex) const {
  if (qubitIndex == 0) {
    return Matrix4x4::kron(*this, Matrix2x2::identity());
  }
  if (qubitIndex == 1) {
    return Matrix4x4::kron(Matrix2x2::identity(), *this);
  }
  llvm::reportFatalInternalError("Invalid qubit index for single-qubit embed");
}

Complex& Matrix4x4::operator()(const size_t row, const size_t col) {
  return data[checkedFlatIndex(row, col, K_COLS)];
}

Complex Matrix4x4::operator()(const size_t row, const size_t col) const {
  return data[checkedFlatIndex(row, col, K_COLS)];
}

Matrix4x4 Matrix4x4::operator*(const Matrix4x4& rhs) const {
  Matrix4x4 out{};
  multiply4x4(data, rhs.data, out.data);
  return out;
}

void Matrix4x4::premultiplyBy(const Matrix4x4& lhs) { *this = lhs * *this; }

void Matrix4x4::premultiplyByEmbedded1Q(const Matrix2x2& gate,
                                        const size_t qubitIndex) {
  if (qubitIndex >= 2) {
    llvm::reportFatalInternalError(
        "Invalid qubit index for single-qubit embed");
  }
  applyEmbedded1Q(data, K_ROWS, gate, 2, qubitIndex);
}

Matrix4x4 Matrix4x4::operator*(const Complex& scalar) const {
  Matrix4x4 out = *this;
  out *= scalar;
  return out;
}

Matrix4x4& Matrix4x4::operator*=(const Complex& scalar) {
  for (Complex& entry : data) {
    entry *= scalar;
  }
  return *this;
}

Matrix4x4 Matrix4x4::adjoint() const {
  Matrix4x4 out{};
  adjointInto(data, out.data, K_ROWS);
  return out;
}

Matrix4x4 Matrix4x4::transpose() const {
  return fromElements(data[0], data[4], data[8], data[12], data[1], data[5],
                      data[9], data[13], data[2], data[6], data[10], data[14],
                      data[3], data[7], data[11], data[15]);
}

Complex Matrix4x4::trace() const {
  return data[0] + data[5] + data[10] + data[15];
}

Complex Matrix4x4::determinant() const {
  auto det3 = [](const Complex& m00, const Complex& m01, const Complex& m02,
                 const Complex& m10, const Complex& m11, const Complex& m12,
                 const Complex& m20, const Complex& m21, const Complex& m22) {
    return m00 * (m11 * m22 - m12 * m21) - m01 * (m10 * m22 - m12 * m20) +
           m02 * (m10 * m21 - m11 * m20);
  };
  return data[0] * det3(data[5], data[6], data[7], data[9], data[10], data[11],
                        data[13], data[14], data[15]) -
         data[1] * det3(data[4], data[6], data[7], data[8], data[10], data[11],
                        data[12], data[14], data[15]) +
         data[2] * det3(data[4], data[5], data[7], data[8], data[9], data[11],
                        data[12], data[13], data[15]) -
         data[3] * det3(data[4], data[5], data[6], data[8], data[9], data[10],
                        data[12], data[13], data[14]);
}

bool Matrix4x4::isIdentity(const double tol) const {
  return isIdentityEntries(data, K_ROWS, tol);
}

std::array<Complex, Matrix4x4::K_ROWS> Matrix4x4::diagonal() const {
  return {data[0], data[5], data[10], data[15]};
}

Matrix4x4 Matrix4x4::kron(const Matrix2x2& lhs, const Matrix2x2& rhs) {
  const auto& a = lhs.data;
  const auto& b = rhs.data;
  return fromElements(a[0] * b[0], a[0] * b[1], a[1] * b[0], a[1] * b[1],
                      a[0] * b[2], a[0] * b[3], a[1] * b[2], a[1] * b[3],
                      a[2] * b[0], a[2] * b[1], a[3] * b[0], a[3] * b[1],
                      a[2] * b[2], a[2] * b[3], a[3] * b[2], a[3] * b[3]);
}

bool Matrix4x4::isApprox(const Matrix4x4& other, const double tol) const {
  return entriesAreApprox(data, other.data, tol);
}

bool Matrix4x4::assignFrom(const DynamicMatrix& src) {
  return assignFixed(src, data);
}

DynamicMatrix Matrix4x4::embedInNqubit(const size_t numQubits,
                                       const size_t q0Index,
                                       const size_t q1Index) const {
  if (numQubits == 2) {
    return DynamicMatrix(reorderForQubits(q0Index, q1Index));
  }
  return embedGate(*this, numQubits,
                   twoQubitOffsets(numQubits, q0Index, q1Index));
}

Matrix4x4 Matrix4x4::reorderForQubits(const size_t q0Index,
                                      const size_t q1Index) const {
  if (q0Index == 0 && q1Index == 1) {
    return *this;
  }
  if (q0Index == 1 && q1Index == 0) {
    // Conjugate by SWAP: out[i, j] = matrix[pi(i), pi(j)] with pi swapping |01⟩
    // and |10⟩ (basis indices 1 and 2).
    const auto& m = data;
    return fromElements(m[0], m[2], m[1], m[3], m[8], m[10], m[9], m[11], m[4],
                        m[6], m[5], m[7], m[12], m[14], m[13], m[15]);
  }
  llvm::reportFatalInternalError("Invalid qubit indices for two-qubit reorder");
}

// Eigensolver implementations (EISPACK-derived).
// Adapted from John Burkardt's MIT-licensed EISPACK C port (`tred2` / `tql2`):
// https://people.sc.fsu.edu/~jburkardt/c_src/eispack/eispack.c
// Original Fortran: https://netlib.org/eispack/tred2.f,
// https://netlib.org/eispack/tql2.f
// Specialized to `n = 4`; input is row-major, accumulator `z` is column-major.

/// EISPACK `tred2` for `n = 4` (column-major `z[row + col*n]`).
static void symmetricTred24(std::span<const double, 16> input,
                            std::array<double, 16>& z,
                            std::array<double, 4>& diag,
                            std::array<double, 4>& subdiag) {
  constexpr size_t n = 4;
  const auto zAt = [&z](const size_t row, const size_t col) -> double& {
    return z[row + (col * n)];
  };
  double h = 0.0;

  for (size_t col = 0; col < n; ++col) {
    for (size_t row = col; row < n; ++row) {
      zAt(row, col) = input[(row * n) + col];
    }
    diag[col] = input[((n - 1) * n) + col];
  }

  for (int i = static_cast<int>(n) - 1; i >= 1; --i) {
    const auto ui = static_cast<size_t>(i);
    const size_t l = ui - 1;
    h = 0.0;
    double scale = 0.0;
    for (size_t k = 0; k <= l; ++k) {
      scale += std::abs(diag[k]);
    }
    if (scale == 0.0) {
      subdiag[ui] = diag[l];
      for (size_t j = 0; j <= l; ++j) {
        diag[j] = zAt(l, j);
        zAt(ui, j) = 0.0;
        zAt(j, ui) = 0.0;
      }
      diag[ui] = 0.0;
      continue;
    }
    for (size_t k = 0; k <= l; ++k) {
      diag[k] /= scale;
    }
    for (size_t k = 0; k <= l; ++k) {
      h += diag[k] * diag[k];
    }
    const double f = diag[l];
    const double g = -std::sqrt(h) * std::copysign(1.0, f);
    subdiag[ui] = scale * g;
    h -= f * g;
    diag[l] = f - g;

    for (size_t k = 0; k <= l; ++k) {
      subdiag[k] = 0.0;
    }
    for (size_t j = 0; j <= l; ++j) {
      const double fj = diag[j];
      zAt(j, ui) = fj;
      double gj = subdiag[j] + (zAt(j, j) * fj);
      for (size_t k = j + 1; k <= l; ++k) {
        gj += zAt(k, j) * diag[k];
        subdiag[k] += zAt(k, j) * fj;
      }
      subdiag[j] = gj;
    }
    double ff = 0.0;
    for (size_t k = 0; k <= l; ++k) {
      subdiag[k] /= h;
      ff += subdiag[k] * diag[k];
    }
    const double hh = 0.5 * ff / h;
    for (size_t k = 0; k <= l; ++k) {
      subdiag[k] -= hh * diag[k];
    }
    for (size_t j = 0; j <= l; ++j) {
      const double fj = diag[j];
      const double gj = subdiag[j];
      for (size_t k = j; k <= l; ++k) {
        zAt(k, j) -= (fj * subdiag[k]) + (gj * diag[k]);
      }
      diag[j] = zAt(l, j);
      zAt(ui, j) = 0.0;
    }
    diag[ui] = h;
  }

  for (size_t i = 1; i < n; ++i) {
    const size_t l = i - 1;
    zAt(n - 1, l) = zAt(l, l);
    zAt(l, l) = 1.0;
    h = diag[i];
    if (h != 0.0) {
      for (size_t k = 0; k <= l; ++k) {
        diag[k] = zAt(k, i) / h;
      }
      for (size_t j = 0; j <= l; ++j) {
        double g = 0.0;
        for (size_t k = 0; k <= l; ++k) {
          g += zAt(k, i) * zAt(k, j);
        }
        for (size_t k = 0; k <= l; ++k) {
          zAt(k, j) -= g * diag[k];
        }
      }
    }
    for (size_t k = 0; k <= l; ++k) {
      zAt(k, i) = 0.0;
    }
  }

  for (size_t j = 0; j < n; ++j) {
    diag[j] = zAt(n - 1, j);
  }
  for (size_t j = 0; j < n - 1; ++j) {
    zAt(n - 1, j) = 0.0;
  }
  zAt(n - 1, n - 1) = 1.0;
  subdiag[0] = 0.0;
}

/// EISPACK `tql2` for `n = 4` (column-major `z[row + col*n]`).
static void symmetricTql24(std::array<double, 4>& diag,
                           std::array<double, 4>& subdiag,
                           std::array<double, 16>& z) {
  constexpr size_t n = 4;
  const auto zAt = [&z](const size_t row, const size_t col) -> double& {
    return z[row + (col * n)];
  };

  for (size_t i = 1; i < n; ++i) {
    subdiag[i - 1] = subdiag[i];
  }
  double f = 0.0;
  double tst1 = 0.0;
  subdiag[n - 1] = 0.0;

  for (size_t l = 0; l < n; ++l) {
    int j = 0;
    const double h = std::abs(diag[l]) + std::abs(subdiag[l]);
    tst1 = std::max(tst1, h);

    size_t m = l;
    for (; m < n; ++m) {
      const double tst2 = tst1 + std::abs(subdiag[m]);
      if (tst2 == tst1) {
        break;
      }
    }

    if (m != l) {
      while (true) {
        if (j == 30) {
          llvm::reportFatalInternalError("symmetricTql2_4: failed to converge");
        }
        ++j;

        const size_t l1 = l + 1;
        const size_t l2 = l1 + 1;
        const double g = diag[l];
        const double p = (diag[l1] - g) / (2.0 * subdiag[l]);
        const double r = std::hypot(p, 1.0);
        diag[l] = subdiag[l] / (p + std::copysign(std::abs(r), p));
        diag[l1] = subdiag[l] * (p + std::copysign(std::abs(r), p));
        const double dl1 = diag[l1];
        const double hh = g - diag[l];
        for (size_t i = l2; i < n; ++i) {
          diag[i] -= hh;
        }
        f += hh;

        double pv = diag[m];
        double c = 1.0;
        double c2 = c;
        const double el1 = subdiag[l1];
        double s = 0.0;
        double c3 = 1.0;
        double s2 = 0.0;
        const size_t mml = m - l;
        for (size_t ii = 1; ii <= mml; ++ii) {
          c3 = c2;
          c2 = c;
          s2 = s;
          const size_t i = m - ii;
          const double gi = c * subdiag[i];
          const double hi = c * pv;
          const double ri = std::hypot(pv, subdiag[i]);
          subdiag[i + 1] = s * ri;
          s = subdiag[i] / ri;
          c = pv / ri;
          pv = (c * diag[i]) - (s * gi);
          diag[i + 1] = hi + (s * ((c * gi) + (s * diag[i])));
          for (size_t k = 0; k < n; ++k) {
            const double zkI1 = zAt(k, i + 1);
            zAt(k, i + 1) = (s * zAt(k, i)) + (c * zkI1);
            zAt(k, i) = (c * zAt(k, i)) - (s * zkI1);
          }
        }
        pv = -s * s2 * c3 * el1 * subdiag[l] / dl1;
        subdiag[l] = s * pv;
        diag[l] = c * pv;
        const double tst2 = tst1 + std::abs(subdiag[l]);
        if (tst2 > tst1) {
          continue;
        }
        break;
      }
    }
    diag[l] += f;
  }

  for (size_t ii = 1; ii < n; ++ii) {
    const size_t i = ii - 1;
    size_t k = i;
    double p = diag[i];
    for (size_t j = ii; j < n; ++j) {
      if (diag[j] < p) {
        k = j;
        p = diag[j];
      }
    }
    if (k == i) {
      continue;
    }
    diag[k] = diag[i];
    diag[i] = p;
    for (size_t j = 0; j < n; ++j) {
      const double tmp = zAt(j, i);
      zAt(j, i) = zAt(j, k);
      zAt(j, k) = tmp;
    }
  }
}

/// Computes the eigendecomposition of a real symmetric `4x4` matrix.
///
/// Uses Householder tridiagonalization (EISPACK `tred2`) followed by implicit
/// QL iteration (`tql2`) on the tridiagonal form. Adapted from John Burkardt's
/// MIT-licensed EISPACK C port (`tred2`, `tql2`):
/// https://people.sc.fsu.edu/~jburkardt/c_src/eispack/eispack.c
/// Original Fortran: https://netlib.org/eispack/tred2.f,
/// https://netlib.org/eispack/tql2.f
///
/// @pre @p symmetric has length `16` and forms a real symmetric matrix in
/// row-major order: `symmetric[(i * 4) + j] == symmetric[(j * 4) + i]` for all
/// `i, j`. Only the lower triangle (including the diagonal) is read, but
/// supplying a non-symmetric matrix yields undefined numerical results.
///
/// @param symmetric Row-major real symmetric `4x4` matrix (`16` entries).
/// @return Ascending eigenvalues and matching eigenvectors (as columns).
SymmetricEigenDecomposition4x4
symmetricEigenDecomposition4x4(std::span<const double, 16> symmetric) {
  constexpr size_t n = 4;

  SymmetricEigenDecomposition4x4 result;
  std::array<double, 16> z{};
  std::array<double, 4> subdiag{};
  symmetricTred24(symmetric, z, result.eigenvalues, subdiag);
  symmetricTql24(result.eigenvalues, subdiag, z);

  for (size_t col = 0; col < n; ++col) {
    for (size_t row = 0; row < n; ++row) {
      result.eigenvectors(row, col) = z[row + (col * n)];
    }
  }
  return result;
}

Complex& Matrix8x8::operator()(size_t row, size_t col) {
  return data[checkedFlatIndex(row, col, K_COLS)];
}

Complex Matrix8x8::operator()(size_t row, size_t col) const {
  return data[checkedFlatIndex(row, col, K_COLS)];
}

Matrix8x8 Matrix8x8::adjoint() const {
  Matrix8x8 out;
  adjointInto(data, out.data, K_ROWS);
  return out;
}

bool Matrix8x8::isApprox(const Matrix8x8& other, double tol) const {
  return entriesAreApprox(data, other.data, tol);
}

bool Matrix8x8::assignFrom(const DynamicMatrix& src) {
  return assignFixed(src, data);
}

DynamicMatrix::DynamicMatrix(const int64_t dim)
    : data_(checkedStorageSize(dim)), dim_(dim) {}

int64_t DynamicMatrix::rows() const {
  // Moving the entries leaves the source empty.
  return data_.empty() ? 0 : dim_;
}

int64_t DynamicMatrix::cols() const { return rows(); }

DynamicMatrix DynamicMatrix::identity(const int64_t dim) {
  DynamicMatrix matrix(dim);
  const auto udim = checkedDim(dim);
  for (size_t i = 0; i < udim; ++i) {
    matrix.data_[(i * udim) + i] = 1.0;
  }
  return matrix;
}

Complex& DynamicMatrix::operator()(const int64_t row, const int64_t col) {
  return data_[static_cast<size_t>(checkedFlatIndex(row, col, rows()))];
}

Complex DynamicMatrix::operator()(const int64_t row, const int64_t col) const {
  return data_[static_cast<size_t>(checkedFlatIndex(row, col, rows()))];
}

std::span<const Complex> DynamicMatrix::entries() const noexcept {
  return data_;
}

void DynamicMatrix::setBottomRightCorner(const DynamicMatrix& block) {
  const auto dim = checkedDim(rows());
  const auto size = checkedDim(block.rows());
  assert(size <= dim &&
         "block must fit in the bottom-right corner of the matrix");
  assert(data_.size() == dim * dim && block.data_.size() == size * size);
  const auto offset = dim - size;
  for (size_t row = 0; row < size; ++row) {
    for (size_t col = 0; col < size; ++col) {
      data_[(offset + row) * dim + offset + col] =
          block.data_[row * size + col];
    }
  }
}

DynamicMatrix DynamicMatrix::adjoint() const {
  DynamicMatrix out(rows());
  adjointInto(data_, out.data_, checkedDim(rows()));
  return out;
}

bool DynamicMatrix::isApproxEntries(std::span<const Complex> other,
                                    double tol) const {
  return entriesAreApprox(data_, other, tol);
}

Complex DynamicMatrix::trace() const {
  Complex sum{0.0, 0.0};
  const auto udim = checkedDim(rows());
  const ArrayRef<Complex> storage = data_;
  for (size_t i = 0; i < udim; ++i) {
    sum += storage[(i * udim) + i];
  }
  return sum;
}

DynamicMatrix DynamicMatrix::operator*(const DynamicMatrix& rhs) const {
  assert(rows() == rhs.rows() &&
         "DynamicMatrix multiply requires matching dimensions");
  DynamicMatrix out(rows());
  if (std::cmp_equal(rows(), Matrix2x2::K_ROWS)) {
    multiply2x2(data_, rhs.data_, out.data_);
    return out;
  }
  if (std::cmp_equal(rows(), Matrix4x4::K_ROWS)) {
    multiply4x4(data_, rhs.data_, out.data_);
    return out;
  }

  const auto udim = checkedDim(rows());
  for (size_t row = 0; row < udim; ++row) {
    for (size_t col = 0; col < udim; ++col) {
      Complex sum{0.0, 0.0};
      for (size_t k = 0; k < udim; ++k) {
        sum += data_[(row * udim) + k] * rhs.data_[(k * udim) + col];
      }
      out.data_[(row * udim) + col] = sum;
    }
  }
  return out;
}

void DynamicMatrix::premultiplyBy(const DynamicMatrix& lhs) {
  *this = lhs * *this;
}

void DynamicMatrix::premultiplyByEmbedded1Q(const Matrix2x2& gate,
                                            const size_t numQubits,
                                            const size_t qubitIndex) {
  assert(rows() == checkedHilbertDim(numQubits) &&
         "Matrix dimension must match numQubits");
  applyEmbedded1Q(data_, checkedDim(rows()), gate, numQubits, qubitIndex);
}

void DynamicMatrix::premultiplyByEmbedded2Q(const Matrix4x4& gate,
                                            const size_t numQubits,
                                            const size_t q0Index,
                                            const size_t q1Index) {
  assert(rows() == checkedHilbertDim(numQubits) &&
         "Matrix dimension must match numQubits");
  const auto udim = checkedDim(rows());
  const auto offsets = twoQubitOffsets(numQubits, q0Index, q1Index);
  for (size_t base = 0; base < udim; ++base) {
    if ((base & offsets.back()) != 0) {
      continue;
    }
    for (size_t col = 0; col < udim; ++col) {
      apply4x4LeftToColumn(gate.data, data_[(base * udim) + col],
                           data_[((base | offsets[1]) * udim) + col],
                           data_[((base | offsets[2]) * udim) + col],
                           data_[((base | offsets[3]) * udim) + col]);
    }
  }
}

DynamicMatrix DynamicMatrix::operator*(const Complex& scalar) const {
  DynamicMatrix out(rows());
  for (size_t i = 0; i < data_.size(); ++i) {
    out.data_[i] = data_[i] * scalar;
  }
  return out;
}

DynamicMatrix& DynamicMatrix::operator*=(const Complex& scalar) {
  for (Complex& entry : data_) {
    entry *= scalar;
  }
  return *this;
}

bool DynamicMatrix::isIdentity(const double tol) const {
  return isIdentityEntries(data_, checkedDim(rows()), tol);
}

Matrix2x2 operator*(const Complex& scalar, const Matrix2x2& matrix) {
  return matrix * scalar;
}

Matrix4x4 operator*(const Complex& scalar, const Matrix4x4& matrix) {
  return matrix * scalar;
}

DynamicMatrix operator*(const Complex& scalar, const DynamicMatrix& matrix) {
  return matrix * scalar;
}

/// Choose the eigenvalue of the trailing 2x2 block closest to its last entry.
static Complex wilkinsonShift(const DynamicMatrix& a, const int64_t end) {
  const auto d = a(end, end);
  const auto h = .5 * (a(end - 1, end - 1) - d);
  const auto bc = a(end - 1, end) * a(end, end - 1);
  const auto delta = std::sqrt(h * h + bc);
  const auto denominator =
      std::norm(h + delta) >= std::norm(h - delta) ? h + delta : h - delta;
  return denominator == 0. ? d : d - bc / denominator;
}

/// Reduce a normal matrix to diagonal Schur form, accumulating the basis
/// change in rows. Repeated eigenvalues need no back substitution.
static bool diagonalize(DynamicMatrix& a, DynamicMatrix& vectors,
                        const double tolerance) {
  const auto n = a.rows();
  // Apply G A G† and G V, with G chosen to eliminate y in (x,y).
  const auto rotate = [&](int64_t i, Complex x, Complex y, int64_t first,
                          int64_t last, int64_t lastRow) {
    if (y == 0.) {
      return;
    }
    const auto ax = std::abs(x);
    const auto length = std::hypot(ax, std::abs(y));
    const auto cosine = ax / length;
    const auto sine = (ax == 0. ? 1. : std::conj(x) / ax) * (y / length);
    const auto apply = [cosine](Complex& u, Complex& v, Complex s) {
      const auto old = u;
      u = cosine * old + std::conj(s) * v;
      v = cosine * v - s * old;
    };
    for (int64_t k = first; k <= last; ++k) {
      apply(a(i, k), a(i + 1, k), sine);
    }
    for (int64_t k = 0; k <= lastRow; ++k) {
      apply(a(k, i), a(k, i + 1), std::conj(sine));
    }
    for (int64_t k = 0; k < n; ++k) {
      apply(vectors(i, k), vectors(i + 1, k), sine);
    }
  };

  // Upper Hessenberg form permits an implicit QR step with adjacent rotations.
  for (int64_t j = 0; j + 2 < n; ++j) {
    for (int64_t i = n - 2; i > j; --i) {
      rotate(i, a(i, j), a(i + 1, j), j, n - 1, n - 1);
      a(i + 1, j) = 0.;
    }
  }
  const auto active = [&](int64_t i) {
    return std::abs(a(i, i - 1)) > tolerance;
  };
  for (int64_t end = n - 1; end > 0; --end) {
    for (int step = 0; active(end); ++step) {
      if (step == 48) {
        return false;
      }
      int64_t start = end - 1;
      while (start > 0 && active(start)) {
        --start;
      }
      auto shift = wilkinsonShift(a, end);
      // Break cycles, e.g. a cyclic permutation with a constant diagonal.
      if (shift == 1. || step % 12 == 11) {
        shift = a(end, end) + std::abs(a(end, end - 1));
      }
      for (int64_t i = start; i < end; ++i) {
        const auto x = i == start ? a(i, i) - shift : a(i, i - 1);
        const auto y = i == start ? a(i + 1, i) : a(i + 1, i - 1);
        rotate(i, x, y, i == start ? i : i - 1, end, std::min(i + 2, end));
        if (i != start) {
          a(i + 1, i - 1) = 0.;
        }
      }
    }
  }
  return true;
}

/// Recover the side of the branch cut for an isolated eigenvalue from the
/// original unitary. Row i of the accumulated basis is the adjoint eigenvector.
static double rayleighImaginaryPart(const DynamicMatrix& unitary,
                                    const DynamicMatrix& vectors,
                                    const int64_t i) {
  double imaginary = 0.;
  for (int64_t j = 0; j < unitary.rows(); ++j) {
    Complex product{};
    for (int64_t k = 0; k < unitary.rows(); ++k) {
      product += unitary(j, k) * std::conj(vectors(i, k));
    }
    imaginary += std::imag(vectors(i, j) * product);
  }
  return imaginary;
}

std::optional<DynamicMatrix> powerUnitary(DynamicMatrix matrix,
                                          double exponent) {
  const auto n = matrix.rows();
  if (n == 0 || !std::isfinite(exponent)) {
    return std::nullopt;
  }
  if (exponent == 0.) {
    return DynamicMatrix::identity(n);
  }
  if (exponent == 1.) {
    return matrix;
  }
  if (exponent == -1.) {
    return matrix.adjoint();
  }
  if (exponent == 2.) {
    return matrix * matrix;
  }

  constexpr auto eps = std::numeric_limits<double>::epsilon();
  const bool fractional = !mqt::isIntegerExponent(exponent);
  const auto original = fractional ? matrix : DynamicMatrix{};
  // A phase on an uncoupled basis state must not set the scale of a rotation.
  SmallVector<int64_t> isolated;
  const auto restorePhases =
      [&](DynamicMatrix result) -> std::optional<DynamicMatrix> {
    for (const auto i : isolated) {
      const auto phase = std::pow(original(i, i) + 0., exponent);
      if (!std::isfinite(phase.real()) || !std::isfinite(phase.imag())) {
        return std::nullopt;
      }
      result(i, i) = phase;
    }
    return result;
  };
  if (fractional) {
    for (int64_t i = 0; i < n; ++i) {
      if (llvm::all_of(llvm::seq<int64_t>(0, n), [&](int64_t j) {
            return i == j || (matrix(i, j) == 0. && matrix(j, i) == 0.);
          })) {
        isolated.push_back(i);
        matrix(i, i) = 1.;
      }
    }
    if (isolated.size() == static_cast<size_t>(n)) {
      return restorePhases(std::move(matrix));
    }
  }

  // Shift -1 to zero so small phases on either side of the cut survive QR.
  double skewNorm = 0.;
  bool commonScale = true;
  double magnitude = 0.;
  bool real = true;
  for (int64_t i = 0; i < n; ++i) {
    matrix(i, i) += 1.;
    for (int64_t j = 0; j < n; ++j) {
      real &= matrix(i, j).imag() == 0.;
      const auto skew = matrix(i, j) - std::conj(matrix(j, i));
      skewNorm += std::norm(skew);
      for (const auto part : {std::abs(skew.real()), std::abs(skew.imag())}) {
        if (part != 0.) {
          commonScale &= magnitude == 0. || magnitude == part;
          magnitude = part;
        }
      }
    }
  }
  skewNorm = .5 * std::sqrt(skewNorm);
  const bool hermitian = skewNorm == 0.;
  // A Pauli rotation has one signed scale in its skew-Hermitian part.
  // Amplifying independently rounded components can change the rotation axis.
  const auto scale =
      commonScale && skewNorm > 2. * eps && skewNorm < 1. ? skewNorm : 1.;
  if (scale < 1.) {
    for (int64_t i = 0; i < n; ++i) {
      for (int64_t j = i; j < n; ++j) {
        const auto a = matrix(i, j);
        const auto b = std::conj(matrix(j, i));
        const auto h = .5 * (a + b);
        const auto k = .5 * (a - b) / scale;
        matrix(i, j) = h + k;
        matrix(j, i) = std::conj(h - k);
      }
    }
  }
  constexpr double tolerance = 8. * eps;
  auto vectors = DynamicMatrix::identity(n);
  if (!diagonalize(matrix, vectors, tolerance)) {
    return std::nullopt;
  }

  std::optional<double> nearCut;
  const auto adjoint = vectors.adjoint();
  for (int64_t i = 0; i < n; ++i) {
    const auto x = matrix(i, i).real() - 1.;
    auto y = matrix(i, i).imag();
    if (x < 0.) {
      // Opposite sides of the cut give different principal roots even
      // when both roots square back to the original matrix.
      if (fractional && !hermitian && std::abs(y) * 1.e-10 <= tolerance) {
        if (skewNorm <= 2. * eps ||
            (nearCut &&
             (std::signbit(*nearCut) != std::signbit(y) ||
              std::min(std::abs(*nearCut), std::abs(y)) <= tolerance))) {
          return std::nullopt;
        }
        nearCut = y;
        if (!real && std::abs(y) <= tolerance) {
          y = rayleighImaginaryPart(original, vectors, i) / scale;
          if (std::abs(y) <= 2. * eps) {
            return std::nullopt;
          }
        }
      }
      if (hermitian || (real && std::abs(y) <= tolerance)) {
        y = 0.;
      }
    }
    // Verification observes small deviations from unitarity after powering.
    const auto factor = std::pow(Complex(x, y * scale + 0.), exponent);
    if (!std::isfinite(factor.real()) || !std::isfinite(factor.imag())) {
      return std::nullopt;
    }
    for (int64_t j = 0; j < n; ++j) {
      if (i != j && std::abs(matrix(i, j)) > 1.e-11) {
        return std::nullopt;
      }
      vectors(i, j) *= factor;
    }
  }
  return restorePhases(adjoint * vectors);
}

} // namespace mlir::qco
