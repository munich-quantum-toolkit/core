/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "mqt/Dialect/MQT/Utils/DenseUnitary.h"

#include "mlir/IR/BuiltinAttributeInterfaces.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SmallVector.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>

namespace mlir::mqt {

LogicalResult verifyDenseUnitaryMatrix(Operation* operation,
                                       ElementsAttr matrixAttr,
                                       ValueRange qubits) {
  const auto numQubits = qubits.size();
  if (numQubits == 0U) {
    return operation->emitOpError("requires at least one qubit");
  }
  if (numQubits > MAX_DENSE_UNITARY_QUBITS) {
    return operation->emitOpError()
           << "supports at most " << MAX_DENSE_UNITARY_QUBITS << " qubits";
  }
  llvm::SmallDenseSet<Value, 8> uniqueQubits;
  for (auto qubit : qubits) {
    if (!uniqueQubits.insert(qubit).second) {
      return operation->emitOpError("duplicate qubit operand");
    }
  }
  auto matrix = dyn_cast<DenseElementsAttr>(matrixAttr);
  if (!matrix) {
    return operation->emitOpError("matrix must use dense element storage");
  }
  auto type = dyn_cast<RankedTensorType>(matrix.getType());
  if (!type || type.getRank() != 2 ||
      type.getShape()[0] != type.getShape()[1]) {
    return operation->emitOpError("matrix must be a square rank-two tensor");
  }
  auto complexType = dyn_cast<ComplexType>(type.getElementType());
  if (!complexType || !complexType.getElementType().isF64()) {
    return operation->emitOpError(
        "matrix elements must have type complex<f64>");
  }
  const auto expectedDimension = static_cast<int64_t>(uint64_t{1} << numQubits);
  if (type.getShape()[0] != expectedDimension) {
    return operation->emitOpError()
           << "matrix dimension must be 2^n = " << expectedDimension << " for "
           << numQubits << " qubits";
  }

  // Keep one- and two-qubit matrices inline.
  llvm::SmallVector<std::complex<double>, 16> values;
  values.reserve(static_cast<size_t>(matrix.size()));
  for (const auto value : matrix.getValues<std::complex<double>>()) {
    if (!std::isfinite(value.real()) || !std::isfinite(value.imag())) {
      return operation->emitOpError("matrix entries must be finite");
    }
    values.push_back(value);
  }

  if (failed(
          checkDenseUnitary(values, static_cast<size_t>(expectedDimension)))) {
    return operation->emitOpError()
           << "matrix must be unitary within absolute tolerance "
           << DENSE_UNITARY_TOLERANCE;
  }
  return success();
}

FailureOr<double> checkDenseUnitary(llvm::ArrayRef<std::complex<double>> values,
                                    size_t dimension) {
  if (dimension == 0 || values.size() / dimension != dimension ||
      values.size() % dimension != 0) {
    return failure();
  }
  // The Gram defect is Hermitian. Its maximum absolute row sum bounds
  // its spectral norm, and each off-diagonal entry contributes to two rows.
  SmallVector<double, 4> rowSums(dimension, 0.);
  for (size_t lhsColumn = 0; lhsColumn < dimension; ++lhsColumn) {
    for (size_t rhsColumn = lhsColumn; rhsColumn < dimension; ++rhsColumn) {
      std::complex<double> innerProduct{};
      for (size_t row = 0; row < dimension; ++row) {
        const auto lhs = values[(row * dimension) + lhsColumn];
        const auto rhs = values[(row * dimension) + rhsColumn];
        innerProduct += std::conj(lhs) * rhs;
      }
      const std::complex<double> expected = lhsColumn == rhsColumn ? 1.0 : 0.0;
      const auto deviation = std::abs(innerProduct - expected);
      if (!std::isfinite(deviation) || deviation > DENSE_UNITARY_TOLERANCE) {
        return failure();
      }
      rowSums[lhsColumn] += deviation;
      if (lhsColumn != rhsColumn) {
        rowSums[rhsColumn] += deviation;
      }
    }
  }
  return std::ranges::max(rowSums);
}

bool isExactIdentityMatrix(ElementsAttr matrixAttr) {
  auto matrix = dyn_cast<DenseElementsAttr>(matrixAttr);
  if (!matrix) {
    return false;
  }
  auto type = dyn_cast<RankedTensorType>(matrix.getType());
  if (!type || type.getRank() != 2 ||
      type.getShape()[0] != type.getShape()[1] || type.getShape()[0] <= 0) {
    return false;
  }
  auto complexType = dyn_cast<ComplexType>(type.getElementType());
  if (!complexType || !complexType.getElementType().isF64()) {
    return false;
  }
  const auto dimension = static_cast<size_t>(type.getShape()[0]);
  size_t index = 0U;
  for (const auto value : matrix.getValues<std::complex<double>>()) {
    const auto row = index / dimension;
    const auto column = index % dimension;
    const std::complex<double> expected = row == column ? 1.0 : 0.0;
    if (value != expected) {
      return false;
    }
    ++index;
  }
  return true;
}

} // namespace mlir::mqt
