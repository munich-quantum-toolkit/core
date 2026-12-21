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

#include "dd/DDDefinitions.hpp"
#include "dd/Package.hpp"
#include "dd/Package_fwd.hpp"
#include "mqt/Dialect/QCO/Utils/DDFunctionality.h"
#include "mqt/Dialect/QCO/Utils/VerificationTypes.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/Value.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/Error.h"

#include <complex>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <utility>
#include <variant>
#include <vector>

namespace dd {
class WorkerBudget;
} // namespace dd

namespace mlir::qco {

/// Shared worker slots for DD sampling and verification.
dd::WorkerBudget& workerBudget();

/// A gate with concrete parameters and compact wire indices.
///
/// A standard gate carries its builder and resolved parameters. Other gates
/// carry a row-major matrix in operand order. A scalar denotes global phase.
/// Control indices refer to positive controls. All ranges are borrowed until
/// the callback returns.
struct DDGate {
  using Builder = llvm::Expected<dd::MatrixDD> (*)(dd::Package&,
                                                   ArrayRef<double>,
                                                   ArrayRef<dd::Qubit>,
                                                   ArrayRef<dd::Qubit>);
  Builder build = nullptr;
  ArrayRef<double> parameters;
  ArrayRef<std::complex<double>> matrix;
  ArrayRef<dd::Qubit> targets;
  ArrayRef<dd::Qubit> controls;

  /// Build the gate on its current wires, without registering a root.
  [[nodiscard]] llvm::Expected<dd::MatrixDD> getDD(dd::Package& package) const;
};

/// MLIR origin of a compact wire, including its position in a QTensor.
struct DDWireRoot {
  Value source;
  size_t elementIndex;
};

/// Program qubits in a concrete DD gate visit.
///
/// Both maps are permutations from program positions to compact wire indices.
/// The first `numInputs` positions hold program qubits. The rest hold ancillas.
/// A coherent comparison initializes each ancilla to zero and verifies that
/// it returns to zero.
/// Indices at or above the root count denote identity wires with no gates.
/// For program qubit `i`, use `inputWires[i]` before the gates and
/// `outputWires[i]` afterward.
struct DDWireLayout {
  size_t numInputs = 0;
  std::vector<dd::Qubit> inputWires;
  std::vector<dd::Qubit> outputWires;
};

/// A returned Boolean or register element with a concrete terminal source.
struct DDReadoutBit {
  size_t resultIndex;
  size_t bitIndex;
  /// Absent for a scalar, empty for an unnamed register.
  std::optional<StringRef> name;
  dd::SamplingOutput source;

  [[nodiscard]] const dd::Qubit* wire() const {
    return std::get_if<dd::Qubit>(&source);
  }
};

using ReadoutSelection = ArrayRef<std::pair<size_t, size_t>>;
using ReadoutVisitor = function_ref<LogicalResult(Operation&, int64_t)>;

/// Resolve terminal measurements and register writes during a symbolic walk.
LogicalResult resolveReadout(func::FuncOp func,
                             SmallVectorImpl<DDReadoutBit>& outputs,
                             ReadoutSelection observed,
                             function_ref<LogicalResult(ReadoutVisitor)> walk);

/// Resolve all wire origins before visiting the gates of one execution.
struct GateWalk {
  function_ref<LogicalResult(DDGate)> visit;
  const VerificationLimits& options;
  function_ref<LogicalResult(ArrayRef<DDWireRoot>)> initialize;
  /// An empty selection observes all returned bits.
  ReadoutSelection observed;
  /// Opt into terminal readout and receive the returned classical bits.
  SmallVectorImpl<DDReadoutBit>* readout;
  size_t steps = 0;
  bool interrupted = false;

  LogicalResult step(Operation* op);
  LogicalResult run(func::FuncOp func, const DDArgumentBindings& bindings);
};

/// Resolve wire positions for a coherent or terminal-readout execution.
FailureOr<DDWireLayout> resolveDDWireLayout(func::FuncOp func,
                                            ArrayRef<DDWireRoot> roots,
                                            bool terminalReadout);

} // namespace mlir::qco
