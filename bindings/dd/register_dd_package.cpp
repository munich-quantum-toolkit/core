/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "dd/DDDefinitions.hpp"
#include "dd/Node.hpp"
#include "dd/Package.hpp"
#include "dd/StateGeneration.hpp"

#include "DDHandle.hpp"
#include "Result.hpp"

#include "nanobind/nanobind.h"
#include "nanobind/ndarray.h"
#include "nanobind/stl/complex.h"    // NOLINT(misc-include-cleaner)
#include "nanobind/stl/optional.h"   // NOLINT(misc-include-cleaner)
#include "nanobind/stl/set.h"        // NOLINT(misc-include-cleaner)
#include "nanobind/stl/string.h"     // NOLINT(misc-include-cleaner)
#include "nanobind/stl/unique_ptr.h" // NOLINT(misc-include-cleaner)
#include "nanobind/stl/vector.h"     // NOLINT(misc-include-cleaner)

#include <array>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <random>
#include <utility>
#include <vector>

namespace mqt {

namespace nb = nanobind;
using namespace nb::literals;

using bindings::bindResult;
using bindings::unwrap;

namespace {
template <class Measure>
auto withMeasurementRng(std::optional<uint32_t> seed, Measure measure) {
  if (seed) {
    std::mt19937_64 rng(*seed);
    return measure(rng);
  }
  static thread_local std::mt19937_64 rng(std::random_device{}());
  return measure(rng);
}

std::pair<dd::vEdge, dd::vEdge> vectorOperands(const dd::Package& package,
                                               const VectorDDHandle& lhs,
                                               const VectorDDHandle& rhs) {
  const auto& left = lhs.edgeIn(package);
  const auto& right = rhs.edgeIn(package);
  // All zero vectors share one terminal, independent of their input width.
  if (left.minWidth() != right.minWidth() && !left.isZeroTerminal() &&
      !right.isZeroTerminal()) {
    throw nb::value_error("Both vectors must have the same number of qubits.");
  }
  return {left, right};
}
} // namespace

using VectorInput =
    nb::ndarray<nb::numpy, const std::complex<dd::fp>, nb::ndim<1>>;
using MatrixInput =
    nb::ndarray<nb::numpy, const std::complex<dd::fp>, nb::ndim<2>>;
using SingleQubitMatrix =
    nb::ndarray<nb::numpy, std::complex<dd::fp>, nb::shape<2, 2>, nb::c_contig>;
using TwoQubitMatrix =
    nb::ndarray<nb::numpy, std::complex<dd::fp>, nb::shape<4, 4>, nb::c_contig>;

// NOLINTNEXTLINE(misc-use-internal-linkage)
void registerDDPackage(const nb::module_& m) {
  auto dd =
      nb::class_<dd::Package>(m, "DDPackage",
                              R"pb(Create and manipulate decision diagrams.

The package owns DD storage, unique tables, and cached computation results.
Every VectorDD and MatrixDD that it returns holds a reference in the package and keeps the package alive, unless the DD needs no reference.
Garbage collection never frees a DD that Python can still reach; dropping the last Python reference to a DD lets the package collect it.

Notes:
    Methods raise ValueError for a VectorDD or MatrixDD that was created with a different DDPackage.
    DDs that need no reference are terminals with a constant weight, such as the identity returned by identity(); they work with any DDPackage.
    A DDPackage and its DDs are not thread-safe. Use them, and drop the last reference to them, from one thread at a time.

Args:
    num_qubits: The maximum number of qubits that the DDPackage can handle.
        Defaults to 32; use `resize` to grow the capacity.)pb");

  // Constructor
  dd.def(nb::new_([](size_t numQubits) {
           return unwrap(dd::Package::create(numQubits));
         }),
         "num_qubits"_a = dd::Package::DEFAULT_QUBITS);

  // Resizing the package
  dd.def("resize", bindResult(&dd::Package::resize), "num_qubits"_a,
         R"pb(Grow the DDPackage to accommodate more qubits.

Args:
    num_qubits: The requested capacity, at least the current capacity.

Raises:
    ValueError: If num_qubits is less than the current capacity or exceeds the supported limit.)pb");

  // Getting the number of qubits the package is configured for
  dd.def_prop_ro("max_qubits", &dd::Package::qubits,
                 "The maximum number of qubits that the DDPackage can handle.");

  //------------------------------------------------------------------------///
  // Vector DD Generation
  //------------------------------------------------------------------------///

  dd.def(
      "zero_state",
      [](dd::Package& p, const size_t numQubits) {
        return VectorDDHandle::adopt(p, unwrap(makeZeroState(numQubits, p)));
      },
      "num_qubits"_a,
      R"pb(Create the DD for the zero state :math:`| 0 \ldots 0 \rangle`.

Args:
    num_qubits: The number of qubits.
        Must not be greater than the number of qubits the DDPackage is configured with.

Returns:
    The DD for the zero state.)pb");

  dd.def(
      "computational_basis_state",
      [](dd::Package& p, const size_t numQubits,
         const std::vector<bool>& state) {
        return VectorDDHandle::adopt(
            p, unwrap(makeBasisState(numQubits, state, p)));
      },
      "num_qubits"_a, "state"_a,
      R"pb(Create the DD for the computational basis state :math:`| b_{n - 1} \ldots b_0 \rangle`.

Args:
    num_qubits: The number of qubits.
        Must not be greater than the number of qubits the DDPackage is configured with.
    state: The state as a list of booleans.
        Must be at least `num_qubits` long.

Returns:
    The DD for the computational basis state.)pb");

  nb::enum_<dd::BasisStates>(m, "BasisStates", "Enumeration of basis states.")
      .value("zero", dd::BasisStates::zero,
             R"pb(The computational basis state :math:`|0\rangle`.)pb")
      .value("one", dd::BasisStates::one,
             R"pb(The computational basis state :math:`|1\rangle`.)pb")
      .value(
          "plus", dd::BasisStates::plus,
          R"pb(The superposition state :math:`|+\rangle = \frac{1}{\sqrt{2}} (|0\rangle + |1\rangle)`.)pb")
      .value(
          "minus", dd::BasisStates::minus,
          R"pb(The superposition state :math:`|-\rangle = \frac{1}{\sqrt{2}} (|0\rangle - |1\rangle)`.)pb")
      .value(
          "right", dd::BasisStates::right,
          R"pb(The superposition state :math:`|R\rangle = \frac{1}{\sqrt{2}} (|0\rangle + i |1\rangle)`.)pb")
      .value(
          "left", dd::BasisStates::left,
          R"pb(The superposition state :math:`|L\rangle = \frac{1}{\sqrt{2}} (|0\rangle - i |1\rangle)`.)pb");

  dd.def(
      "basis_state",
      [](dd::Package& p, const size_t numQubits,
         const std::vector<dd::BasisStates>& state) {
        return VectorDDHandle::adopt(
            p, unwrap(makeBasisState(numQubits, state, p)));
      },
      "num_qubits"_a, "state"_a,
      R"pb(Create the DD for the basis state :math:`| B_{n - 1} \ldots B_0 \rangle`, where :math:`B_i \in \{0, 1, +\, -\, L, R\}`.

Args:
    num_qubits: The number of qubits.
        Must not be greater than the number of qubits the DDPackage is configured with.
    state: The state as an iterable of :class:`BasisStates`.
        Must be at least `num_qubits` long.

Returns:
    The DD for the basis state.)pb");

  dd.def(
      "ghz_state",
      [](dd::Package& p, const size_t numQubits) {
        return VectorDDHandle::adopt(p, unwrap(makeGHZState(numQubits, p)));
      },
      "num_qubits"_a,
      R"pb(Create the DD for the GHZ state :math:`\frac{1}{\sqrt{2}} (| 0 \ldots 0 \rangle + |1 \ldots 1 \rangle)`.

Args:
    num_qubits: The number of qubits.
        Must not be greater than the number of qubits the DDPackage is configured with.

Returns:
    The DD for the GHZ state.)pb");

  dd.def(
      "w_state",
      [](dd::Package& p, const size_t numQubits) {
        return VectorDDHandle::adopt(p, unwrap(makeWState(numQubits, p)));
      },
      "num_qubits"_a,
      R"pb(Create the DD for the W state :math:`|W\rangle`.

.. math::
    |W\rangle = \frac{1}{\sqrt{n}} (| 100 \ldots 0 \rangle + | 010 \ldots 0 \rangle + \ldots + | 000 \ldots 1 \rangle)

Args:
    num_qubits: The number of qubits.
        Must not be greater than the number of qubits the DDPackage is configured with.

Returns:
    The DD for the W state.)pb");

  dd.def(
      "from_vector",
      [](dd::Package& p, const VectorInput& v) {
        return VectorDDHandle::adopt(
            p, unwrap(dd::makeStateFromVector(v.shape(0), v.view(), p)));
      },
      "state"_a, R"pb(Create a DD from a state vector.

Args:
    state: The state vector. Read-only and strided arrays are supported.
        Must have a length that is a power of 2.
        Must not require more qubits than the DDPackage is configured with.

Returns:
    The DD for the vector.)pb");

  dd.def(
      "measure_collapsing",
      [](dd::Package& p, VectorDDHandle& handle, const dd::Qubit q,
         std::optional<uint32_t> seed) {
        auto& v = handle.edgeIn(p);
        return withMeasurementRng(seed, [&](auto& rng) {
          return unwrap(p.measureOneCollapsing(v, q, rng));
        });
      },
      "vec"_a, "qubit"_a, nb::kw_only(), "seed"_a = nb::none(),
      R"pb(Measure a qubit and collapse the DD.

Args:
    vec: The input DD. A collapse updates it in place.
    qubit: The qubit to measure.
    seed: Optional seed for this measurement.

Returns:
    The measurement outcome.)pb");

  dd.def(
      "measure_all",
      [](dd::Package& p, VectorDDHandle& handle, const bool collapse,
         std::optional<uint32_t> seed) {
        auto& v = handle.edgeIn(p);
        return withMeasurementRng(seed, [&](auto& rng) {
          return unwrap(p.measureAll(v, collapse, rng));
        });
      },
      "vec"_a, "collapse"_a = false, nb::kw_only(), "seed"_a = nb::none(),
      R"pb(Measure all qubits.

Args:
    vec: The input DD. A collapse updates it in place.
    collapse: Whether to collapse the DD.
    seed: Optional seed for this measurement.

Returns:
    The measurement outcome.)pb");

  dd.def_static(
      "identity", [] { return MatrixDDHandle(dd::Package::makeIdent()); },
      R"pb(Create the DD for the identity matrix :math:`I`.

Notes:
    Returns the global one-terminal (identity matrix), which is package-agnostic and safe to use across DDPackage instances.

Returns:
    The DD for the identity matrix.)pb");

  dd.def(
      "single_qubit_gate",
      [](dd::Package& p, const SingleQubitMatrix& mat, const dd::Qubit target) {
        return MatrixDDHandle::acquire(
            p, unwrap(p.makeGateDD({mat.data(), 4}, std::array{target})));
      },
      "matrix"_a, "target"_a,
      // Inputs in any memory layout are accepted and converted.
      nb::sig(
          "def single_qubit_gate(self, "
          "matrix: Annotated[NDArray[numpy.complex128], {\"shape\": (2, 2)}],"
          "target: int) -> mqt.core.dd.MatrixDD"),
      R"pb(Create the DD for a single-qubit gate.

Args:
    matrix: The :math:`2 \times 2` matrix representing the single-qubit gate.
    target: The target qubit.

Returns:
    The DD for the single-qubit gate.)pb");

  dd.def(
      "controlled_single_qubit_gate",
      [](dd::Package& p, const SingleQubitMatrix& mat,
         const dd::Control& control, const dd::Qubit target) {
        return MatrixDDHandle::acquire(
            p, unwrap(p.makeGateDD({mat.data(), 4}, std::array{target},
                                   {control})));
      },
      "matrix"_a, "control"_a, "target"_a,
      nb::sig(
          "def controlled_single_qubit_gate(self, "
          "matrix: Annotated[NDArray[numpy.complex128], {\"shape\": (2, 2)}],"
          "control: mqt.core.dd.Control | int,"
          "target: int) -> mqt.core.dd.MatrixDD"),
      R"pb(Create the DD for a controlled single-qubit gate.

Args:
    matrix: The :math:`2 \times 2` matrix representing the single-qubit gate.
    control: The control qubit.
    target: The target qubit.

Returns:
    The DD for the controlled single-qubit gate.)pb");

  dd.def(
      "multi_controlled_single_qubit_gate",
      [](dd::Package& p, const SingleQubitMatrix& mat,
         const dd::Controls& controls, const dd::Qubit target) {
        return MatrixDDHandle::acquire(
            p, unwrap(p.makeGateDD({mat.data(), 4}, std::array{target},
                                   controls)));
      },
      "matrix"_a, "controls"_a, "target"_a,
      nb::sig(
          "def multi_controlled_single_qubit_gate(self, "
          "matrix: Annotated[NDArray[numpy.complex128], {\"shape\": (2, 2)}],"
          "controls: collections.abc.Set[mqt.core.dd.Control | int],"
          "target: int) -> mqt.core.dd.MatrixDD"),
      R"pb(Create the DD for a multi-controlled single-qubit gate.

Args:
    matrix: The :math:`2 \times 2` matrix representing the single-qubit gate.
    controls: The control qubits.
    target: The target qubit.

Returns:
    The DD for the multi-controlled single-qubit gate.)pb");

  dd.def(
      "two_qubit_gate",
      [](dd::Package& p, const TwoQubitMatrix& mat, const dd::Qubit target0,
         const dd::Qubit target1) {
        return MatrixDDHandle::acquire(
            p, unwrap(p.makeGateDD({mat.data(), 16},
                                   std::array{target0, target1})));
      },
      "matrix"_a, "target0"_a, "target1"_a,
      // Inputs in any memory layout are accepted and converted.
      nb::sig(
          "def two_qubit_gate(self, "
          "matrix: Annotated[NDArray[numpy.complex128], {\"shape\": (4, 4)}],"
          "target0: int, target1: int) -> mqt.core.dd.MatrixDD"),
      R"pb(Create the DD for a two-qubit gate.

Args:
    matrix: The :math:`4 \times 4` matrix representing the two-qubit gate.
    target0: The first target qubit.
    target1: The second target qubit.

Returns:
    The DD for the two-qubit gate.)pb");

  dd.def(
      "controlled_two_qubit_gate",
      [](dd::Package& p, const TwoQubitMatrix& mat, const dd::Control& control,
         const dd::Qubit target0, const dd::Qubit target1) {
        return MatrixDDHandle::acquire(
            p, unwrap(p.makeGateDD({mat.data(), 16},
                                   std::array{target0, target1}, {control})));
      },
      "matrix"_a, "control"_a, "target0"_a, "target1"_a,
      nb::sig(
          "def controlled_two_qubit_gate(self, "
          "matrix: Annotated[NDArray[numpy.complex128], {\"shape\": (4, 4)}],"
          "control: mqt.core.dd.Control | int,"
          "target0: int, target1: int) -> mqt.core.dd.MatrixDD"),
      R"pb(Create the DD for a controlled two-qubit gate.

Args:
    matrix: The :math:`4 \times 4` matrix representing the two-qubit gate.
    control: The control qubit.
    target0: The first target qubit.
    target1: The second target qubit.

Returns:
    The DD for the controlled two-qubit gate.)pb");

  dd.def(
      "multi_controlled_two_qubit_gate",
      [](dd::Package& p, const TwoQubitMatrix& mat,
         const dd::Controls& controls, const dd::Qubit target0,
         const dd::Qubit target1) {
        return MatrixDDHandle::acquire(
            p, unwrap(p.makeGateDD({mat.data(), 16},
                                   std::array{target0, target1}, controls)));
      },
      "matrix"_a, "controls"_a, "target0"_a, "target1"_a,
      nb::sig(
          "def multi_controlled_two_qubit_gate(self, "
          "matrix: Annotated[NDArray[numpy.complex128], {\"shape\": (4, 4)}],"
          "controls: collections.abc.Set[mqt.core.dd.Control | int],"
          "target0: int, target1: int) -> mqt.core.dd.MatrixDD"),
      R"pb(Create the DD for a multi-controlled two-qubit gate.

Args:
    matrix: The :math:`4 \times 4` matrix representing the two-qubit gate.
    controls: The control qubits.
    target0: The first target qubit.
    target1: The second target qubit.

Returns:
    The DD for the multi-controlled two-qubit gate.)pb");

  dd.def(
      "from_matrix",
      [](dd::Package& p, const MatrixInput& mat) {
        const auto rows = mat.shape(0);
        const auto cols = mat.shape(1);
        if (rows != cols) {
          throw nb::value_error("Matrix must be square.");
        }
        return MatrixDDHandle::acquire(
            p, unwrap(p.makeDDFromMatrix(rows, mat.view())));
      },
      "matrix"_a, R"pb(Create a DD from a matrix.

Args:
    matrix: The matrix. Must be square and have a size that is a power of 2.
        Read-only and strided arrays are supported.

Returns:
    The DD for the matrix.)pb");

  // Garbage collection
  dd.def("garbage_collect", &dd::Package::garbageCollect, "force"_a = false,
         R"pb(Perform garbage collection on the DDPackage.

Collection keeps every DD that Python can still reach.

Args:
    force: Whether to force garbage collection.
        If set to True, garbage collection is performed regardless of the current memory usage.
        If set to False, garbage collection is only performed if the memory usage exceeds a certain threshold.

Returns:
    Whether any nodes were collected during garbage collection.)pb");

  // Operations on DDs
  dd.def(
      "vector_add",
      [](dd::Package& p, const VectorDDHandle& lhs, const VectorDDHandle& rhs) {
        const auto [left, right] = vectorOperands(p, lhs, rhs);
        return VectorDDHandle::acquire(p, p.add(left, right));
      },
      "lhs"_a, "rhs"_a, R"pb(Add two vectors.

Args:
    lhs: The left vector.
    rhs: The right vector.

Returns:
    The sum of the two vectors.

Raises:
    ValueError: If two nonzero vectors have different numbers of qubits.)pb");

  dd.def(
      "matrix_add",
      [](dd::Package& p, const MatrixDDHandle& lhs, const MatrixDDHandle& rhs) {
        return MatrixDDHandle::acquire(p, p.add(lhs.edgeIn(p), rhs.edgeIn(p)));
      },
      "lhs"_a, "rhs"_a, R"pb(Add two matrices.

Notes:
    Both matrices must have the same number of qubits.

Args:
    lhs: The left matrix.
    rhs: The right matrix.

Returns:
    The sum of the two matrices.)pb");

  dd.def(
      "conjugate",
      [](dd::Package& p, const VectorDDHandle& vec) {
        return VectorDDHandle::acquire(p, p.conjugate(vec.edgeIn(p)));
      },
      "vec"_a, R"pb(Conjugate a vector.

Args:
    vec: The vector.

Returns:
    The conjugated vector.)pb");

  dd.def(
      "conjugate_transpose",
      [](dd::Package& p, const MatrixDDHandle& mat) {
        return MatrixDDHandle::acquire(p, p.conjugateTranspose(mat.edgeIn(p)));
      },
      "mat"_a, R"pb(Conjugate transpose a matrix.

Args:
    mat: The matrix.

Returns:
    The conjugate transposed matrix.)pb");

  dd.def(
      "matrix_vector_multiply",
      [](dd::Package& p, const MatrixDDHandle& mat, const VectorDDHandle& vec) {
        const auto& matrix = mat.edgeIn(p);
        const auto& vector = vec.edgeIn(p);
        if (!vector.isZeroTerminal()) {
          unwrap(matrix.checkWidth(vector.minWidth()));
        }
        return VectorDDHandle::acquire(p, p.multiply(matrix, vector));
      },
      "mat"_a, "vec"_a, R"pb(Multiply a matrix with a vector.

Args:
    mat: The matrix.
    vec: The vector.

Returns:
    The product of the matrix and the vector.

Raises:
    ValueError: If the matrix acts on a qubit outside a nonzero vector.)pb");

  dd.def(
      "matrix_multiply",
      [](dd::Package& p, const MatrixDDHandle& lhs, const MatrixDDHandle& rhs) {
        return MatrixDDHandle::acquire(
            p, p.multiply(lhs.edgeIn(p), rhs.edgeIn(p)));
      },
      "lhs"_a, "rhs"_a, R"pb(Multiply two matrices.

Args:
    lhs: The left matrix.
    rhs: The right matrix.

Returns:
    The product of the two matrices.)pb");

  dd.def(
      "inner_product",
      [](dd::Package& p, const VectorDDHandle& lhs, const VectorDDHandle& rhs) {
        const auto [left, right] = vectorOperands(p, lhs, rhs);
        return std::complex<dd::fp>(p.innerProduct(left, right));
      },
      "lhs"_a, "rhs"_a, R"pb(Compute the inner product of two vectors.

Args:
    lhs: The left vector.
    rhs: The right vector.

Returns:
    The inner product of the two vectors.

Raises:
    ValueError: If two nonzero vectors have different numbers of qubits.)pb");

  dd.def(
      "fidelity",
      [](dd::Package& p, const VectorDDHandle& lhs, const VectorDDHandle& rhs) {
        const auto [left, right] = vectorOperands(p, lhs, rhs);
        return p.fidelity(left, right);
      },
      "lhs"_a, "rhs"_a,
      R"pb(Compute the fidelity of two vectors.

Args:
    lhs: The left vector.
    rhs: The right vector.

Returns:
    The fidelity of the two vectors.

Raises:
    ValueError: If two nonzero vectors have different numbers of qubits.)pb");

  dd.def(
      "expectation_value",
      [](dd::Package& p, const MatrixDDHandle& observable,
         const VectorDDHandle& state) {
        return unwrap(
            p.expectationValue(observable.edgeIn(p), state.edgeIn(p)));
      },
      "observable"_a, "state"_a,
      R"pb(Compute the expectation value of an observable.

Notes:
    The state must have at least as many qubits as the observable non-trivially acts on.

Args:
    observable: The observable.
    state: The state.

Returns:
    The expectation value of the observable.)pb");

  dd.def(
      "vector_kronecker",
      [](dd::Package& p, const VectorDDHandle& top,
         const VectorDDHandle& bottom, const size_t bottomNumQubits,
         const bool incrementIndex) {
        return VectorDDHandle::acquire(
            p, unwrap(p.kronecker(top.edgeIn(p), bottom.edgeIn(p),
                                  bottomNumQubits, incrementIndex)));
      },
      "top"_a, "bottom"_a, "bottom_num_qubits"_a, "increment_index"_a = true,
      R"pb(Compute the Kronecker product of two vectors.

Args:
    top: The top vector.
    bottom: The bottom vector.
    bottom_num_qubits: The number of qubits of the bottom vector.
    increment_index: Whether to increment the indexes of the top vector.

Returns:
    The Kronecker product of the two vectors.)pb");

  dd.def(
      "matrix_kronecker",
      [](dd::Package& p, const MatrixDDHandle& top,
         const MatrixDDHandle& bottom, const size_t bottomNumQubits,
         const bool incrementIndex) {
        return MatrixDDHandle::acquire(
            p, unwrap(p.kronecker(top.edgeIn(p), bottom.edgeIn(p),
                                  bottomNumQubits, incrementIndex)));
      },
      "top"_a, "bottom"_a, "bottom_num_qubits"_a, "increment_index"_a = true,
      R"pb(Compute the Kronecker product of two matrices.

Args:
    top: The top matrix.
    bottom: The bottom matrix.
    bottom_num_qubits: The number of qubits of the bottom matrix.
    increment_index: Whether to increment the indexes of the top matrix.

Returns:
    The Kronecker product of the two matrices.)pb");

  dd.def(
      "partial_trace",
      [](dd::Package& p, const MatrixDDHandle& mat,
         const std::vector<bool>& eliminate) {
        return MatrixDDHandle::acquire(
            p, unwrap(p.partialTrace(mat.edgeIn(p), eliminate)));
      },
      "mat"_a, "eliminate"_a, R"pb(Compute the partial trace of a matrix.

Args:
    mat: The matrix.
    eliminate: The qubits to eliminate. Must be at least as long as the number of qubits of the matrix.

Returns:
    The partial trace of the matrix.)pb");

  dd.def(
      "trace",
      [](dd::Package& p, const MatrixDDHandle& mat, const size_t numQubits) {
        return std::complex<dd::fp>{unwrap(p.trace(mat.edgeIn(p), numQubits))};
      },
      "mat"_a, "num_qubits"_a, R"pb(Compute the trace of a matrix.

Args:
    mat: The matrix.
    num_qubits: The number of qubits of the matrix.

Returns:
    The trace of the matrix.)pb");
}

} // namespace mqt
