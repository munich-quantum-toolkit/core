/*
 * Copyright (c) 2023 - 2027 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2027 Munich Quantum Software Company GmbH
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
#include "nanobind/stl/string.h"     // NOLINT(misc-include-cleaner)
#include "nanobind/stl/unique_ptr.h" // NOLINT(misc-include-cleaner)
#include "nanobind/stl/vector.h"     // NOLINT(misc-include-cleaner)

#include "llvm/ADT/SmallVector.h"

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
using GateInput = nb::ndarray<nb::numpy, const std::complex<dd::fp>,
                              nb::ndim<2>, nb::c_contig>;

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

  dd.def(nb::new_([](size_t numQubits) {
           return unwrap(dd::Package::create(numQubits));
         }),
         "num_qubits"_a = dd::Package::DEFAULT_QUBITS);

  dd.def("resize", bindResult(&dd::Package::resize), "num_qubits"_a,
         R"pb(Grow the DDPackage to accommodate more qubits.

Args:
    num_qubits: The requested capacity, at least the current capacity.

Raises:
    ValueError: If num_qubits is less than the current capacity or exceeds the supported limit.)pb");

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
      "gate",
      [](dd::Package& p, const GateInput& mat,
         const std::vector<dd::Qubit>& targets, const nb::iterable& controls) {
        if (mat.shape(0) != mat.shape(1)) {
          throw nb::value_error("Matrix must be square.");
        }
        llvm::SmallVector<dd::Control> values;
        for (const auto control : controls) {
          auto& value = values.emplace_back();
          const bool valid = nb::isinstance<nb::int_>(control)
                                 ? nb::try_cast(control, value.qubit)
                                 : nb::try_cast(control, value, false);
          if (!valid) {
            throw nb::type_error(
                "Expected a control qubit or an integer index.");
          }
        }
        return MatrixDDHandle::acquire(
            p, unwrap(p.makeGateDD({mat.data(), mat.size()}, targets, values)));
      },
      "matrix"_a, "targets"_a, nb::kw_only(), "controls"_a = nb::tuple(),
      nb::sig(
          "def gate(self, matrix: Annotated[NDArray[numpy.complex128], "
          "{\"shape\": (None, None)}], targets: collections.abc.Sequence[int], "
          "*, controls: collections.abc.Iterable[mqt.core.dd.Control | int] = "
          "...) "
          "-> mqt.core.dd.MatrixDD"),
      R"pb(Embed a local gate on ordered target qubits.

Args:
    matrix: A square matrix with one row per target basis state.
    targets: Distinct qubit indices, most significant first. An empty
        sequence takes a one-by-one matrix.
    controls: Distinct control qubits disjoint from the targets.
        Integers denote positive controls. A controlled gate needs one
        to three targets. Use a list or generator to detect duplicates
        before a set removes them.

Returns:
    The matrix DD, with identity on the remaining qubits.)pb");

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
      R"pb(Compute the real expectation value of an observable.

For an observable A and a state v, the tolerance for imaginary roundoff
scales by `max(1, ||v|| ||Av||, |w| ||v||²)`. Here w is the root weight
of the observable DD. The check applies to the result for this state.

Args:
    observable: The observable.
    state: The state.

Returns:
    The expectation value of the observable.

Raises:
    ValueError: If the observable acts on a qubit outside the state or the
        imaginary part exceeds the scaled tolerance.)pb");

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
