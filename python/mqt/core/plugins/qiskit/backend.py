# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

"""QDMI Qiskit Backend.

Provides a Qiskit BackendV2-compatible interface to QDMI devices.
"""

from __future__ import annotations

__lazy_modules__ = {
    "mqt.core.mlir",
    "mqt.core.mlir._qdmi",
    "mqt.core.mlir._qiskit",
    "mqt.core.plugins.qdmi_batch",
    "mqt.core.plugins.qiskit.estimator",
    "mqt.core.plugins.qiskit.exceptions",
    "mqt.core.plugins.qiskit.job",
    "mqt.core.plugins.qiskit.sampler",
    "mqt.core.qdmi.builtin_driver",
    "qiskit.circuit",
}

from typing import TYPE_CHECKING, Any, cast, overload

from qiskit.circuit import Parameter, QuantumCircuit
from qiskit.providers import BackendV2, Options
from typing_extensions import override

from mqt.core import ddsim
from mqt.core.mlir import CompiledProgram, CompilerTarget, OutputFormat, compile_program, serialize_program
from mqt.core.mlir._qdmi import Context
from mqt.core.mlir._qiskit import backend_target
from mqt.core.plugins.qdmi_batch import submit_batches, validate_limit
from mqt.core.plugins.qiskit.estimator import QDMIEstimator
from mqt.core.plugins.qiskit.exceptions import (
    CircuitValidationError,
    TranslationError,
    UnsupportedDeviceError,
    UnsupportedOperationError,
)
from mqt.core.plugins.qiskit.job import QDMIJob, validate_seed
from mqt.core.plugins.qiskit.sampler import QDMISampler
from mqt.core.qdmi.builtin_driver import open_device

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Iterable, Mapping, Sequence
    from typing import ClassVar, Literal, Self, Unpack

    from qiskit.circuit.parameterexpression import ParameterValueType
    from qiskit.transpiler import CouplingMap, Target

    from mqt.core.mlir import CompilationOptions, TargetEnvironment, _CompilerInput
    from mqt.core.plugins.qiskit.provider import QDMIProvider
    from mqt.core.qdmi import Device as QDMIDevice
    from mqt.core.typing import QDMIJobParameters, QDMISessionParameters, QiskitEstimatorOptions, QiskitSamplerOptions

    ParametersType = Mapping[Parameter, ParameterValueType] | Iterable[ParameterValueType]

__all__ = ["DDSIMBackend", "QDMIBackend"]


def __dir__() -> list[str]:
    return __all__


class QDMIBackend(BackendV2):
    """A Qiskit BackendV2 adapter for QDMI devices.

    The backend queries the device's supported gates and qubit placements to
    construct a :class:`~qiskit.transpiler.Target`. Compile a circuit for that
    target with Qiskit's transpiler, or use :meth:`compile`, before calling
    :meth:`run`. Running a circuit validates and submits it without further
    synthesis or routing.

    Use :meth:`from_device_id` to open a configured device, or
    :class:`~mqt.core.plugins.qiskit.provider.QDMIProvider` to discover devices
    available through the driver.

    Args:
        device: QDMI device wrapper.
        provider: The provider instance that created this backend.

    Examples:
        Open a backend by stable device ID:

        >>> backend = QDMIBackend.from_device_id("mqt.ddsim.default")
    """

    _options: Options
    _job_options: ClassVar[Mapping[str, object]] = {"job_parameters": None}
    _job_parameters: ClassVar[Callable[..., QDMIJobParameters] | None] = None

    def __init__(self, device: QDMIDevice, provider: QDMIProvider | None = None) -> None:
        """Initialize the backend with a QDMI device wrapper.

        Raises:
            UnsupportedDeviceError: If the device cannot be represented in Qiskit's Target model.
        """
        super().__init__(name=device.name(), provider=provider, backend_version=device.version())
        self._device = device
        try:
            self._context = Context(device)
            self._target = self._build_target()
        except ValueError as exc:
            raise UnsupportedDeviceError(str(exc)) from exc
        support = device.job_parameter_support()
        if support.seed:
            self._options.update_options(seed_simulator=None)
        if support.reservation_id:
            self._options.update_options(reservation_id=None)
        self._supported_options = frozenset(self._options.keys())
        self.last_job: QDMIJob | None = None

    @classmethod
    def from_device_id(
        cls,
        device_id: str,
        *,
        provider: QDMIProvider | None = None,
        session_parameters: QDMISessionParameters | None = None,
    ) -> Self:
        """Open a client-visible QDMI device and adapt it for Qiskit.

        Args:
            device_id: Stable ID reported by the QDMI driver.
            provider: Provider to associate with the backend.
            session_parameters: Session settings for the MQT Core QDMI driver.

        Returns:
            A Qiskit backend for a fresh QDMI device session.
        """
        return cls(device=open_device(device_id, **(session_parameters or {})), provider=provider)

    @property
    def device(self) -> QDMIDevice:
        """The QDMI device the backend runs on."""
        return self._device

    @property
    def device_id(self) -> str:
        """Stable ID of the open QDMI device."""
        return self._device.id

    def sampler(self, **options: Unpack[QiskitSamplerOptions]) -> QDMISampler:
        """Construct a Qiskit sampler that reads each register in its declared bit order.

        Returns:
            A sampler that executes on this backend.
        """
        return QDMISampler(self, **options)

    def estimator(self, **options: Unpack[QiskitEstimatorOptions]) -> QDMIEstimator:
        """Construct a sampled estimator that reads only its own measurement bits.

        Returns:
            An estimator that executes on this backend.
        """
        return QDMIEstimator(self, **options)

    @property
    def target_environment(self) -> TargetEnvironment[CompiledProgram]:
        """The compiler target and payload specification used by this backend."""
        return self._context.environment

    @property
    @override
    def target(self) -> Target:
        """The Target describing the capabilities of the backend."""
        return self._target

    @property
    @override
    def max_circuits(self) -> int | None:
        """The maximum number of circuits that can be run in a single job."""
        return None

    @classmethod
    @override
    def _default_options(cls) -> Options:
        """Return shared execution defaults and this backend's job options."""
        return Options(shots=1024, memory=False, max_retries=0, collection_threads=1, **cls._job_options)

    def _build_target(self) -> Target:
        """Project the shared device snapshot into Qiskit's physical positions.

        Returns:
            The placeable native operations and their calibration.

        Raises:
            UnsupportedDeviceError: If no computational sites remain.
        """
        target = backend_target(self.target_environment, f"QDMI device: {self.name}")
        if target is None:
            msg = "The device has no sites with single-qubit gates and measurement."
            raise UnsupportedDeviceError(msg)
        return target

    @property
    @override
    def coupling_map(self) -> CouplingMap | None:
        """Explicit coupling constraints, without expanding all-to-all devices."""
        if self.target_environment.target.connectivity_kind == CompilerTarget.ConnectivityKind.ALL_TO_ALL:
            return None
        return cast("CouplingMap | None", super().coupling_map)

    def _preprocess_circuit(self, circuit: QuantumCircuit) -> QuantumCircuit:  # ruff:ignore[unused-self]
        """Rewrite a bound circuit before validation and conversion.

        Called once per bound Qiskit circuit before conversion for execution,
        including compilation with this backend as the target.
        Subclasses may override this to enforce receiver-specific input
        requirements. The default implementation returns the circuit unchanged.

        Args:
            circuit: The bound circuit to preprocess.

        Returns:
            The (possibly rewritten) circuit to use for validation and conversion.
        """
        return circuit

    @overload
    def compile(
        self, circuits: _CompilerInput, *, options: CompilationOptions | None = None, output: None = None
    ) -> CompiledProgram: ...

    @overload
    def compile(
        self, circuits: Iterable[_CompilerInput], *, options: CompilationOptions | None = None, output: None = None
    ) -> list[CompiledProgram]: ...

    @overload
    def compile(
        self,
        circuits: QuantumCircuit,
        *,
        output: Literal[OutputFormat.QISKIT],
        options: CompilationOptions | None = None,
    ) -> QuantumCircuit: ...

    @overload
    def compile(
        self,
        circuits: Iterable[QuantumCircuit],
        *,
        output: Literal[OutputFormat.QISKIT],
        options: CompilationOptions | None = None,
    ) -> list[QuantumCircuit]: ...

    def compile(
        self,
        circuits: _CompilerInput | Iterable[_CompilerInput],
        *,
        options: CompilationOptions | None = None,
        output: Literal[OutputFormat.QISKIT] | None = None,
    ) -> CompiledProgram | list[CompiledProgram] | QuantumCircuit | list[QuantumCircuit]:
        """Compile circuits to the backend's native gates.

        Returns:
            A compiled program for :meth:`run`, or a native Qiskit circuit for
            primitives with ``output=OutputFormat.QISKIT``. An iterable returns
            a list in input order.

        Raises:
            ValueError: If an unsupported output format is requested.
        """
        if output is OutputFormat.QISKIT:
            return compile_program(circuits, target=self.target_environment, output=output, options=options)
        if output is not None:
            msg = "Use OutputFormat.QISKIT for circuits or omit output for compiled programs."
            raise ValueError(msg)
        return compile_program(circuits, target=self, options=options)

    @override
    def run(
        self,
        run_input: QuantumCircuit | CompiledProgram | Iterable[QuantumCircuit | CompiledProgram],
        parameter_values: Sequence[ParametersType | None] | None = None,
        **options: Any,
    ) -> QDMIJob:
        """Submit native circuits without running compilation or routing.

        Use ``backend.run(backend.compile(circuit))`` when compilation is needed.
        Compiled programs are submitted unchanged. Serialization
        can normalize terminal measurements and retain their output mapping;
        it does not change the compiled quantum operations or placement.

        Args:
            run_input: Native circuits or compiled programs, individually or in an iterable.
            parameter_values: Optional parameter values to bind to the circuits. If provided, must be a sequence
                with one entry per circuit or compiled program. For a circuit, supply a mapping from parameters to
                values or a sequence of values in circuit parameter order. Use ``None`` for a compiled program.
            **options: Positive integers ``shots`` and ``collection_threads``,
                nonnegative integer ``max_retries``, and boolean ``memory``.
                Each program requires at least one classical output bit.
                Memory requires genuine QDMI SHOTS results. Supporting devices accept
                ``seed_simulator`` for reproducible sampling.
                Devices with reservation support accept ``reservation_id`` for the whole run.
                Generic backends accept ``job_parameters`` keyed by ``CustomJobParameter``.
                Provider backends expose named options instead.

        Returns:
            Job handle for the execution. For multiple circuits, the job aggregates results from all circuits.

        Raises:
            CircuitValidationError: If circuit validation fails (e.g., invalid shots, unbound parameters,
                parameter_values length mismatch).
            UnsupportedOperationError: If a circuit contains unsupported operations.
            JobSubmissionError: If job submission to the device fails.
            TranslationError: If serialization of the native program fails.
            ValueError: If the simulator seed is invalid.

        Examples:
            Run a single circuit with parameter values:

            >>> from qiskit.circuit import Parameter, QuantumCircuit
            >>> theta = Parameter("theta")
            >>> qc = QuantumCircuit(1)
            >>> qc.ry(theta, 0)
            >>> qc.measure_all()
            >>> job = backend.run(qc, parameter_values=[{theta: 1.5708}])

            Run multiple circuits with different parameter values:

            >>> qc1 = QuantumCircuit(1)
            >>> qc1.ry(theta, 0)
            >>> qc1.measure_all()
            >>> qc2 = QuantumCircuit(1)
            >>> qc2.ry(theta, 0)
            >>> qc2.measure_all()
            >>> job = backend.run([qc1, qc2], parameter_values=[{theta: 0.5}, {theta: 1.5}])
        """  # ruff:ignore[extraneous-docstring-exception] Job submission raises JobSubmissionError.
        self.last_job = None
        circuits = [run_input] if isinstance(run_input, (QuantumCircuit, CompiledProgram)) else run_input

        make_job, _ = self._job_factory(options)
        prepared_programs: list[CompiledProgram] = []
        # Prepare every circuit before submitting any job, so validation cannot leave a partial batch.

        for idx, circuit in enumerate(circuits):
            if parameter_values is not None and idx >= len(parameter_values):
                msg = "Length of parameter_values must match the number of circuits."
                raise CircuitValidationError(msg)
            if isinstance(circuit, CompiledProgram):
                if parameter_values is not None and parameter_values[idx] is not None:
                    msg = "Parameter bindings do not apply to compiled programs."
                    raise CircuitValidationError(msg)
                prepared_programs.append(circuit)
                continue
            if not isinstance(circuit, QuantumCircuit):
                msg = "run accepts QuantumCircuit or CompiledProgram inputs."
                raise CircuitValidationError(msg)
            bound_circuit = circuit
            if parameter_values is not None:
                try:
                    bindings = parameter_values[idx]
                    if bindings is not None:
                        bound_circuit = circuit.assign_parameters(bindings)
                        bound_circuit.name = circuit.name
                except Exception as exc:
                    msg = f"Failed to bind parameters for circuit {idx}: {exc}"
                    raise CircuitValidationError(msg) from exc
                if bindings is None:
                    msg = f"Failed to bind parameters for circuit {idx}: expected a mapping or sequence."
                    raise CircuitValidationError(msg)

            if bound_circuit.parameters:
                params = ", ".join(sorted(p.name for p in bound_circuit.parameters))
                msg = (
                    f"Circuit contains unbound parameters: {params}. Provide `parameter_values` or bind them manually."
                )
                raise CircuitValidationError(msg)

            bound_circuit = self._preprocess_circuit(bound_circuit)
            try:
                prepared_programs.append(serialize_program(bound_circuit, target=self.target_environment))
            except ValueError as exc:
                # The device rejects an operation, placement, or physical site.
                msg = f"{exc} Use backend.compile to compile and place logical circuits."
                raise UnsupportedOperationError(msg) from exc
            except Exception as exc:
                msg = f"Failed to serialize circuit {idx}: {exc}"
                raise TranslationError(msg) from exc

        if not prepared_programs:
            msg = "No circuits provided to run. At least one circuit is required."
            raise CircuitValidationError(msg)
        if parameter_values is not None and len(parameter_values) != len(prepared_programs):
            msg = "Length of parameter_values must match the number of circuits."
            raise CircuitValidationError(msg)

        job = make_job(prepared_programs)
        self.last_job = job
        job.submit()
        return job

    def submit_batches(
        self,
        circuits: Iterable[_CompilerInput],
        *,
        batch_size: int,
        compile_options: CompilationOptions | None = None,
        **options: object,
    ) -> Generator[QDMIJob, None, None]:
        """Compile logical programs and submit one batch at a time.

        Args:
            circuits: Bound Qiskit circuits or other compiler inputs consumed in order.
            batch_size: Upper bound on circuits per SDK job. The device is queried
                before compilation and can still split a batch at submission.
            compile_options: Compiler controls for each circuit.
            **options: Execution options accepted by :meth:`run`.

        Returns:
            An iterator of submitted jobs. Advancing it may prepare one batch
            ahead. Keep each job as it arrives. Later failures leave earlier
            jobs running, and a submission error retains its job on ``last_job``.
        """
        make_job, batch_size = self._job_factory(options, batch_size)
        return submit_batches(
            self,
            circuits,
            batch_size,
            lambda chunk: self.compile(chunk, options=compile_options),
            make_job,
        )

    def _job_context(self, parameters: QDMIJobParameters | None, reservation_id: str | None) -> Context:
        """Return the execution context with any per-job parameter overrides."""
        if parameters is None and reservation_id is None:
            return self._context
        return self._context.with_parameters(parameters, reservation_id=reservation_id)

    def _job_factory(
        self, options: dict[str, Any], batch_size: int = 1
    ) -> tuple[Callable[[list[CompiledProgram]], QDMIJob], int]:
        """Resolve execution options once.

        Returns:
            A job factory that advances the simulator seed and the suggested batch size.

        Raises:
            CircuitValidationError: If execution options are invalid.
        """
        options = {**self._options, **options}
        unsupported = options.keys() - self._supported_options
        reservation_id = options.pop("reservation_id", None)
        seed = options.pop("seed_simulator", None)
        # Qiskit's primitives pass seed_simulator=None even on hardware.
        if seed is None:
            unsupported.discard("seed_simulator")
        if unsupported:
            msg = f"Unsupported execution options: {', '.join(sorted(unsupported))}"
            raise CircuitValidationError(msg)

        shots = validate_limit("shots", options.pop("shots"), 1, CircuitValidationError)
        memory = options.pop("memory")
        if not isinstance(memory, bool):
            msg = f"Invalid 'memory' value: {memory!r}"
            raise CircuitValidationError(msg)

        max_retries = validate_limit("max_retries", options.pop("max_retries"), 0, CircuitValidationError)
        collection_threads = validate_limit(
            "collection_threads", options.pop("collection_threads"), 1, CircuitValidationError
        )
        try:
            job_parameters = (
                options["job_parameters"] if self._job_parameters is None else self._job_parameters(**options) or None
            )
        except (TypeError, ValueError) as exc:
            raise CircuitValidationError(str(exc)) from exc

        def make_job(programs: list[CompiledProgram]) -> QDMIJob:
            nonlocal seed
            job = QDMIJob(
                self,
                programs,
                shots=shots,
                memory=memory,
                max_retries=max_retries,
                collection_threads=collection_threads,
                job_parameters=job_parameters,
                reservation_id=reservation_id,
                seed=seed,
            )
            if seed is not None:
                seed = (int(seed) + len(programs)) % 2**32
            return job

        limit = validate_limit("batch_size", batch_size, 1)
        if limit > 1:
            context = self._job_context(job_parameters, reservation_id)
            limit = context.suggest_batch_size(limit, shots, seed=validate_seed(seed))
        return make_job, limit


class DDSIMBackend(QDMIBackend):
    """Sample circuits with explicit measurements on the MQT Core DD simulator.

    Use ``sampler()`` for Sampler V2 and ``estimator()`` for sampled
    Estimator V2. ``seed_simulator`` accepts ``None`` or an unsigned 32-bit integer.
    Set ``max_workers=0`` for automatic concurrency or ``1`` for serial sampling.

    Args:
        num_qubits: Maximum circuit width for a new session, from 1 to 65,535.
            Set this to the required width to limit target construction and
            transpiler circuit expansion. Omit it to use the configured width.
        max_workers: Default worker limit for each run. Zero selects automatic concurrency.
        device: An open DDSIM device. Omit ``num_qubits`` to keep its session width.
        provider: The provider instance that created this backend.
    """

    def __init__(
        self,
        num_qubits: int | None = None,
        *,
        max_workers: int = 0,
        device: QDMIDevice | None = None,
        provider: QDMIProvider | None = None,
    ) -> None:
        """Open a DDSIM session or reuse an existing one.

        Raises:
            ValueError: If the device is not DDSIM or both ``device`` and ``num_qubits`` are supplied.
        """
        if device is None:
            device = ddsim.open_device(num_qubits)
        elif num_qubits is not None:
            msg = "Omit num_qubits when reusing an open DDSIM device."
            raise ValueError(msg)
        # A catalogue can register the DDSIM library under several device IDs.
        elif device.name() != "MQT Core DDSIM QDMI Device":
            msg = "DDSIMBackend requires a DDSIM device."
            raise ValueError(msg)
        super().__init__(device, provider)
        self.set_options(max_workers=max_workers)

    _job_options: ClassVar[Mapping[str, object]] = {"max_workers": 0}
    _job_parameters = staticmethod(ddsim.job_parameters)
