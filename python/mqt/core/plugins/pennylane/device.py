# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

"""PennyLane execution on gate-based QDMI devices."""

from __future__ import annotations

__lazy_modules__ = {
    "copy",
    "dataclasses",
    "importlib.metadata",
    "itertools",
    "mqt.core",
    "mqt.core.mlir._pennylane",
    "mqt.core.plugins.pennylane.exceptions",
    "mqt.core.plugins.pennylane.job",
    "mqt.core.plugins.qdmi_batch",
    "mqt.core.qdmi",
    "mqt.core.qdmi.builtin_driver",
    "operator",
    "packaging.specifiers",
    "packaging.version",
    "pennylane",
    "pennylane.devices.capabilities",
    "pennylane.devices.preprocess",
    "pennylane.tape",
    "pennylane.wires",
    "pennylane2",
    "pennylane2.devices.capabilities",
    "pennylane2.devices.preprocess",
    "pennylane2.wires",
    "warnings",
}

import operator
import warnings
from copy import copy
from dataclasses import replace
from importlib.metadata import version
from itertools import chain, islice
from pathlib import Path
from typing import TYPE_CHECKING

from packaging.specifiers import SpecifierSet
from packaging.version import Version
from typing_extensions import override

from mqt.core import UntestedVersionWarning, ddsim, mlir
from mqt.core.mlir._pennylane import Context, record_for_execution
from mqt.core.plugins.pennylane import _USE_PENNYLANE2
from mqt.core.plugins.pennylane.exceptions import PennyLaneConfigurationError as ConfigurationError
from mqt.core.plugins.pennylane.exceptions import PennyLaneTranslationError as TranslationError
from mqt.core.plugins.pennylane.exceptions import PennyLaneValidationError as ValidationError
from mqt.core.plugins.pennylane.job import PennyLaneJob, PreparedTape
from mqt.core.plugins.qdmi_batch import submit_batches, validate_limit
from mqt.core.qdmi import Device as QDMIDeviceHandle
from mqt.core.qdmi.builtin_driver import open_device

if TYPE_CHECKING or _USE_PENNYLANE2:
    import pennylane2 as qp
    from pennylane2.core import QuantumScript, Transform
    from pennylane2.devices import Device
    from pennylane2.devices.capabilities import OperatorProperties
    from pennylane2.devices.preprocess import decompose, device_resolve_dynamic_wires
    from pennylane2.wires import Wires
else:
    import pennylane as qp
    from pennylane.devices import Device
    from pennylane.devices.capabilities import OperatorProperties
    from pennylane.devices.preprocess import decompose, device_resolve_dynamic_wires
    from pennylane.tape import QuantumScript
    from pennylane.transforms.core import Transform
    from pennylane.wires import Wires

if TYPE_CHECKING:
    from collections.abc import Generator, Hashable, Iterable, Iterator, Sequence

    from pennylane2.core.qscript import QuantumScriptOrBatch
    from pennylane2.core.shots import Shots
    from pennylane2.devices import ExecutionConfig
    from pennylane2.typing import PostprocessingFn, Result, ResultBatch

    from mqt.core.mlir import CompilationOptions
    from mqt.core.qdmi import ProgramFormat
    from mqt.core.typing import QDMIJobParameters, QDMISessionParameters

__all__ = ["DDSIMDevice", "QDMIDevice"]


def _finite_shots(tape: QuantumScript) -> Shots:
    """Return the finite shots of a tape.

    Raises:
        PennyLaneValidationError: If the input is not a tape or requests analytic execution.
    """
    if not isinstance(tape, QuantumScript):
        msg = "Expected a PennyLane QuantumScript."
        raise ValidationError(msg)
    shots = tape.shots
    if not shots:
        msg = "QDMI devices require a finite number of shots."
        raise ValidationError(msg)
    return shots


@Transform
def _preprocess_tape(
    tape: QuantumScript, wires: Wires, *, native: frozenset[str], register_equality: bool
) -> tuple[tuple[QuantumScript], PostprocessingFn]:
    """Defer measurements that cannot be recorded on this device.

    Returns:
        The transformed tape and PennyLane's result postprocessor.

    Raises:
        PennyLaneValidationError: For analytic tapes or insufficient wires for deferral.
    """
    _finite_shots(tape)
    mid_measurements = sum(isinstance(op, qp.ops.MidMeasure) for op in tape.operations)
    if not mid_measurements:
        return (tape,), operator.itemgetter(0)
    if native and not any(mp.mv is not None for mp in tape.measurements):
        for op in tape.operations:
            if isinstance(op, qp.ops.MidMeasure) and (op.reset or op.postselect is not None):
                break
            if isinstance(op, qp.ops.Conditional) and (
                op.name not in native or (register_equality and len(op.meas_val.measurements) > 1)
            ):
                break
            if op.name in {"Allocate", "Deallocate"}:
                break
        else:
            return (tape,), operator.itemgetter(0)
    # Deferral appends at most one integer wire per measurement.
    width = len(tape.wires) + mid_measurements
    labels = tape.wires + wires[:width]
    indices = Wires(range(width))
    # Ordered unions give a permutation, so even work wires absent from tape.wires remain distinct.
    source, target = labels + indices, indices + labels
    (mapped,), _ = qp.map_wires(tape, dict(zip(source, target, strict=True)))
    (deferred,), postprocess = qp.defer_measurements(mapped, allow_postselect=False)
    if any(wire >= len(wires) for wire in deferred.wires):
        msg = "Deferred measurements require more wires than the QDMI device exposes."
        raise ValidationError(msg)
    (restored,), _ = qp.map_wires(deferred, dict(zip(target, source, strict=True)))
    return (restored,), postprocess


class QDMIDevice(Device):
    """Execute PennyLane programs on a gate-based QDMI device.

    Args:
        device: Stable ID reported by the QDMI driver or an open QDMI device.
        wires: PennyLane wire labels or number of wires. By default all QDMI
            qubits are exposed as consecutive integer wires.
        session_parameters: Device-session parameters for the MQT Core QDMI driver.
        job_parameters: Provider-specific QDMI job parameter values.
        reservation_id: Existing provider reservation for all jobs on this device.
        seed: Optional unsigned 32-bit base seed. Each program, including each shot-vector copy,
            advances the device stream across eager and compiled calls.
        max_retries: Maximum automatic replacements per failed entry; disabled by default.
        collection_threads: Number of jobs to collect at once. Use more than one only if the
            device supports concurrent calls on distinct jobs in one session and custom
            measurements can process samples concurrently.
        program_format: Explicit QDMI execution format, or the device default.
        compile_options: Compiler controls for every program, or the defaults.
    """

    config_filepath = str(Path(__file__).with_name("capabilities.toml"))
    _warned_catalyst_version = False

    @staticmethod
    def get_c_interface() -> tuple[str, str]:
        """Return the Catalyst device factory name and library path.

        Raises:
            PennyLaneConfigurationError: If Catalyst uses an unsupported device ABI.
        """
        installed = Version(version("pennylane-catalyst"))
        supported = SpecifierSet(">=0.16.0b3,<1" if _USE_PENNYLANE2 else ">=0.15,<0.16")
        if not supported.contains(installed, prereleases=True):
            msg = f"Catalyst {installed} has an unsupported device ABI; requires {supported}."
            raise ConfigurationError(msg)
        if installed.release[:2] > (0, 16) and not QDMIDevice._warned_catalyst_version:
            warnings.warn(
                f"pennylane-catalyst {installed} is newer than the tested device interface 0.16. "
                "MQT Core will try it, but an interface change can crash the process. "
                "Report problems at https://github.com/munich-quantum-toolkit/core/issues.",
                UntestedVersionWarning,
                stacklevel=2,
            )
            QDMIDevice._warned_catalyst_version = True
        return "MQTQDMI", mlir.__file__

    def __init__(
        self,
        device: str | QDMIDeviceHandle,
        wires: int | Sequence[Hashable] | None = None,
        *,
        session_parameters: QDMISessionParameters | None = None,
        job_parameters: QDMIJobParameters | None = None,
        reservation_id: str | None = None,
        seed: int | None = None,
        max_retries: int = 0,
        collection_threads: int = 1,
        program_format: ProgramFormat | None = None,
        compile_options: CompilationOptions | None = None,
    ) -> None:
        """Initialize from a stable ID or an open QDMI device.

        Raises:
            PennyLaneConfigurationError: If configuration or requested wires are invalid.
        """
        self._max_retries = validate_limit("max_retries", max_retries, 0, ConfigurationError)
        self._collection_threads = validate_limit("collection_threads", collection_threads, 1, ConfigurationError)
        self.last_job: PennyLaneJob | None = None
        if isinstance(device, str):
            try:
                self._qdmi_device = open_device(device, **(session_parameters or {}))
            except (IndexError, RuntimeError, TypeError, ValueError) as exc:
                msg = f"Failed to open QDMI device '{device}': {exc}"
                raise ConfigurationError(msg) from exc
        elif isinstance(device, QDMIDeviceHandle):
            if bool(session_parameters):
                msg = "session_parameters cannot be used with an already-open QDMI device."
                raise ConfigurationError(msg)
            self._qdmi_device = device
        else:
            msg = "Expected a QDMI device or registered device ID."
            raise ConfigurationError(msg)

        num_qubits = self._qdmi_device.qubits_num()
        resolved_wires: int | Sequence[Hashable] = num_qubits if wires is None else wires
        requested_wires = resolved_wires if isinstance(resolved_wires, int) else len(resolved_wires)
        if requested_wires <= 0:
            msg = "A QDMI PennyLane device requires at least one wire."
            raise ConfigurationError(msg)
        if requested_wires > num_qubits:
            msg = (
                f"QDMI device '{self.device_id}' exposes {num_qubits} qubits, "
                f"but {requested_wires} wires were requested."
            )
            raise ConfigurationError(msg)

        super().__init__(wires=resolved_wires)
        try:
            self._context = Context(
                self._qdmi_device,
                program_format=program_format,
                options=compile_options,
                seed=seed,
                reservation_id=reservation_id,
                custom_parameters=job_parameters,
            )
        except (RuntimeError, TypeError, ValueError) as exc:
            raise ConfigurationError(str(exc)) from exc
        payload = self._context.environment.payload_specification
        branching = next(
            (cap for cap in payload.capabilities if cap.capability_id == mlir.ProgramCapability.FORWARD_BRANCHING), None
        )
        self._register_equality = branching is not None and any(
            limit.constraint_id == "requires-register-equality" for limit in branching.constraints
        )
        if self.capabilities and payload.optional_capabilities_known and branching is not None:
            # PennyLane chooses the device method by default. Keep the class
            # capabilities unchanged for other devices and Catalyst.
            gates = dict(self.capabilities.operations)
            for name in self.capabilities.operations:
                gates[f"Conditional({name})"] = OperatorProperties()
            gates["MidMeasure" if _USE_PENNYLANE2 else "MidMeasureMP"] = OperatorProperties()
            self.capabilities = replace(self.capabilities, operations=gates, supported_mcm_methods=["device"])
        self.device_kwargs = {"context": self._context.id}
        self._submitted_jobs = 0

    @property
    def device_id(self) -> str:
        """Stable ID of the open QDMI device."""
        return self._qdmi_device.id

    @property
    def qdmi_device(self) -> QDMIDeviceHandle:
        """Opened QDMI device used for execution."""
        return self._qdmi_device

    @property
    def submitted_jobs(self) -> int:
        """Number of QDMI jobs submitted by this instance."""
        return self._submitted_jobs

    @override
    def preprocess_transforms(self, execution_config: ExecutionConfig | None = None) -> qp.CompilePipeline:
        """Return transforms for finite shots and the selected measurement method."""
        execution_config = execution_config or self.setup_execution_config()
        pipeline = super().preprocess_transforms(execution_config)
        pipeline.remove(qp.defer_measurements)
        mcm = execution_config.mcm_config
        native: frozenset[str] = frozenset()
        if self.capabilities and not isinstance(mcm, dict) and mcm.mcm_method == "device":
            native = frozenset(self.capabilities.operations)
        pipeline.insert(0, _preprocess_tape(wires=self.wires, native=native, register_equality=self._register_equality))
        pipeline.insert(0, device_resolve_dynamic_wires(wires=self.wires))
        if self.capabilities:
            # PennyLane's default pipeline ignores this capability and always keeps a
            # leading state preparation. Remove this once the pipeline respects it.
            pipeline.add_transform(
                decompose,
                stopping_condition=self.capabilities.supports_operation,
                skip_initial_state_prep=self.capabilities.initial_state_prep,
                name=self.name,
            )
        return pipeline

    def _tape_wires(self, tape: QuantumScript) -> Wires:
        """Select the program wires needed by this tape.

        Returns:
            All device wires for an unqualified measurement, otherwise tape wires.
        """
        return self.wires if any(not measurement.wires for measurement in tape.measurements) else tape.wires

    def _compile(self, tapes: Iterable[QuantumScript]) -> list[PreparedTape]:
        prepared: list[PreparedTape] = []
        active: list[PreparedTape] = []

        # Let the compiler finish earlier tapes before surfacing a producer
        # failure. Only errors from recording or compilation need translation.
        source_error: Exception | None = None

        def source() -> Iterator[QuantumScript]:
            nonlocal source_error
            try:
                yield from tapes
            except (KeyError, RuntimeError, TypeError, ValueError) as exc:
                source_error = exc

        def programs() -> Iterator[mlir.QCProgram]:
            for tape in source():
                shots = _finite_shots(tape)
                entry = PreparedTape(self._tape_wires(tape), tuple(map(copy, tape.measurements)), tuple(shots))
                prepared.append(entry)
                if entry.measurements and (program := record_for_execution(tape, entry.wires)) is not None:
                    active.append(entry)
                    yield program

        target = self._context.environment
        options = self._context.options
        try:
            if options.trace_file is None:
                compiled = mlir.compile_program(programs(), target=target, options=options)
            else:
                compiled = [mlir.compile_program(p, target=target, options=options) for p in programs()]
        except ValidationError:
            raise
        except (KeyError, RuntimeError, TypeError, ValueError) as exc:
            raise TranslationError(str(exc)) from exc
        if source_error is not None:
            raise source_error
        for entry, result in zip(active, compiled, strict=True):
            entry.program = result
        return prepared

    def prepare(self, circuits: QuantumScript | Iterable[QuantumScript]) -> PennyLaneJob:
        """Compile preprocessed tapes without submitting any work.

        Compilation failures raise ``PennyLaneTranslationError``. Exceptions
        from the input iterable propagate unchanged.

        Returns:
            An unsubmitted job with one compiled program per device execution.
            Preparing a job reserves its simulator seeds.

        Raises:
            PennyLaneValidationError: For invalid tapes, analytic shots or tracing multiple tapes.
        """
        single = isinstance(circuits, QuantumScript)
        tapes = (circuits,) if single else circuits
        if self._context.options.trace_file is not None:
            tapes = tuple(islice(tapes, 2))
            if len(tapes) > 1:
                msg = "trace_file requires a single tape."
                raise ValidationError(msg)
        return PennyLaneJob(self, self._compile(tapes), single=single)

    def submit_batches(self, tapes: Iterable[QuantumScript], *, batch_size: int) -> Generator[PennyLaneJob, None, None]:
        """Compile and submit preprocessed tapes in order.

        Args:
            tapes: Finite-shot tapes consumed once.
            batch_size: Maximum tapes per SDK job before shot expansion. The first
                tape's shot count guides sizing. Mixed counts may split further.

        Yields:
            Submitted jobs. Advancing it may prepare one batch
            ahead. Keep each job as it arrives. Later failures leave earlier
            jobs running, and a submission error retains its job on ``last_job``.

        Raises:
            PennyLaneValidationError: For invalid tapes, analytic shots or a single trace file for the stream.
        """
        if self._context.options.trace_file is not None:
            msg = "trace_file requires a single tape. Use prepare() to trace it."
            raise ValidationError(msg)
        batch_size = validate_limit("batch_size", batch_size, 1)
        self.last_job = None
        source = iter(tapes)
        try:
            first = next(source)
        except StopIteration:
            return
        shots = _finite_shots(first)
        if batch_size > 1 and not shots.has_partitioned_shots:
            batch_size = self._context.suggest_batch_size(batch_size, shots.total_shots)
        yield from submit_batches(
            self,
            chain((first,), source),
            batch_size,
            self._compile,
            lambda prepared: PennyLaneJob(self, prepared, single=False),
        )

    def submit(
        self,
        circuits: QuantumScript | Iterable[QuantumScript],
        execution_config: ExecutionConfig | None = None,
    ) -> PennyLaneJob:
        """Submit preprocessed tapes without waiting for their results.

        Accepted handles are available through the returned job's ``submissions``.
        Submission failures retain the job on ``last_job``; uncertain
        submissions are never retried automatically.

        Returns:
            The submitted batch, with the same result shape as ``execute()``.
        """
        self.last_job = None
        del execution_config
        job = self.prepare(circuits)
        self.last_job = job
        job.submit()
        return job

    @override
    def execute(
        self,
        circuits: QuantumScriptOrBatch,
        execution_config: ExecutionConfig | None = None,
    ) -> Result | ResultBatch:
        """Submit preprocessed tapes and collect their ordered results.

        Returns:
            One result for every preprocessed input tape.
        """
        if not isinstance(circuits, QuantumScript) and not circuits:
            self.last_job = None
            return ()
        return self.submit(circuits, execution_config).result()


class DDSIMDevice(QDMIDevice):
    """PennyLane entry point for MQT Core's local DDSIM QDMI device.

    Args:
        wires: PennyLane wire labels or number of wires. A positive width also
            sets the simulator session width.
        num_qubits: Simulator capacity. Defaults to the number of wires, or the configured width if wires are omitted.
        max_workers: Worker limit. Zero selects automatic concurrency.
        seed: Optional unsigned 32-bit base seed for the device stream.
        max_retries: Maximum automatic replacements per failed entry; disabled by default.
        collection_threads: Number of jobs to collect concurrently. Independent of simulator workers.
        compile_options: Compiler controls for every program, or the defaults.
    """

    def __init__(
        self,
        wires: int | Sequence[Hashable] | None = None,
        *,
        num_qubits: int | None = None,
        max_workers: int = 0,
        seed: int | None = None,
        max_retries: int = 0,
        collection_threads: int = 1,
        compile_options: CompilationOptions | None = None,
    ) -> None:
        """Open a DDSIM session sized for the requested wires.

        Raises:
            PennyLaneConfigurationError: If the simulator configuration is invalid.
        """
        if num_qubits is None and wires is not None:
            num_qubits = wires if isinstance(wires, int) else len(wires)
        try:
            device = ddsim.open_device(num_qubits)
            parameters = ddsim.job_parameters(max_workers=max_workers)
        except (IndexError, RuntimeError, ValueError) as exc:
            raise ConfigurationError(str(exc)) from exc
        super().__init__(
            device=device,
            wires=wires,
            job_parameters=parameters,
            seed=seed,
            max_retries=max_retries,
            collection_threads=collection_threads,
            compile_options=compile_options,
        )
