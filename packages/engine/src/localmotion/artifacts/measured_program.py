"""Compute measurements and memory evidence; communication is priced during planning."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from functools import cached_property
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, ClassVar

from localmotion.communication.memory import collective_memory
from localmotion.communication.task_costs import task_collective_cost, task_collectives
from localmotion.ir import LocalMotionProgram, TaskCost, TaskResourcePhase
from localmotion.serialization.sharing import shared_writer, writing_metadata

from ._values import digest, freeze, nonnegative_int, plain, renamed_field
from .archive import Artifact
from .measurements import Measurements, TaskMeasurement
from .program import Program

if TYPE_CHECKING:
    from localmotion.communication.info import CommunicationInfo


@dataclass(frozen=True)
class MeasuredProgram(Artifact):
    """A Program with a measurement for each task form, ready to plan.

    `apply_measurements` returns one, and ``MeasuredProgram.load`` reads a saved
    one. It can be planned against any budgets, communication costs and
    supported orderings. It is read-only: editing the `Measurements` it came from
    changes nothing.

    Attributes
    ----------
    program : Program
        The measured Program.
    task_measurements : mapping of str to TaskMeasurement
        One measurement per measurement key of the Program. A collective task's
        timing comes from `CommunicationInfo` during planning instead.
    setup : mapping
        The setup the measurements were measured on.
    fixed_device_bytes : int
        Device memory the worker needs outside the execution pool, in bytes,
        before communication and spill pool reservations.
    metadata : mapping
        The measurements' metadata, such as ``external_headroom_bytes``, the
        headroom included in ``fixed_device_bytes``.
    """

    artifact_kind: ClassVar[str] = "measured_program"
    _previous_kinds = ("profiled_program",)
    program: Program
    task_measurements: Mapping[str, TaskMeasurement]
    setup: Mapping[str, Any]
    fixed_device_bytes: int
    metadata: Mapping[str, Any]

    def __post_init__(self) -> None:
        nonnegative_int(self.fixed_device_bytes, "fixed_device_bytes")
        headroom = self.metadata.get("external_headroom_bytes", 0)
        nonnegative_int(headroom, "external_headroom_bytes")
        if headroom > self.fixed_device_bytes:
            raise ValueError("worker headroom exceeds fixed device overhead")
        external = self.metadata.get("external_device_bytes")
        if external is not None:
            nonnegative_int(external, "external_device_bytes")
            if external + headroom > self.fixed_device_bytes:
                raise ValueError("external baseline and headroom exceed fixed overhead")
        if set(self.task_measurements) != {
            d.measurement_key for d in self.program.task_definitions
        }:
            raise ValueError(
                "applied measurements must cover exactly the Program task forms"
            )
        communication = task_collectives(self.program)
        for key, measurement in self.task_measurements.items():
            if key in communication and (
                measurement.duration_seconds is not None
                or measurement.resource_phases
                or measurement.overlap_costs
            ):
                raise ValueError(
                    f"{key}: collective timing belongs to CommunicationInfo"
                )
            if key not in communication and (
                measurement.workspace_bytes is None
                or measurement.duration_seconds is None
            ):
                raise ValueError(f"incomplete applied measurement: {key}")
        object.__setattr__(
            self, "task_measurements", MappingProxyType(dict(self.task_measurements))
        )
        object.__setattr__(self, "setup", freeze(self.setup))
        object.__setattr__(self, "metadata", freeze(self.metadata))

    @property
    def measurements(self) -> Measurements:
        """An editable copy of the measurements; editing it changes nothing here."""
        return Measurements(
            setup=plain(self.setup),
            tasks=dict(self.task_measurements),
            fixed_device_bytes=self.fixed_device_bytes,
            metadata=plain(self.metadata),
        )

    @cached_property
    def digest(self) -> str:
        """SHA-256 hex digest of the Program and its measurements."""
        with writing_metadata():
            return digest(self._to_dict(copy_metadata=False))

    @property
    def estimated_memory(self) -> tuple[str, ...]:
        """What has estimated rather than measured memory.

        ``"fixed device overhead"`` and measurement keys; a Plan is
        simulation-only unless this is empty.
        """
        result: list[str] = []
        if self.metadata.get("memory_kind", "estimated") == "estimated":
            result.append("fixed device overhead")
        for key, item in self.task_measurements.items():
            if item.workspace_bytes is None:
                continue  # Explicit communication memory is bound during planning.
            if item.metadata.get("memory_kind", "estimated") == "estimated":
                result.append(key)
        return tuple(result)

    def _compute_measurements(
        self, isolated_ns: Mapping[tuple[str, int], float] | None = None
    ) -> tuple[TaskCost, ...]:
        """Validate supplied timing, without assigning placeholder collective costs."""
        from localmotion.measurement.overlap_statistics import price_standalone_overlap

        definitions = {
            item.measurement_key: item for item in self.program.task_definitions
        }
        measurements = []
        for key, item in self.task_measurements.items():
            if item.duration_seconds is None:
                continue  # Framework communication is priced only during planning.
            assert item.workspace_bytes is not None
            measurements.append(
                TaskCost(
                    key,
                    round(item.duration_seconds * 1e9),
                    item.workspace_bytes,
                    definitions[key].compatibility_digest,
                    item.resource_phases or (),
                    price_standalone_overlap(
                        item.overlap_costs or (),
                        item.metadata.get("overlap_calibration", {}),
                        isolated_ns or {},
                    ),
                )
            )
        return tuple(measurements)

    def _costed_ir(
        self, communication_info: CommunicationInfo | None = None
    ) -> LocalMotionProgram:
        """The single internal representation consumed by search/simulation."""
        from localmotion.communication.overlap import timing_class
        from localmotion.communication.transfers import transfer_collectives

        collectives = []
        isolated_ns = {}
        requests_by_key = task_collectives(self.program)
        transfers = (
            set(transfer_collectives(self.program.bindings).values())
            if requests_by_key
            else set()
        )
        definitions = {
            item.measurement_key: item for item in self.program.task_definitions
        }
        for key, requests in requests_by_key.items():
            if communication_info is None:
                raise ValueError("explicit collective tasks require CommunicationInfo")
            cost = task_collective_cost(
                requests, communication_info, self.program.setup
            )
            measurement = self.task_measurements[key]
            workspace, _ = collective_memory(
                requests,
                communication_info,
                self.program.setup,
                fallback_bytes=measurement.workspace_bytes,
                fallback_kind=measurement.metadata.get("memory_kind", "estimated"),
            )
            route = timing_class(requests, communication_info)
            if cost.source == "measurement" and requests not in transfers:
                isolated_ns[route, cost.transfer_bytes] = cost.duration_seconds * 1e9
            collectives.append(
                TaskCost(
                    key,
                    round(cost.duration_seconds * 1e9),
                    workspace,
                    definitions[key].compatibility_digest,
                    # Model one ordered queue for framework communication.
                    # Group-specific timing still distinguishes communicators.
                    (
                        TaskResourcePhase(
                            round(cost.duration_seconds * 1e9),
                            "sharded_collectives",
                            route,
                            cost.transfer_bytes,
                            copy_overlap=cost.copy_overlap,
                        ),
                    ),
                )
            )
        from localmotion.planning.workspace import transient_output_workspace

        compute = self._compute_measurements(isolated_ns)
        if communication_info is not None and communication_info._timing_scenario:
            from localmotion.communication.scenarios import compute_rates

            compute = compute_rates(self.program, communication_info, compute)
        measurements = (*compute, *collectives)
        by_key = {
            measurement.measurement_id: measurement for measurement in measurements
        }
        tasks = []
        transient = self.program.bindings.get("transient_outputs", {})
        manifests = self.program.bindings.get("manifests", {})
        derived = {}
        workspace_costs: dict[tuple[str, tuple[int, ...]], int] = {}
        for task in self.program.tasks:
            leaves = tuple(transient.get(task.task_id, ()))
            identity = task.measurement_id, leaves
            if identity not in workspace_costs:
                # Repeated layers/microbatches have identical form metadata.
                # The selected output leaves can differ, so they are part of
                # the identity; no cache survives this immutable derivation.
                workspace_costs[identity] = transient_output_workspace(
                    leaves,
                    manifests.get(task.measurement_id, {}),
                    self.task_measurements[task.measurement_id].metadata,
                )
            extra = workspace_costs[identity]
            if extra:
                key = f"{task.measurement_id}.workspace_{extra}"
                derived[key] = replace(
                    by_key[task.measurement_id],
                    measurement_id=key,
                    workspace_bytes=by_key[task.measurement_id].workspace_bytes + extra,
                )
                task = replace(task, measurement_id=key)
            tasks.append(task)
        return LocalMotionProgram(
            devices=self.program.devices,
            alias_groups=self.program.alias_groups,
            objects=self.program.objects,
            tasks=tuple(tasks),
            task_alternative_groups=self.program.task_alternative_groups,
            measurements=(*measurements, *derived.values()),
        )

    @shared_writer
    def to_dict(self) -> dict[str, Any]:
        """Return the Program and its measurements as plain data.

        Returns
        -------
        dict
            ``program``, in `Program.to_dict` form, and ``measurements``, in
            `Measurements.to_dict` form.
        """
        return self._to_dict(copy_metadata=True)

    @shared_writer
    def _archive_value(self) -> dict[str, Any]:
        return self._to_dict(copy_metadata=False)

    def _to_dict(self, *, copy_metadata: bool) -> dict[str, Any]:
        # Preserve the immutable metadata's sharing. Building an editable Measurements
        # copy here would thaw, freeze and thaw every shared allocator trace.
        return {
            "program": self.program.to_dict()
            if copy_metadata
            else self.program._archive_value(),
            "measurements": {
                "setup": plain(self.setup) if copy_metadata else self.setup,
                "tasks": {
                    key: record.to_dict() if copy_metadata else record._archive_value()
                    for key, record in self.task_measurements.items()
                },
                "fixed_device_bytes": self.fixed_device_bytes,
                "metadata": plain(self.metadata) if copy_metadata else self.metadata,
            },
        }

    def _archive_payloads(self) -> Mapping[str, bytes]:
        return self.program._archive_payloads()

    @classmethod
    def from_dict(
        cls, value: dict[str, Any], *, payloads: Mapping[str, bytes] | None = None
    ) -> MeasuredProgram:
        """Rebuild a measured Program from `to_dict` data, through `apply_measurements`.

        Parameters
        ----------
        value : dict
            The measured Program, in `to_dict` form.
        payloads : mapping of str to bytes, optional
            The Program's binary payloads, by SHA-256 hex digest.

        Returns
        -------
        MeasuredProgram
            The measured Program.

        Raises
        ------
        ValueError
            If a payload is missing, or the measurements do not apply.
        """
        from localmotion.measurement.apply import apply_measurements

        value = renamed_field(value, "profiles", "measurements")
        return apply_measurements(
            Program.from_dict(value["program"], payloads=payloads),
            Measurements.from_dict(value["measurements"]),
        )
