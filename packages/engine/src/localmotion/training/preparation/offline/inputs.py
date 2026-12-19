"""Use exported cases with the ordinary CPU planner, without workload packages."""

from __future__ import annotations

import zipfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeVar

from localmotion.artifacts._collection_sharing import reading_collection
from localmotion.artifacts.archive import Artifact
from localmotion.artifacts.collection import MEASUREMENT_FORMAT, PhaseCollection
from localmotion.artifacts.measured_program import MeasuredProgram
from localmotion.artifacts.measurements import Measurements
from localmotion.communication.info import CommunicationInfo
from localmotion.training.preparation.capture.failures import PreparationFailure
from localmotion.training.preparation.offline.plans import LocalPlans
from localmotion.training.preparation.planning.requests import PlanningRequest
from localmotion_client import TransferRates
from localmotion_client.protocol.training import ResolvedTraining

T = TypeVar("T", bound=Artifact)

if TYPE_CHECKING:
    from localmotion.training.preparation.offline.sweep import PlanningSweep


@dataclass(frozen=True)
class PlanningInputs:
    """A preparation's exported measurements, for planning without the service.

    ``PlanningInputs.load`` reads the archive `PreparationHandle.export`
    gives. `sweep` replans a grid of budgets and transfer rates; `plan` plans
    selected candidates into a proposal for the service, which still checks
    every capture, input coverage and joint memory admission. Neither needs a
    GPU, the model package or the service.

    Attributes
    ----------
    config : ResolvedTraining
        The preparation's resolved settings.
    sources : mapping of str to MeasuredProgram
        The measured Program of each capture template, by template ID;
        ``sources[key].measurements`` gives an editable copy of its measurements.
    communication : mapping of str to CommunicationInfo
        Each template's communication costs, by template ID.
    requests : mapping of str to PlanningRequest
        Every rank-local planning request, by request ID.
    candidates : mapping of str to tuple of str
        Each candidate's request IDs, by candidate ID.
    descriptions : mapping of str to mapping
        Each candidate's operation, batch, scheduled capacities, build case,
        microbatch count and ordering, by candidate ID.
    failures : mapping of str to PreparationFailure
        Recoverable failures recorded during build or measurement, by template ID.
    """

    config: ResolvedTraining
    sources: Mapping[str, MeasuredProgram]
    communication: Mapping[str, CommunicationInfo]
    requests: Mapping[str, PlanningRequest]
    candidates: Mapping[str, tuple[str, ...]]
    descriptions: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    failures: Mapping[str, PreparationFailure] = field(default_factory=dict)

    @classmethod
    def load(cls, path: str | Path = "measurements.lm") -> PlanningInputs:
        """Read an exported measurement archive.

        Each file in it is checked against the manifest's size and SHA-256
        before it is read.

        Parameters
        ----------
        path : str or pathlib.Path, default "measurements.lm"
            The archive `PreparationHandle.export` gives.

        Returns
        -------
        PlanningInputs
            The exported measurements.

        Raises
        ------
        ValueError
            If the archive is not a supported measurement export, or a file
            differs from the manifest.
        """
        with zipfile.ZipFile(path) as archive, reading_collection():
            files = PhaseCollection(archive, kind=MEASUREMENT_FORMAT, max_files=16384)
            manifest = files.manifest

            def load(key: str, stage: str, kind: type[T]) -> T:
                name = manifest["captures"][key]["files"][stage]
                if name != f"{stage}/{key}.lm":
                    raise ValueError("measurement file differs from its capture")
                with files.open(name) as stream:
                    files.verify(name, stream)
                    stream.seek(0)
                    # Calibrated programs include the allocator trace for every
                    # token chunk. Communication records are much smaller.
                    metadata_limit = (512 if kind is MeasuredProgram else 256) << 20
                    return kind.load(
                        stream,
                        max_metadata_bytes=metadata_limit,
                        max_payload_bytes=8 << 30,
                    )

            requests = {
                key: PlanningRequest.from_dict(row)
                for key, row in manifest["planning"]["requests"].items()
            }
            if any(key != row.id for key, row in requests.items()):
                raise ValueError("exported request has an inconsistent identity")
            sources, communication = {}, {}
            for key in {row.use.template for row in requests.values()}:
                sources[key] = load(key, "calibrated", MeasuredProgram)
                communication[key] = load(key, "communication", CommunicationInfo)
            return cls(
                ResolvedTraining.from_dict(manifest["configuration"]),
                sources,
                communication,
                requests,
                {
                    key: tuple(value)
                    for key, value in manifest["planning"]["candidates"].items()
                },
                manifest["planning"].get("descriptions", {}),
                {
                    key: load(key, "failures", PreparationFailure)
                    for key, capture in manifest["captures"].items()
                    if "failures" in capture["files"]
                },
            )

    def sweep(
        self,
        *,
        device_gib: float | Sequence[float] | None = None,
        spill_gib: float | Sequence[float] | None = None,
        transfer_scale: float | Sequence[float] = 1.0,
    ) -> PlanningSweep:
        """Replan every exported candidate over a grid of budgets and transfer rates.

        Each point of the grid runs the ordinary planner again. A transfer
        scale multiplies the fetch and eviction rates, concurrent rates
        included, and leaves compute, latency and collective costs unchanged.
        The results are predictions: an infeasible point stays in the result
        with its reason, and no training runs.

        Parameters
        ----------
        device_gib : float or sequence of float, optional
            Device budgets per worker, in GiB, each positive. By default the
            preparation's.
        spill_gib : float or sequence of float, optional
            Spill budgets per worker, in GiB, each positive. By default the
            preparation's.
        transfer_scale : float or sequence of float, default 1.0
            Factors on the measured transfer rates, each positive.

        Returns
        -------
        PlanningSweep
            One row per grid point and candidate, with its predicted time and
            peaks; its ``write_report`` writes an HTML comparison.

        Raises
        ------
        ValueError
            If a list of values is empty, repeats a value, or holds a value
            out of range. A zero budget is out of range: zero means automatic,
            which only the service can size.
        """
        from localmotion.training.preparation.offline.sweep import sweep

        return sweep(
            self,
            device_gib=device_gib,
            spill_gib=spill_gib,
            transfer_scale=transfer_scale,
        )

    def plan(
        self,
        *,
        config: ResolvedTraining,
        measurements: Mapping[str, Measurements] | None = None,
        communication: Mapping[str, CommunicationInfo] | TransferRates | None = None,
        candidates: Sequence[str] | None = None,
    ) -> LocalPlans:
        """Plan exported candidates into a proposal for the service.

        Budgets, initialization, execution settings and the planner's search
        settings may differ from the preparation's; anything else needs a new
        export. A request with no feasible Plan is kept as rejected, and a
        candidate is selected only when every request it needs has a Plan.
        Nothing missing is measured or estimated.

        Parameters
        ----------
        config : ResolvedTraining
            The resolved settings to plan for, whose preparation reuses the
            exported one.
        measurements : mapping of str to Measurements, optional
            Edited timings by template ID. Defaults to ``sources[key].measurements``.
            Only timings may change, marked ``duration_kind="estimated"`` in
            their metadata.
        communication : TransferRates or mapping of str to CommunicationInfo, optional
            A named timing scenario or edited communication costs by template ID.
            Manual edits can change only rates, latencies and collective
            durations. Mark them
            ``timing_kind="estimated"`` in the metadata.
        candidates : sequence of str, optional
            The candidates to plan, without repeats. By default all.

        Returns
        -------
        LocalPlans
            The selected schedules, without executable code.

        Raises
        ------
        ValueError
            If ``config`` has a zero (automatic) budget, which only the service
            can size, or differs from the export beyond those settings, an
            edit names an unexported template or changes anything else,
            ``candidates`` names an unknown candidate or repeats one, a Plan
            lacks physical memory admission, or no candidate has every Plan
            it needs.
        """
        from localmotion.training.preparation.artifacts.cost_evidence import (
            scenario_costs,
        )
        from localmotion.training.preparation.offline.search import search

        if isinstance(communication, TransferRates):
            communication = scenario_costs(self.communication, communication)
        return search(
            self,
            config=config,
            measurements=measurements,
            communication=communication,
            candidates=candidates,
        ).proposal()
