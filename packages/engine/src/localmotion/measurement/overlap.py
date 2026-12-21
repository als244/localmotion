"""Enrich saved compute measurements with independently measured collective overlap."""

import os
from collections.abc import Callable, Mapping, Sequence
from contextlib import ExitStack
from time import perf_counter
from typing import Any

import torch
import torch.distributed as dist

from localmotion.artifacts._values import digest, plain
from localmotion.artifacts.device import require_compiled_device
from localmotion.artifacts.measured_program import MeasuredProgram
from localmotion.artifacts.measurements import Measurements, TaskMeasurement
from localmotion.artifacts.program import Program
from localmotion.artifacts.tasks import stage_jobs
from localmotion.communication.binding.backend import shared_backend_setup
from localmotion.communication.binding.groups import GroupBindings
from localmotion.communication.info import CommunicationInfo
from localmotion.communication.overlap import OverlapRoute, overlap_routes
from localmotion.communication.requests import collective_requests
from localmotion.diagnostics.progress import event
from localmotion.operator_preparation.lifecycle import LoadedPreparations
from localmotion.pytorch.accelerator import resolve_device
from localmotion.pytorch.failures import device_exhausted
from localmotion.pytorch.task_inputs import prepare_inputs
from localmotion.pytorch.toolchain import build_setup
from localmotion.resources.description import resource_groups
from localmotion.resources.preparation import prepare_resources
from localmotion.schema import TASK_FORM_KEY
from localmotion.task.measurement_options import MeasurementOptions

from .cache_identity import task_identities
from .overlap_cache import OverlapMeasurementCache
from .overlap_probe import (
    ProbeBaselines,
    ProbeWorkspace,
    measure_route,
    task_collective_count,
)
from .overlap_selection import planned_routes, selected_routes
from .overlap_statistics import observed_cost
from .session import MeasurementSession


def _probe_identity(
    program: Program,
    routes: Sequence[OverlapRoute],
    jobs: Sequence[Mapping[str, Any]],
    *,
    stages: Sequence[int] | None,
    trials: int | None,
) -> str:
    # Structural form keys precede rank-local kernel finalization. Workers
    # probe the same task/transfer sequence, but may select different binaries
    # for a form. Exact local binaries remain part of task_identities and the
    # returned TaskMeasurement, so measurements never qualify another implementation.
    return digest(
        {
            "resources": {k: v.to_dict() for k, v in program.resources.items()},
            "forms": [
                definition.measurement_key for definition in program.task_definitions
            ],
            "jobs": plain(jobs),
            "setup": plain(program.setup),
            "routes": [
                (
                    route.timing_class,
                    route.bytes,
                    route.standalone,
                    route.occurrences,
                    [r.to_dict() for r in route.requests],
                )
                for route in routes
            ],
            "stages": None if stages is None else list(stages),
            "trials": trials,
        }
    )


def measure_overlap(
    measured_program: MeasuredProgram,
    communication_info: CommunicationInfo,
    *,
    device: str | torch.device = "cuda",
    rank_map: Mapping[int, int] | None = None,
    stages: Sequence[int] | None = None,
    inputs: Mapping[str, Sequence[Any]] | None = None,
    trials: int | None = None,
    cache: OverlapMeasurementCache | None = None,
) -> Measurements:
    """Measure each task's progress while sharded collectives overlap it.

    Time a task alone, a collective alone and both together. Automatic
    probes prioritize frequently used, expensive task forms and payloads for
    provider programs and standalone collectives. They choose up to four
    forward and four backward forms and two payloads per operation for
    transfers and standalone tasks separately. Ordinary transfer probes
    cover up to ten message sizes per class. Merge the returned overlay into
    ``measured_program.measurements`` and call `apply_measurements` before
    planning. The isolated timings and memory stay as they were.
    Every worker calls it after `measure_communication`,
    following rendezvous at the Program's world size. Provider resources use
    separate process groups and run as part of the actual timed task. Tasks
    with their own observed framework collectives, routes that do not fit,
    and unsupported samples remain uncalibrated. If a worker runs out of memory
    allocating or warming a probe, all workers omit that buffer size and try
    smaller transfers. Errors in timed trials still propagate.
    A Program without collective routes gets an empty overlay. Workers must
    agree on task and route order.

    Parameters
    ----------
    measured_program : MeasuredProgram
        The Program with its isolated task measurements.
    communication_info : CommunicationInfo
        The collective calibration, measured with this backend setup.
    device : str or torch.device, default "cuda"
        This worker's GPU, the one the Program was compiled for.
    rank_map : mapping of int to int, optional
        Launcher rank to logical rank, for every worker.
    stages : sequence of int, optional
        Indices of the stages to measure. Specifying stages or a trial count
        disables automatic form and payload prioritization.
    inputs : mapping of str to sequence, optional
        Flat task arguments by measurement key, instead of generated ones.
        Disables cache reuse on every worker.
    trials : int, optional
        Paired trials per measurement. By default three when their predicted
        work fits in 100 ms, otherwise one; one trial estimates progress, not
        its repeatability.
    cache : OverlapMeasurementCache, optional
        Overlap measurements shared across candidates and processes.

    Returns
    -------
    Measurements
        The overlay: ``overlap_costs`` for each measured task form, with the
        evidence in each measurement's and the collection's
        ``metadata["overlap_calibration"]``.

    Raises
    ------
    ValueError
        If ``trials`` is not a positive integer, the Program was built for
        another GPU or toolchain, the rendezvous world size differs from the
        Program's, or the backend setup differs from ``communication_info``'s.
    RuntimeError
        If PyTorch's native allocator is not in use.
    """
    program = measured_program.program
    result = Measurements(setup=plain(program.setup))
    routes = overlap_routes(program, communication_info)
    if not routes:
        result.metadata["overlap_calibration"] = {
            "status": "no_collective_transfers",
            "measured_tasks": 0,
        }
        return result
    requests = collective_requests(program, None)
    target, failure, identity = None, None, ""
    jobs: list[dict[str, Any]] = []
    automatic = None
    try:
        if trials is not None and (type(trials) is not int or trials < 1):
            raise ValueError("overlap trials must be a positive integer or None")
        target = resolve_device(device)
        assert target.index is not None
        require_compiled_device(program, target.index)
        if plain(program.setup) != build_setup(target):
            raise ValueError("overlap device/toolchain differs from the saved Program")
        if torch.cuda.memory.get_allocator_backend() != "native":
            raise RuntimeError(
                "overlap measurement requires the native PyTorch allocator"
            )
        count = 1 if program.parallelism is None else program.parallelism.world_size
        if not dist.is_initialized() or dist.get_world_size() != count:
            raise ValueError(
                "overlap measurement needs rendezvous at the Program world size"
            )
        jobs = list(stage_jobs(program, stages))
        if stages is None and trials is None:
            automatic = planned_routes(measured_program, routes)
        identity = _probe_identity(program, routes, jobs, stages=stages, trials=trials)
    except Exception as error:
        if not dist.is_initialized():
            raise
        failure = str(error)
    groups = GroupBindings(
        # Communication must agree even when local compute shapes/targets do
        # not. The latter cannot use this paired probe: local task deduplication
        # could skip different collective calls. Keep the ordinary conservative
        # cost model instead of inventing overlap evidence or weakening the
        # execution family's separate collective-order admission.
        identity=digest(
            {
                "requests": [request.to_dict() for request in requests],
                "stages": None if stages is None else list(stages),
                "trials": trials,
            }
        ),
        groups=[r.ranks for r in requests],
        rank_map=rank_map,
        topology=communication_info.topology,
        backend="nccl",
        startup_error=failure,
    )
    try:
        assert target is not None
        identities = groups.gather(identity)
        if any(value != identity for value in identities):
            result.metadata["overlap_calibration"] = {
                "status": "different_worker_tasks_not_probed",
                "measured_tasks": 0,
                "rank_probe_identities": identities,
                "reason": "local task shapes, targets or probe routes differ",
            }
            return result
        backend = shared_backend_setup(groups, requests, device_ordinal=target.index)
        expected = plain(communication_info.metadata.get("backend_setup", {}))
        # A calibration can contain more groups than this candidate uses.
        expected["groups"] = {
            k: expected.get("groups", {}).get(k) for k in backend["groups"]
        }
        if backend != expected:
            raise ValueError(
                "overlap backend differs from CommunicationInfo; "
                "recalibrate communication"
            )
        with (
            torch.cuda.device(target),
            torch.no_grad(),
            torch.random.fork_rng(devices=[target]),
            ExitStack() as cleanup,
        ):
            prepared_at = perf_counter()
            preparations = LoadedPreparations(target)
            cleanup.callback(preparations.close)
            cleanup.callback(torch.cuda.synchronize, target)
            session = _OverlapSession(
                measured_program,
                routes,
                target,
                inputs or {},
                groups,
                preparations,
                trials=trials,
                cache=cache,
                communication_reserve_bytes=communication_info.fixed_device_bytes or 0,
            )
            if automatic is not None:
                session.select(jobs, automatic)
            session.reuse_overlaps(jobs, backend)
            # Cached observations require no provider buffers or warmup. All
            # ranks have agreed on exactly the same set of jobs and cache hits.
            if any(
                component[TASK_FORM_KEY] not in session.measurements.tasks
                for job in jobs
                for side, component in job.items()
                if side != "stage"
            ):
                cleanup.enter_context(prepare_resources(program, target, rank_map))
                cleanup.callback(torch.cuda.synchronize, target)
                preparations.add(program, tuple(program.executables))
            prepared_seconds = perf_counter() - prepared_at
            jobs_at = perf_counter()
            for job in jobs:
                if "optimizer" in job or "gradient" in job:
                    component = job.get("optimizer", job.get("gradient"))
                    assert component is not None
                    key = component[TASK_FORM_KEY]
                    if key not in session.measurements.tasks:
                        torch.cuda.empty_cache()
                        arguments = prepare_inputs(
                            program, key, target, supplied=session.inputs.get(key)
                        )
                        session.measure(key, arguments)
                        del arguments
                else:
                    session.pair(job)
            result = session.measurements
            for skipped in session.skipped:
                del result.tasks[skipped]
            jobs_seconds = perf_counter() - jobs_at
            result.metadata["overlap_calibration"] = {
                "status": "complete",
                "source": "independent task/collective/paired trials; NCCL work events",
                "routes": [
                    {
                        "timing_class": r.timing_class,
                        "bytes": r.bytes,
                        "requests": [request.to_dict() for request in r.requests],
                    }
                    for r in routes
                ],
                "measured_tasks": sum(
                    bool(row.overlap_costs) for row in result.tasks.values()
                ),
                "attempted_tasks": len(result.tasks),
                "sampling_skipped": session.skipped,
                "selected_pairs": sum(
                    len(session.for_task(key)) for key in result.tasks
                ),
                "sampling": {"trials": trials, "automatic_three_trial_budget_ms": 100},
                "cache": {
                    "hits": session.cache_hits,
                    "misses": session.cache_misses,
                },
                "wall_times_per_rank": groups.gather(
                    {
                        "preparation_seconds": prepared_seconds,
                        "jobs_seconds": jobs_seconds,
                        "probes_seconds": session.probe_seconds,
                        "inputs_and_dispatch_seconds": jobs_seconds
                        - session.probe_seconds,
                    }
                ),
                "rank_aggregation": (
                    "minimum supported progress rate; missing ranks recorded"
                ),
                "limits": (
                    "pairwise NCCL interference with the whole task, including "
                    "provider work. Host DMA and intra-task phases are not separated."
                ),
            }
            return result
    finally:
        groups.close()


def _warm_probe(
    size: int,
    invoke: Callable[[], Any],
    stream: torch.cuda.Stream,
    groups: GroupBindings,
    cleanup: ExitStack,
    timing: dict[str, float],
) -> tuple[ProbeWorkspace | None, bool]:
    """Agree on buffer allocation and untimed warmup before issuing any probes."""
    with ExitStack() as attempt:
        before = perf_counter()
        workspace, failure = None, None
        try:
            workspace = ProbeWorkspace(size, stream)
            attempt.callback(workspace.close)
        except Exception as error:
            if not device_exhausted(error):
                failure = str(error)
        groups.check(failure)
        allocated = all(groups.gather(workspace is not None))
        timing["buffer_seconds"] = timing.get("buffer_seconds", 0.0) + (
            perf_counter() - before
        )
        if not allocated:
            return None, False

        before = perf_counter()
        count = None
        try:
            count = task_collective_count(invoke, stream)
        except Exception as error:
            if not device_exhausted(error):
                failure = str(error)
        groups.check(failure)
        counts = groups.gather(count)
        timing["warmup_seconds"] = timing.get("warmup_seconds", 0.0) + (
            perf_counter() - before
        )
        if any(counts):
            return None, True
        if None in counts:
            # An allocation failure can interrupt the warmup before its sync.
            stream.synchronize()
            return None, False
        cleanup.enter_context(attempt.pop_all())
        return workspace, False


class _OverlapSession(MeasurementSession):
    def __init__(
        self,
        measured: MeasuredProgram,
        routes: tuple[OverlapRoute, ...],
        device: torch.device,
        inputs: Mapping[str, Sequence[Any]],
        groups: GroupBindings,
        preparations: LoadedPreparations,
        *,
        trials: int | None = None,
        cache: OverlapMeasurementCache | None = None,
        communication_reserve_bytes: int = 0,
    ) -> None:
        super().__init__(
            measured.program,
            device,
            inputs,
            MeasurementOptions(conditioning_seconds=0, measurement_seconds=0),
            groups=groups,
            preparations=preparations,
        )
        self.baseline, self.routes = measured.task_measurements, routes
        self.trials = trials
        self.skipped: list[str] = []
        self.probe_baselines = ProbeBaselines()
        self.probe_seconds = 0.0
        self.communication_reserve_bytes = communication_reserve_bytes
        self.overlap_cache = cache
        self.route_identities: dict[tuple[str, str, int], dict[str, Any]] = {}
        self.cached_routes: dict[tuple[str, str, int], dict[str, Any]] = {}

        self.selection: dict[str, tuple[OverlapRoute, ...]] | None = None

    def for_task(self, key: str) -> tuple[OverlapRoute, ...]:
        return self.routes if self.selection is None else self.selection[key]

    def select(
        self, jobs: Sequence[Mapping[str, Any]], planned: tuple[OverlapRoute, ...]
    ) -> None:
        assert self.groups is not None
        durations = self.groups.gather(
            {k: row.duration_seconds or 0.0 for k, row in self.baseline.items()}
        )
        self.selection = selected_routes(
            jobs,
            self.routes,
            {k: max(worker[k] for worker in durations) for k in durations[0]},
            provider_groups=bool(resource_groups(self.program.resources)),
            active={task.measurement_id for task in self.program.tasks},
            planned=planned,
        )
        signature = digest(
            {
                key: [(r.timing_class, r.bytes) for r in routes]
                for key, routes in self.selection.items()
            }
        )
        if len(set(self.groups.gather(signature))) != 1:
            raise ValueError("workers selected different overlap routes")
        # Mark skipped forms before preparing inputs. MeasurementSession.pair
        # still replays the exact forward when a selected backward needs it.
        for key, routes in self.selection.items():
            if not routes:
                self.skipped.append(key)
                self._record(key, [], "outside_sample")

    def reuse_overlaps(
        self, jobs: Sequence[Mapping[str, Any]], backend: Mapping[str, Any]
    ) -> None:
        """Agree on identical evidence before any rank skips a collective."""
        assert self.groups is not None
        cache = self.overlap_cache
        if not all(self.groups.gather(cache is not None and not self.inputs)):
            self.groups.check(
                "required overlap cache unavailable or explicit inputs disable reuse"
                if cache is not None and cache.policy.require_hit
                else None
            )
            self.overlap_cache = None
            return
        assert cache is not None
        environment = {
            "allocator_config": os.environ.get(
                "PYTORCH_ALLOC_CONF", os.environ.get("PYTORCH_CUDA_ALLOC_CONF")
            ),
            "streams": self.streams.description,
            "rank_assignment": self.groups.assignment.logical_by_worker,
            "topology": self.groups.topology,
            "backend": plain(backend),
        }
        identities = task_identities(
            self.program, jobs, options=None, environment=environment
        )
        for key, identity in identities.items():
            task = {"digest": digest(identity), "environment": environment}
            for route in self.for_task(key):
                self.route_identities[key, route.timing_class, route.bytes] = {
                    "protocol": "concurrent-group-baselines/v5",
                    "task": task,
                    "route": {
                        "timing_class": route.timing_class,
                        "bytes": route.bytes,
                        "requests": [r.to_dict() for r in route.requests],
                    },
                    "trials": self.trials,
                    "automatic_three_trial_budget_ms": 100,
                }
        hits, failure = {}, None
        try:
            for item, identity in self.route_identities.items():
                if (record := cache.get(identity)) is not None:
                    hits[item] = record
        except Exception as error:
            failure = str(error)
        self.groups.check(failure)
        # A partial, stale or different per-node cache cannot cause ranks to
        # issue different probe sequences. Comparing evidence digests also
        # prevents rank-dependent planner costs after a concurrent refresh.
        accepted = set((item, digest(row)) for item, row in hits.items())
        accepted.intersection_update(*map(set, self.groups.gather(sorted(accepted))))
        self.cached_routes = {item: hits[item] for item, _ in accepted}
        failure = None
        try:
            for item, identity in self.route_identities.items():
                token = digest(identity)
                if item in self.cached_routes:
                    self.cache_hits.append(token)
                else:
                    self.cache_misses.append(token)
                    cache.policy.refuse_miss("overlap measurement", token)
        except Exception as error:
            failure = str(error)
        self.groups.check(failure)
        for key in identities:
            rows = [
                self.cached_routes.get((key, r.timing_class, r.bytes))
                for r in self.for_task(key)
            ]
            if rows and all(row is not None for row in rows):
                self._record(key, [row for row in rows if row is not None], "cached")

    def _record(
        self,
        key: str,
        evidence: list[dict[str, Any]],
        status: str,
        wall: list[dict[str, float]] | None = None,
    ) -> None:
        self.measurements.tasks[key] = TaskMeasurement(
            compatibility_digest=self.baseline[key].compatibility_digest,
            overlap_costs=tuple(
                cost for row in evidence if (cost := observed_cost(row)) is not None
            ),
            metadata={
                "overlap_calibration": {
                    "status": status,
                    "observations": evidence,
                    "wall_times_per_rank": [] if wall is None else wall,
                }
            },
        )

    def measure(self, key: str, arguments: Sequence[Any]) -> None:
        if key in self.measurements.tasks:
            return
        assert self.groups is not None
        baseline = self.baseline[key]
        assert (
            baseline.duration_seconds is not None
            and baseline.workspace_bytes is not None
        )
        stream = self.streams[key]
        evidence = [
            self.cached_routes[key, route.timing_class, route.bytes]
            for route in self.for_task(key)
            if (key, route.timing_class, route.bytes) in self.cached_routes
        ]
        pending = [
            route
            for route in self.for_task(key)
            if (key, route.timing_class, route.bytes) not in self.cached_routes
        ]
        timing: dict[str, float] = {}
        started = perf_counter()
        with torch.cuda.stream(stream), ExitStack() as cleanup:
            function = self.function(key)
            timing["restore_seconds"] = perf_counter() - started

            def invoke() -> Any:
                return function(*arguments)

            communicating = any(self.groups.gather(bool(baseline.resource_phases)))
            if not communicating:
                before = perf_counter()
                # Release unrelated cached workspaces once, before conditioning.
                # Flushing after warmup makes the first timed task pay for CUDA
                # allocation/mapping again and biases the isolated baseline.
                torch.cuda.empty_cache()
                free, _ = torch.cuda.mem_get_info(self.device)
                # The first real collective can still initialize NCCL-owned
                # memory; task warmup can also retain declared lazy allocations.
                # Reserve their observed bounds before allocating the arena.
                retained = sum(baseline.metadata.get("warmup_persistent_bytes", ()))
                spare = min(
                    self.groups.gather(
                        free
                        - baseline.workspace_bytes
                        - retained
                        - self.communication_reserve_bytes
                        - (32 << 20)
                    )
                )
                timing["admission_seconds"] = perf_counter() - before
                while True:
                    admitted = []
                    for route in pending:
                        if spare < route.buffer_bytes:
                            evidence.append(
                                {
                                    "timing_class": route.timing_class,
                                    "bytes": route.bytes,
                                    "status": "insufficient_device_memory",
                                }
                            )
                        else:
                            admitted.append(route)
                    if not admitted:
                        break
                    size = max(route.buffer_bytes for route in admitted)
                    workspace, communicating = _warm_probe(
                        size, invoke, stream, self.groups, cleanup, timing
                    )
                    if workspace is not None or communicating:
                        break
                    # The live-byte bound cannot predict allocator fragmentation.
                    # Drop this size on every rank and retry the next real size.
                    # Never retry or clear the allocator inside a timed trial.
                    event(
                        f"Overlap {key[:12]} skipped {size / (1 << 20):,.2f} MiB "
                        "buffer after device allocation failure during setup"
                    )
                    pending, spare = admitted, size - 1
                    torch.cuda.empty_cache()
                for route in admitted if not communicating else ():
                    assert workspace is not None
                    before = perf_counter()
                    observation = measure_route(
                        invoke,
                        stream,
                        round(baseline.duration_seconds * 1e9),
                        route,
                        self.groups,
                        workspace=workspace,
                        baselines=self.probe_baselines,
                        task_key=key,
                        trials=self.trials,
                    )
                    peers = self.groups.gather(observation)
                    if any(peer.get("gate_expired") for peer in peers):
                        for peer in peers:
                            peer["rates"] = None
                            peer["status"] = "gate_timeout"
                    supported = [
                        row["rates"] for row in peers if row["rates"] is not None
                    ]
                    row = {
                        "timing_class": route.timing_class,
                        "bytes": route.bytes,
                        "status": "measured"
                        if supported
                        else "unidentifiable_or_unstable",
                        "per_rank": peers,
                    }
                    evidence.append(row)
                    failure = None
                    if self.overlap_cache is not None:
                        try:
                            self.overlap_cache.put(
                                self.route_identities[
                                    key, route.timing_class, route.bytes
                                ],
                                row,
                                persist=self.groups.logical_rank == 0,
                            )
                        except Exception as error:
                            failure = str(error)
                    self.groups.check(failure)
                    timing["routes_seconds"] = timing.get("routes_seconds", 0) + (
                        perf_counter() - before
                    )
        timing["total_seconds"] = perf_counter() - started
        self.probe_seconds += timing["total_seconds"]
        self._record(
            key,
            evidence,
            "task_contains_collectives" if communicating else "complete",
            self.groups.gather(timing),
        )
