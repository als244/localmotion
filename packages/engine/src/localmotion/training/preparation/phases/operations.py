"""Resolved component jobs use the ordinary build/profile/calibrate/plan APIs."""

import io
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import suppress
from dataclasses import replace
from functools import partial
from pathlib import Path
from threading import Event, Lock

from localmotion.artifacts.profiled_program import ProfiledProgram
from localmotion.artifacts.program import Program
from localmotion.communication.info import CommunicationInfo
from localmotion.diagnostics.progress import event, logged_phase, phase
from localmotion.orchestration.launch.workers import Workers, workers
from localmotion.training.preparation.artifacts.bundle import TrainingBundle
from localmotion.training.preparation.artifacts.measurement_reuse import REUSE_NAME
from localmotion.training.preparation.capture.allocation_coverage import (
    allocation_coverage,
)
from localmotion.training.preparation.capture.compiled_reuse import (
    reuse_compiled_tasks,
)
from localmotion.training.preparation.capture.groups import capture_groups
from localmotion.training.preparation.capture.templates import TemplateInventory
from localmotion.training.preparation.phases.artifacts import (
    admitted_inventory,
    attempt,
    calibration_at,
    profile_at,
    program_at,
    reused,
)
from localmotion.training.preparation.phases.job import (
    BUNDLE_NAME,
    JOB_NAME,
    PreparationJob,
    load_job,
)
from localmotion.training.preparation.phases.progress import (
    candidate_title,
    describe_candidate,
)
from localmotion.training.preparation.planning.sharing import computation_identity


def _build_parallelism(pending_count: int) -> tuple[int, int]:
    """Return ``(candidate_workers, threads_per_worker)`` for CPU-only build."""
    affinity = max(1, len(os.sched_getaffinity(0)))
    try:
        local_world = max(1, int(os.environ.get("LOCAL_WORLD_SIZE", "1")))
    except ValueError:
        local_world = 1
    cpu_budget = max(1, affinity // local_world)
    raw = os.environ.get("LOCALMOTION_BUILD_WORKERS", "").strip()
    if raw:
        try:
            configured = max(1, int(raw))
        except ValueError:
            configured = 1
        max_workers = min(pending_count, configured)
    else:
        max_workers = min(pending_count, max(1, cpu_budget // 4), 4)
    return max_workers, max(1, cpu_budget // max_workers)


def _run_parallel_candidates(
    root: Path,
    inventory: TemplateInventory,
    pending: list[tuple[int, int, str]],
    group: Workers,
    *,
    max_workers: int,
    threads_per_worker: int,
) -> None:
    """Build independent unfinalized templates across bounded CPU subprocesses."""
    base_env = {
        **os.environ,
        "TORCHINDUCTOR_COMPILE_THREADS": str(threads_per_worker),
        "OMP_NUM_THREADS": str(threads_per_worker),
    }
    rank_map_json = json.dumps(group.rank_map)
    active: set[subprocess.Popen[str]] = set()
    active_lock = Lock()
    cancelled = Event()

    def terminate_active() -> None:
        cancelled.set()
        with active_lock:
            procs = list(active)
        for proc in procs:
            with suppress(OSError):
                proc.terminate()
        for proc in procs:
            with suppress(Exception):
                proc.wait(timeout=5)
            if proc.poll() is None:
                with suppress(OSError):
                    proc.kill()

    def run_one(index: int, total: int, key: str) -> tuple[int, str, bool]:
        if cancelled.is_set():
            raise RuntimeError("parallel candidate build cancelled")
        template = inventory.templates[key]
        title = candidate_title(template, index, total)
        cmd = [
            sys.executable,
            *(("-S",) if sys.flags.no_site else ()),
            "-u",
            "-m",
            "localmotion.training.preparation.phases.build_candidate",
            str(root),
            key,
            str(group.rank),
            rank_map_json,
        ]
        with phase(title) as result:
            describe_candidate(inventory, template)
            proc = subprocess.Popen(
                cmd,
                env=base_env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            )
            with active_lock:
                active.add(proc)
            tail: list[str] = []
            try:
                assert proc.stdout is not None
                for line in proc.stdout:
                    stripped = line.rstrip()
                    if stripped:
                        tail.append(stripped)
                        if len(tail) > 40:
                            del tail[:-40]
                rc = proc.wait()
            finally:
                with active_lock:
                    active.discard(proc)
            if rc != 0:
                detail = "\n".join(tail[-20:])
                raise RuntimeError(
                    f"candidate build {key[:12]} failed (rc={rc}):\n{detail}"
                )
            rejected = (root / "failures" / f"{key}.lm").is_file()
            result.rejected = rejected
            return index, key, rejected

    try:
        with ThreadPoolExecutor(
            max_workers=max_workers, thread_name_prefix="build-cand"
        ) as pool:
            futures = [
                pool.submit(run_one, index, total, key) for index, total, key in pending
            ]
            for future in as_completed(futures):
                future.result()
    except BaseException:
        terminate_active()
        raise


@logged_phase("Build")
def build(directory: str | Path) -> None:
    import torch
    from torch._inductor import config as inductor

    from localmotion.build.finalize import is_finalized
    from localmotion.build.optimizer import reuse_optimizer_captures
    from localmotion.training.preparation.capture.build import build_template

    root, registry, inventory = load_job(directory)
    with workers(inventory.layouts.setup.context.parallelism.world_size) as group:
        groups = capture_groups(inventory)
        reused_programs: dict[str, Program] = {}
        pending: list[tuple[int, tuple[str, ...]]] = []
        for index, peers in enumerate(groups, 1):
            key = peers[group.logical_rank]
            path = root / "programs" / f"{key}.lm"
            existing = reused(path, group, partial(program_at, root, inventory, key))
            if existing is not None:
                reused_programs[key] = existing
            else:
                pending.append((index, peers))

        can_parallelize = (
            len(pending) > 1
            and (root / JOB_NAME).is_file()
            and getattr(build_template, "__module__", None)
            == "localmotion.training.preparation.capture.build"
        )
        max_workers, threads_per_worker = (
            _build_parallelism(len(pending)) if can_parallelize else (1, 1)
        )
        mode = (
            f"up to {max_workers} candidates in parallel "
            f"({threads_per_worker} threads/worker)"
            if max_workers > 1
            else "candidates run sequentially per rank"
        )
        event(
            f"Workers: {group.count} rank(s), {mode}; "
            f"CPU threads: {torch.get_num_threads()}, "
            f"interop: {torch.get_num_interop_threads()}, "
            f"Inductor compiler pool: {inductor.compile_threads}; "
            f"CPU affinity: {len(os.sched_getaffinity(0))}"
        )

        # Preserve reuse sharing for any already-finalized reused candidates.
        for index, peers in enumerate(groups, 1):
            key = peers[group.logical_rank]
            if key not in reused_programs:
                continue
            path = root / "programs" / f"{key}.lm"
            program = reused_programs[key]
            template = inventory.templates[key]
            with phase(candidate_title(template, index, len(groups))):
                describe_candidate(inventory, template)
                if group.count > 1 and all(group.gather(is_finalized(program))):
                    group.gather(None)
                    canonical_path = root / "programs" / f"{peers[0]}.lm"
                    if canonical_path.is_file():
                        canonical = Program.load(canonical_path)
                        shared = reuse_compiled_tasks(program, canonical)
                        if shared is not program:
                            replace(
                                shared,
                                bindings={
                                    **shared.bindings,
                                    "allocation_coverage": allocation_coverage(
                                        inventory.templates[key], shared
                                    ),
                                },
                            ).save(path)

        if max_workers > 1:
            _run_parallel_candidates(
                root,
                inventory,
                [
                    (index, len(groups), peers[group.logical_rank])
                    for index, peers in pending
                ],
                group,
                max_workers=max_workers,
                threads_per_worker=threads_per_worker,
            )
            if group.count > 1:
                group.gather(None)
        else:
            with reuse_optimizer_captures():
                for index, peers in pending:
                    key = peers[group.logical_rank]
                    path = root / "programs" / f"{key}.lm"

                    def capture(
                        *,
                        key: str = key,
                        path: Path = path,
                        canonical_key: str = peers[0],
                    ) -> None:
                        program = build_template(
                            registry,
                            inventory,
                            key,
                            rank_map=group.rank_map,
                            finalize=False,
                        )
                        program.save(path)
                        if group.count > 1 and all(group.gather(is_finalized(program))):
                            group.gather(None)
                            canonical_path = root / "programs" / f"{canonical_key}.lm"
                            if canonical_path.is_file():
                                canonical = Program.load(canonical_path)
                                shared = reuse_compiled_tasks(program, canonical)
                                if shared is not program:
                                    replace(
                                        shared,
                                        bindings={
                                            **shared.bindings,
                                            "allocation_coverage": allocation_coverage(
                                                inventory.templates[key], shared
                                            ),
                                        },
                                    ).save(path)

                    template = inventory.templates[key]
                    with phase(candidate_title(template, index, len(groups))) as result:
                        describe_candidate(inventory, template)
                        result.rejected = not attempt(
                            root, key, "build", capture, group
                        )
    admitted_inventory(root, inventory)


def _share_finalized_program(
    root: Path,
    inventory: TemplateInventory,
    key: str,
    canonical_key: str,
    program: Program,
    group: Workers,
) -> Program:
    """Adopt rank 0's frozen kernels across equivalent ranks before profiling."""
    program_path = root / "programs" / f"{key}.lm"
    canonical_path = root / "programs" / f"{canonical_key}.lm"
    group.gather(None)  # All rank artifacts must exist before reuse.
    canonical: Program | None = None
    if canonical_path.is_file():
        canonical = Program.load(canonical_path)
    needs_transfer = any(group.gather(not canonical_path.is_file()))
    if needs_transfer:
        identities = group.gather(computation_identity(program))
        if len(set(identities)) < len(identities):
            payloads = group.gather(
                canonical_path.read_bytes() if group.logical_rank == 0 else None
            )
            canonical_bytes = next(
                (item for item in payloads if item is not None), None
            )
            if canonical is None and canonical_bytes is not None:
                canonical = Program.load(io.BytesIO(canonical_bytes))
    if canonical is None:
        return program
    shared = reuse_compiled_tasks(program, canonical)
    if shared is program:
        return program
    updated = replace(
        shared,
        bindings={
            **shared.bindings,
            "allocation_coverage": allocation_coverage(
                inventory.templates[key], shared
            ),
        },
    )
    updated.save(program_path)
    return updated


@logged_phase("Profile")
def profile(directory: str | Path) -> None:
    from localmotion import TaskProfileCache
    from localmotion.build.finalize import is_finalized
    from localmotion.training.preparation.phases.profile import (
        finalize_template_program,
        profile_template,
    )

    root, _, original = load_job(directory)
    inventory, _ = admitted_inventory(root, original)
    with workers(inventory.layouts.setup.context.parallelism.world_size) as group:
        cache = TaskProfileCache(root / "cache")
        groups = capture_groups(inventory)
        for index, peers in enumerate(groups, 1):
            key = peers[group.logical_rank]
            path = root / "profiled" / f"{key}.lm"

            def measure(
                *, key: str = key, path: Path = path, canonical_key: str = peers[0]
            ) -> None:
                if (
                    reused(path, group, partial(profile_at, root, inventory, key))
                    is None
                ):
                    program_path = root / "programs" / f"{key}.lm"
                    with phase("Load captured program"):
                        program = program_at(root, inventory, key)
                    did_finalize = not is_finalized(program)
                    if did_finalize:
                        program = finalize_template_program(
                            inventory, key, program, rank_map=group.rank_map
                        )
                        program.save(program_path)
                    if group.count > 1 and any(group.gather(did_finalize)):
                        program = _share_finalized_program(
                            root, inventory, key, canonical_key, program, group
                        )
                    profiled = profile_template(
                        inventory, key, program, rank_map=group.rank_map, cache=cache
                    )
                    with phase("Save task measurements"):
                        profiled.save(path)

            template = inventory.templates[key]
            with phase(candidate_title(template, index, len(groups))) as result:
                describe_candidate(inventory, template)
                result.rejected = not attempt(root, key, "profile", measure, group)
    admitted_inventory(root, original)


@logged_phase("Communication measurement")
def communicate(directory: str | Path) -> None:
    from localmotion import (
        OverlapProfileCache,
        apply_profiles,
        measure_communication,
        measure_overlap,
    )
    from localmotion.orchestration.communication import communication_probes
    from localmotion.task.profiling import ProfilingOptions

    root, _, original = load_job(directory)
    inventory, _ = admitted_inventory(root, original)
    with workers(inventory.layouts.setup.context.parallelism.world_size) as group:
        groups = capture_groups(inventory)
        keys = tuple(dict.fromkeys(peers[group.logical_rank] for peers in groups))
        receipt = root / REUSE_NAME
        reusable = receipt.is_file() and json.loads(receipt.read_bytes()).get(
            "calibration_reused", False
        )
        if all(group.gather(reusable)):
            event(f"Reuse communication calibration for {len(groups)} candidates")
            for peers in groups:
                key = peers[group.logical_rank]
                if (
                    reused(
                        root / "communication" / f"{key}.lm",
                        group,
                        partial(calibration_at, root, inventory, key),
                    )
                    is None
                ):
                    raise ValueError("staged calibration is missing a required case")
            return
        with phase("Load programs and collect communication requests"):
            program, collectives = communication_probes(
                program_at(root, inventory, key) for key in keys
            )
            event(
                f"Workers: {group.count}; candidates: {len(groups)}; "
                f"distinct collective configurations: {len(collectives)}"
            )
        with phase("Measure host transfers and collectives"):
            communication = measure_communication(
                program=program,
                collectives=collectives,
                rank_map=group.rank_map,
                options=ProfilingOptions.from_dict(
                    inventory.layouts.setup.config.preparation.profiling.to_dict()
                ),
            )
        cache = OverlapProfileCache(root / "cache")
        for index, peers in enumerate(groups, 1):
            key = peers[group.logical_rank]
            template = inventory.templates[key]
            with phase(candidate_title(template, index, len(groups))):
                describe_candidate(inventory, template)
                with phase("Load task measurements"):
                    profiled = profile_at(root, inventory, key)
                with phase("Measure compute and collective overlap"):
                    overlap = measure_overlap(
                        profiled, communication, rank_map=group.rank_map, cache=cache
                    )
                with phase("Save calibrated measurements"):
                    apply_profiles(
                        profiled.program, profiled.profiles.merge(overlap)
                    ).save(root / "calibrated" / f"{key}.lm")
                    communication.save(root / "communication" / f"{key}.lm")


@logged_phase("Plan")
def plan(directory: str | Path) -> None:
    from localmotion.training.preparation.planning.family import plan_family
    from localmotion.training.preparation.planning.parallel import parallel_search

    root, _, original = load_job(directory)
    inventory, rejected = admitted_inventory(root, original)
    with phase("Load measured programs and communication"):
        measured = {
            key: ProfiledProgram.load(root / "calibrated" / f"{key}.lm")
            for key in inventory.templates
        }
        communication = {
            key: CommunicationInfo.load(root / "communication" / f"{key}.lm")
            for key in inventory.templates
        }
    with phase("Search layouts and orderings"):
        searched = parallel_search(
            root, inventory, sources=measured, communication=communication
        )
        family = plan_family(
            inventory,
            measured,
            communication,
            prior_rejections=rejected,
            search_results=searched,
            host_limit_bytes=PreparationJob.load(root / JOB_NAME).host_limit_bytes,
        )
    with phase("Assemble prepared Plan family"):
        bundle = TrainingBundle.from_prepared(family, measured)
    with phase("Save prepared Plans"):
        bundle.save(root / BUNDLE_NAME)
        event(
            f"Archive size: {(root / BUNDLE_NAME).stat().st_size / (1 << 20):,.2f} MiB"
        )
