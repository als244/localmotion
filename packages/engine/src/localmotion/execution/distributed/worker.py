"""Worker-owned groups and transfers reconstructed from saved Plan descriptions."""

import logging
from collections.abc import Iterable, Mapping
from typing import Any

import torch
import torch.distributed as dist

from localmotion.artifacts._values import digest, plain
from localmotion.artifacts.plan import Plan
from localmotion.communication.binding.backend import shared_backend_setup
from localmotion.communication.binding.groups import GroupBindings
from localmotion.communication.requests import CollectiveRequest, collective_requests
from localmotion.parallelism.agreement import agreement_digest
from localmotion.resources.description import resource_groups

from .storage import ShardedTransfers, pipelined_fetches
from .warmup import warm_collectives


def _transfer_key(plan: Plan) -> tuple[str, frozenset[str]]:
    return plan.program.digest, pipelined_fetches(plan)


_CTA_FIELDS = ("cta_policy", "min_ctas", "max_ctas")
_TUNING_ENV = (
    "NCCL_ALGO",
    "NCCL_PROTO",
    "NCCL_CTA_POLICY",
    "NCCL_MIN_CTAS",
    "NCCL_MAX_CTAS",
)


def _take_tuning(setup: dict[str, Any]) -> dict[str, Any]:
    """Remove performance controls from an owned copy of a calibration record."""
    env = setup.get("environment", {})
    tuning = {name: env.pop(name) for name in _TUNING_ENV if name in env}
    if not env:
        setup.pop("environment", None)
    for group, options in setup.get("groups", {}).items():
        if options is None:  # A required communicator is missing.
            continue
        config = options.get("config", {})
        for field in _CTA_FIELDS:
            if field in config:
                tuning[f"{field} in group {group}"] = config.pop(field)
        if not config:
            options.pop("config", None)
    return tuning


def _tuning_changes(backend: Mapping[str, Any], plan: Plan) -> set[str] | None:
    """Return changed tuning settings, or None for an incompatible backend."""
    expected = plain(plan.communication_info.metadata.get("backend_setup", {}))
    if not expected and not any(
        len(request.ranks) > 1 for request in collective_requests(plan.program, None)
    ):
        return set()
    # A forward Plan may use a subset of a training Plan's groups.
    observed = (
        {
            **backend,
            "groups": {
                name: backend.get("groups", {}).get(name)
                for name in expected.get("groups", {})
            },
        }
        if backend
        else {}
    )
    if observed == expected:
        return set()
    observed = plain(observed)
    saved_tuning, live_tuning = _take_tuning(expected), _take_tuning(observed)
    if observed != expected:
        return None
    return {
        f"{key} (saved {saved_tuning.get(key, '<unset>')}, "
        f"live {live_tuning.get(key, '<unset>')})"
        for key in saved_tuning.keys() | live_tuning.keys()
        if saved_tuning.get(key, "<unset>") != live_tuning.get(key, "<unset>")
    }


def check_backend_calibration(
    backend: Mapping[str, Any], plans: Iterable[Plan], groups: GroupBindings
) -> None:
    changes: set[str] = set()
    compatible = True
    for plan in plans:
        delta = _tuning_changes(backend, plan)
        if delta is None:
            compatible = False
            break
        changes.update(delta)
    reports = groups.gather(changes if compatible else None)
    incompatible = [rank for rank, report in enumerate(reports) if report is None]
    if incompatible:
        raise RuntimeError(
            "communication backend differs from the saved calibration "
            f"on workers {incompatible}"
        )
    if groups.logical_rank == 0:
        differences = sorted(set().union(*reports))
        if differences:
            logging.getLogger(__name__).warning(
                "Continuing with different NCCL tuning from the saved plan. %s. "
                "Communication and overlap timings may differ.",
                ", ".join(differences),
            )


class DistributedWorker:
    def __init__(self, plans: Mapping[str, Plan], rank_map: Mapping[int, int] | None):
        self.plans = dict(plans)
        self.transfers: dict[tuple[str, frozenset[str]], ShardedTransfers] = {}
        first = next(iter(plans.values()))
        self.requests: tuple[CollectiveRequest, ...] = ()
        failure = None
        try:
            self.requests = tuple(
                sorted(
                    {
                        request
                        for plan in plans.values()
                        for request in collective_requests(plan.program, None)
                    },
                    key=lambda request: (
                        request.ranks,
                        request.operation,
                        request.tensor_bytes,
                        request.dtype,
                        request.inplace,
                    ),
                )
            )
            for plan in plans.values():
                if plan.simulation_only_reasons:
                    raise ValueError(
                        "Plan is simulation-only: "
                        + "; ".join(plan.simulation_only_reasons)
                    )
                if (
                    plan.program.parallelism is None
                    or plan.program.parallelism.world_size != dist.get_world_size()
                ):
                    raise ValueError("rendezvous world size differs from the Plan")
                if (
                    plan.communication_info.topology
                    != first.communication_info.topology
                ):
                    raise ValueError("admitted Plans require the same logical topology")
        except Exception as error:
            failure = str(error)
        self.groups = GroupBindings(
            # Ranks agree on what their Plans exchange; what each built,
            # measured or budgeted is its own.
            identity=digest(
                {
                    name: agreement_digest(plan.program)
                    for name, plan in sorted(plans.items())
                }
            ),
            groups=[request.ranks for request in self.requests]
            + [
                ranks
                for plan in plans.values()
                for ranks in resource_groups(plan.program.resources)
            ],
            rank_map=rank_map,
            topology=first.communication_info.topology,
            backend="nccl",
            startup_error=failure,
        )

    def prepare(self, device: int) -> None:
        """Initialize fixed backend resources before admitting the worker arena."""
        devices = self.groups.gather(str(torch.cuda.get_device_properties(device).uuid))
        if len(set(devices)) != len(devices):
            raise ValueError("distributed workers require distinct CUDA devices")
        backend = shared_backend_setup(
            self.groups, self.requests, device_ordinal=device
        )
        check_backend_calibration(backend, self.plans.values(), self.groups)
        warm_collectives(self.requests, self.groups, torch.device("cuda", device))
        failure = None
        try:
            for plan in self.plans.values():
                key = _transfer_key(plan)
                if key not in self.transfers:
                    self.transfers[key] = ShardedTransfers(
                        plan.program, self.groups, device, pipelined=key[1]
                    )
        except Exception as error:
            failure = str(error)
        self.groups.check(failure)

    def descriptors(self, plan: Plan) -> Mapping[str, int]:
        return self.transfers[_transfer_key(plan)].descriptors

    def close(self) -> None:
        for transfers in self.transfers.values():
            transfers.close()
        self.transfers.clear()
        self.groups.close()
