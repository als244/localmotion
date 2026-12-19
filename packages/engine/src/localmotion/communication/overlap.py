"""CPU-only identities and representative routes for paired timing measurements."""

import math
from collections import Counter, defaultdict
from collections.abc import Iterator
from dataclasses import dataclass

from localmotion.artifacts._values import digest, plain
from localmotion.artifacts.program import Program

from .info import CommunicationInfo
from .requests import CollectiveRequest
from .task_costs import task_collective_cost, task_collectives
from .transfers import transfer_collectives


def timing_class(
    requests: tuple[CollectiveRequest, ...], info: CommunicationInfo
) -> str:
    """Message size is the interpolation coordinate, never the route identity.

    Different dtypes, group membership/order, buffer aliasing or backend settings
    must not accidentally reuse another collective's interference measurement.
    """
    return "collective_" + digest(
        {
            "schema": 1,
            "route": [
                {
                    key: value
                    for key, value in r.to_dict().items()
                    if key != "tensor_bytes"
                }
                for r in requests
            ],
            "topology": plain(info.topology),
            "backend": plain(info.metadata.get("backend_setup", {})),
        }
    )


@dataclass(frozen=True)
class OverlapRoute:
    timing_class: str
    bytes: int
    duration_seconds: float
    requests: tuple[CollectiveRequest, ...]

    standalone: bool = False
    occurrences: int = 1

    @property
    def payload_bytes(self) -> int:
        return max(r.tensor_bytes for r in self.requests)

    @property
    def buffer_bytes(self) -> int:
        """Include a disjoint shard for allocating-output reductions/gathers."""
        extra = max(
            (r.tensor_bytes // len(r.ranks) for r in self.requests if not r.inplace),
            default=0,
        )
        return self.payload_bytes + extra


#: The most sizes one route is probed at.
MAX_ROUTE_SIZES = 10


def spread_sizes(sizes: list[int], limit: int = MAX_ROUTE_SIZES) -> list[int]:
    """Up to ``limit`` of the sorted ``sizes``, spread evenly in log size.

    The extremes are always kept. Each point between them is the actual size
    nearest an even step from smallest to largest in ``log1p`` bytes, the
    coordinate the simulator interpolates overlap rates in. Sizes that cluster
    therefore share a probe, and a wide range gets one in every part of it.
    """
    if len(sizes) <= limit:
        return list(sizes)
    scale = [math.log1p(size) for size in sizes]
    chosen = {0, len(sizes) - 1}
    for step in range(1, limit - 1):
        target = scale[0] + (scale[-1] - scale[0]) * step / (limit - 1)
        chosen.add(min(range(len(sizes)), key=lambda i: abs(scale[i] - target)))
    return [sizes[index] for index in sorted(chosen)]


def overlap_routes(
    program: Program, info: CommunicationInfo
) -> tuple[OverlapRoute, ...]:
    """Actual objects per route, spread over its sizes; no synthetic traffic sizes.

    An overlap rate changes steeply with message size, and the simulator
    interpolates between the sizes probed, so a route is probed across its
    whole range (see ``spread_sizes``) rather than at its ends and one middle.
    A reduction and its replica sum form one ordered transfer, as at execution.
    All members of a group family participate concurrently in paired probes.
    """
    by_class: dict[str, dict[int, OverlapRoute]] = defaultdict(dict)
    for route in all_routes(program, info, require_measured=True):
        by_class[route.timing_class][route.bytes] = route
    result: list[OverlapRoute] = []
    for _, routes in sorted(by_class.items()):
        # Include the two largest contributors to collective time, even
        # when both fall between points of the logarithmic size grid.
        priority = sorted(
            routes,
            key=lambda n: routes[n].duration_seconds * routes[n].occurrences,
            reverse=True,
        )[:2]
        chosen = (
            spread_sizes(sorted(routes), MAX_ROUTE_SIZES - 2)
            if len(routes) > MAX_ROUTE_SIZES
            else sorted(routes)
        )
        result.extend(routes[size] for size in sorted(set(chosen).union(priority)))
    return tuple(result)


def all_routes(
    program: Program, info: CommunicationInfo, *, require_measured: bool = False
) -> Iterator[OverlapRoute]:
    """Enumerate every actual size, before sampling representative probes."""
    transfers = Counter(transfer_collectives(program.bindings).values())
    tasks = (
        task_collectives(program) if program.bindings.get("collective_tasks") else {}
    )
    frequency = (
        Counter(task.measurement_id for task in program.tasks) if tasks else Counter()
    )
    occurrences = transfers.copy()
    for key, family in tasks.items():
        occurrences[family] += max(1, frequency[key])
    for requests, count in occurrences.items():
        costs = [
            task_collective_cost(
                tuple(r for r in requests if r.operation == operation),
                info,
                program.setup,
            )
            for operation in dict.fromkeys(r.operation for r in requests)
        ]
        if not any(cost.transfer_bytes for cost in costs):
            continue
        if require_measured and any(
            cost.source not in {"measurement", "identity"} for cost in costs
        ):
            raise ValueError(
                "overlap calibration requires measured collective durations"
            )
        name = timing_class(requests, info)
        size = sum(cost.transfer_bytes for cost in costs)
        yield OverlapRoute(
            name,
            size,
            sum(cost.duration_seconds for cost in costs),
            requests,
            requests not in transfers,
            count,
        )
