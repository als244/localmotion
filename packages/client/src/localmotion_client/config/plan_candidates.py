"""Portable choices for comparing complete updates from measured programs."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, fields
from itertools import product
from typing import Any, Literal, get_args

from .._records import Record, integer, record, text
from .batch import Memory
from .preparation import PlanningOptions
from .transfer_rates import TransferRates

OptimizerOrdering = Literal["stage_interleaved", "stage_delayed", "tail"]
OPTIMIZER_ORDERINGS = get_args(OptimizerOrdering)


def _choices(value: Any, name: str) -> tuple[Any, ...]:
    if not isinstance(value, (list, tuple)) or not 1 <= len(value) <= 4096:
        raise ValueError(f"{name} requires between 1 and 4096 choices")
    return tuple(value)


def _orderings(value: Any) -> tuple[tuple[int, int], ...] | None:
    if value is None:
        return None
    result = []
    for pair in _choices(value, "data_orderings"):
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise ValueError("a data ordering is (passes, breadth)")
        result.append(
            (
                integer(pair[0], "passes", minimum=1),
                integer(pair[1], "breadth", minimum=1),
            )
        )
    if len(set(result)) != len(result):
        raise ValueError("duplicate data ordering")
    return tuple(result)


@dataclass(frozen=True)
class PlanCase(Record):
    """One planning case with fixed budgets, communication and optimizer order.

    Parameters
    ----------
    base_name : str, optional
        Name for this case's winner. Saved alternatives extend this name.
    memory : Memory, optional
        Per-worker execution and spill budgets. Omit to use the measured setup.
    communication : TransferRates, optional
        Named hypothetical rates. Omit for the measured scenario.
    optimizer_ordering : str, optional
        Use ``stage_interleaved`` to update once gradients are ready,
        ``stage_delayed`` to overlap gradient reductions with the next
        backward stage, or ``tail`` to update after backward. An integrated
        step defaults to ``stage_delayed`` on multiple ranks and
        ``stage_interleaved`` on one rank.
    recompute_fractions : sequence of float or str, optional
        Recompute shares to explore among flexible graph pairs.
    tail_save_counts : sequence of int, optional
        Counts of final eligible forward invocations to retain in each pass.
    data_orderings : sequence of pairs of int, optional
        Permitted (passes, microbatches per pass) factorizations.
    """

    base_name: str | None = None
    memory: Memory | None = None
    communication: TransferRates | None = None
    optimizer_ordering: OptimizerOrdering | None = None
    recompute_fractions: Sequence[float | str] | None = None
    tail_save_counts: Sequence[int] | None = None
    data_orderings: Sequence[tuple[int, int]] | None = None

    def __post_init__(self) -> None:
        if self.base_name is not None:
            text(self.base_name, "base_name")
        for name, kind in (("memory", Memory), ("communication", TransferRates)):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, record(kind, value, name))
        if (
            self.optimizer_ordering is not None
            and self.optimizer_ordering not in OPTIMIZER_ORDERINGS
        ):
            raise ValueError(f"optimizer_ordering must be one of {OPTIMIZER_ORDERINGS}")
        search = PlanningOptions(
            recompute_fractions=self.recompute_fractions,
            tail_save_counts=self.tail_save_counts,
        )
        object.__setattr__(self, "recompute_fractions", search.recompute_fractions)
        object.__setattr__(self, "tail_save_counts", search.tail_save_counts)
        object.__setattr__(self, "data_orderings", _orderings(self.data_orderings))


@dataclass(frozen=True)
class PlanCandidates(Record):
    """Plan independent choices or an explicit list of cases.

    Parameters
    ----------
    memory : sequence of Memory, optional
        Per-worker device and spill budgets to compare.
    communication : sequence of TransferRates, optional
        Named scenarios to explore alongside the measured rates.
    optimizer_ordering : sequence of str, optional
        Optimizer schedules to compare for each integrated training step.
        Omit to use the default for each layout's rank count.
    recompute_fractions : sequence of float or str, optional
        Recompute shares to consider in each search.
    tail_save_counts : sequence of int, optional
        Tail-save counts to try with each recompute share.
    data_orderings : sequence of pairs of int, optional
        Permitted (passes, microbatches per pass) factorizations.
    cases : sequence of PlanCase, optional
        Exact combinations in place of independent choices.
    """

    memory: Sequence[Memory] | None = None
    communication: Sequence[TransferRates] | None = None
    optimizer_ordering: Sequence[OptimizerOrdering] | None = None
    recompute_fractions: Sequence[float | str] | None = None
    tail_save_counts: Sequence[int] | None = None
    data_orderings: Sequence[tuple[int, int]] | None = None
    cases: Sequence[PlanCase] | None = None

    def __post_init__(self) -> None:
        if self.cases is not None and any(
            getattr(self, f.name) is not None for f in fields(self) if f.name != "cases"
        ):
            raise ValueError("specify explicit plan cases or independent choices")
        for name, kind in (
            ("memory", Memory),
            ("communication", TransferRates),
            ("cases", PlanCase),
        ):
            values = getattr(self, name)
            if values is not None:
                items = tuple(record(kind, v, name) for v in _choices(values, name))
                if any(v in items[:i] for i, v in enumerate(items)):
                    raise ValueError(f"duplicate {name} choices")
                object.__setattr__(self, name, items)
        if self.optimizer_ordering is not None:
            orders = _choices(self.optimizer_ordering, "optimizer_ordering")
            if len(set(orders)) != len(orders) or any(
                v not in OPTIMIZER_ORDERINGS for v in orders
            ):
                raise ValueError(
                    f"use distinct optimizer orderings from {OPTIMIZER_ORDERINGS}"
                )
            object.__setattr__(self, "optimizer_ordering", orders)
        search = PlanningOptions(
            recompute_fractions=self.recompute_fractions,
            tail_save_counts=self.tail_save_counts,
        )
        object.__setattr__(self, "recompute_fractions", search.recompute_fractions)
        object.__setattr__(self, "tail_save_counts", search.tail_save_counts)
        object.__setattr__(self, "data_orderings", _orderings(self.data_orderings))
        cases = self.expand()
        named = [c.base_name for c in cases if c.base_name is not None]
        if len(set(named)) != len(named):
            raise ValueError("plan case base names must be unique")
        rates: dict[str, TransferRates] = {}
        for case in cases:
            if (
                case.communication is not None
                and rates.setdefault(case.communication.name, case.communication)
                != case.communication
            ):
                raise ValueError(
                    "one communication name describes different transfer rates"
                )

    def expand(self) -> tuple[PlanCase, ...]:
        """Resolve the requested comparisons in declaration order.

        Returns
        -------
        tuple of PlanCase
            Complete cases. Each can search multiple feasible schedules.
        """
        if self.cases is not None:
            return tuple(self.cases)
        budgets = self.memory or (None,)
        scenarios = (None, *(self.communication or ()))
        orders = self.optimizer_ordering or (None,)
        if len(budgets) * len(scenarios) * len(orders) > 4096:
            raise ValueError("planning choices exceed 4096 cases")
        return tuple(
            PlanCase(
                memory=budget,
                communication=rates,
                optimizer_ordering=order,
                recompute_fractions=self.recompute_fractions,
                tail_save_counts=self.tail_save_counts,
                data_orderings=self.data_orderings,
            )
            for budget, rates, order in product(budgets, scenarios, orders)
        )
