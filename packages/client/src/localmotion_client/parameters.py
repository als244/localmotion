"""Inspect logical model parameters and optimizer settings before Build."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import groupby
from math import prod

from ._records import Record, integer, names, record, text
from .config import LoRA, Optimizer

SUMMARY_MEDIA_TYPE = "application/vnd.localmotion.parameter-summary+json"
MAX_SUMMARY_BYTES = 16 << 20


@dataclass(frozen=True)
class ParameterInfo(Record):
    """One distinct logical parameter, including every name tied to it.

    Attributes
    ----------
    name : str
        First registered PyTorch name.
    aliases : tuple of str
        Other names registered for this same parameter.
    shape : tuple of int
        Full shape before sharding.
    dtype : str
        Parameter dtype after workload precision rules have been applied.
    trainable : bool
        Whether this parameter requires gradients after adapter and selector setup.
    storage_dtypes : tuple of str
        Physical storage dtypes for an encoded logical parameter.
    """

    name: str
    aliases: tuple[str, ...]
    shape: tuple[int, ...]
    dtype: str
    trainable: bool
    storage_dtypes: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        text(self.name, "parameter name")
        aliases = names(self.aliases, "tied names")
        if self.name in aliases:
            raise ValueError("a tied name must differ from the primary name")
        object.__setattr__(self, "aliases", aliases)
        if not isinstance(self.shape, (list, tuple)):
            raise TypeError("parameter shape requires a sequence of dimensions")
        object.__setattr__(
            self, "shape", tuple(integer(n, "dimension") for n in self.shape)
        )
        text(self.dtype, "parameter dtype")
        object.__setattr__(
            self, "storage_dtypes", names(self.storage_dtypes, "encoded storage dtypes")
        )
        if type(self.trainable) is not bool:
            raise TypeError("trainable must be boolean")

    @property
    def numel(self) -> int:
        """Number of scalar parameters in this tensor."""
        return prod(self.shape)


def _index_ranges(values: list[int]) -> str:
    ranges = []
    for _, run in groupby(enumerate(sorted(values)), lambda pair: pair[1] - pair[0]):
        indices = [item for _, item in run]
        ranges.append(
            str(indices[0]) if len(indices) == 1 else f"{indices[0]}-{indices[-1]}"
        )
    return ",".join(ranges)


def _group_rows(parameters: Sequence[ParameterInfo]) -> list[str]:
    # Collapse one numbered module axis, preserving exactly which indices are selected.
    groups: dict[
        tuple[tuple[str, ...], tuple[str, ...], str, tuple[int, ...]], list[int]
    ] = {}
    for item in parameters:
        parts = item.name.split(".")
        index = next(
            (
                i
                for i, part in enumerate(parts)
                if part.isascii()
                and part.isdecimal()
                and (part == "0" or not part.startswith("0"))
            ),
            None,
        )
        number = None
        if index is not None and not item.aliases:
            number = int(parts[index])
            parts[index] = ""
        dtype = item.dtype
        if item.storage_dtypes:
            dtype += " (stored " + " + ".join(item.storage_dtypes) + ")"
        indices = groups.setdefault((tuple(parts), item.aliases, dtype, item.shape), [])
        if number is not None:
            indices.append(number)
    rows = [("Elements", "Dtype", "Shape", "Name")]
    for (parts_key, aliases, dtype, shape), indices in groups.items():
        parts = list(parts_key)
        if indices:
            parts[parts.index("")] = (
                str(indices[0]) if len(indices) == 1 else f"[{_index_ranges(indices)}]"
            )
        label = " = ".join((".".join(parts), *aliases))
        elements = prod(shape) * max(1, len(indices))
        rows.append((f"{elements:,}", dtype, str(shape), label))
    counts, dtypes, shapes, _ = zip(*rows, strict=True)
    count_width = max(map(len, counts))
    dtype_width = max(map(len, dtypes))
    shape_width = max(map(len, shapes))
    return [
        f"  {count:>{count_width}}  {dtype:<{dtype_width}}  "
        f"{shape_text:<{shape_width}}  {name}"
        for count, dtype, shape_text, name in rows
    ]


def _settings(options: Mapping[str, object]) -> str:
    fields = []
    for key, value in sorted(options.items()):
        display = value if isinstance(value, str) else json.dumps(value, sort_keys=True)
        fields.append(f"{key}={display}")
    return ", ".join(fields)


@dataclass(frozen=True)
class ParameterSummary(Record):
    """The workload's full parameter inventory and resolved optimizer.

    Attributes
    ----------
    model : str
        Registered model ID.
    compute_dtype : str or None
        Model's declared compute dtype, when the component specifies one.
    lora : LoRA or None
        Configured low-rank adapters.
    optimizer : Optimizer or None
        Optimizer with resolved settings and per-update defaults.
    parameters : tuple of ParameterInfo
        One row per distinct parameter, including frozen weights and adapters.
    """

    model: str
    compute_dtype: str | None
    lora: LoRA | None
    optimizer: Optimizer | None
    parameters: tuple[ParameterInfo, ...]

    def __post_init__(self) -> None:
        text(self.model, "model ID")
        if self.compute_dtype is not None:
            text(self.compute_dtype, "model compute dtype")
        if self.lora is not None:
            object.__setattr__(self, "lora", record(LoRA, self.lora, "lora"))
        if self.optimizer is not None:
            object.__setattr__(
                self, "optimizer", record(Optimizer, self.optimizer, "optimizer")
            )
        object.__setattr__(
            self,
            "parameters",
            tuple(record(ParameterInfo, p, "parameter") for p in self.parameters),
        )

    @property
    def total_parameters(self) -> int:
        """Number of logical scalar parameters, including adapters."""
        return sum(row.numel for row in self.parameters)

    @property
    def trainable_parameters(self) -> int:
        """Number of scalar parameters selected for training."""
        return sum(row.numel for row in self.parameters if row.trainable)

    @property
    def frozen_parameters(self) -> int:
        """Number of scalar parameters held fixed."""
        return self.total_parameters - self.trainable_parameters

    def __str__(self) -> str:
        total, trained = self.total_parameters, self.trainable_parameters
        rows = [
            f"Model  {self.model}",
            f"Parameters  {total:,} total | {trained:,} trainable"
            f" | {total - trained:,} frozen",
            f"Model compute dtype  {self.compute_dtype or 'unspecified'}",
        ]
        if self.lora is not None:
            alpha = self.lora.alpha
            assert alpha is not None
            description = f"rank={self.lora.rank}, alpha={alpha:g}"
            if self.lora.routed_experts != "per_expert":
                description += f", routed_experts={self.lora.routed_experts}"
            if self.lora.shared_experts:
                description += ", shared_experts=True"
            if self.lora.split_projections:
                description += ", split_projections=True"
            if self.lora.targets is not None:
                description += f", targets={', '.join(self.lora.targets)}"
            if self.lora.dropout:
                description += f", dropout={self.lora.dropout:g}"
            rows.append(f"LoRA  {description}")
        rows.append(f"Optimizer  {self.optimizer.name if self.optimizer else 'none'}")
        if self.optimizer is not None:
            opt = self.optimizer.to_dict()
            precision = opt["precision"]
            for label, options in (
                (
                    "Optimizer precision",
                    {k: v for k, v in precision.items() if not k.endswith("_rounding")},
                ),
                (
                    "Optimizer rounding",
                    {k: v for k, v in precision.items() if k.endswith("_rounding")},
                ),
                (
                    "Optimizer settings",
                    {k: v for k, v in opt["config"].items() if k not in precision},
                ),
                ("Optimizer defaults per update", opt["defaults"]),
                ("Optimizer groups", opt["groups"]),
            ):
                if options:
                    rows.append(f"{label}  {_settings(options)}")
        for flag, label in ((True, "Trainable"), (False, "Frozen")):
            subset = [p for p in self.parameters if p.trainable == flag]
            rows.extend(("", f"{label} ({len(subset):,} tensors)"))
            if subset:
                rows.extend(_group_rows(subset))
        return "\n".join(rows)
