"""Portable phase controls; the engine remains the only builder and planner."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from fractions import Fraction
from typing import Any, Self

from .._records import Record, Value, integer, mapping, number, plain, record, text
from ..parallelism import Parallelism
from .transfer_rates import TransferRates


def _layout(value: Any) -> Parallelism:
    if not isinstance(value, Parallelism):
        raise TypeError("parallelism choices must be Parallelism declarations")
    return value


@dataclass(frozen=True)
class Policy(Record):
    """An installed build policy and its settings.

    The service runs only installed policies; no callable is uploaded.

    Parameters
    ----------
    name : str
        Exact versioned ID of an installed policy, such as
        ``"localmotion/text_chunks@1"``. Its kind must match the build option
        it is given for.
    config : mapping, default {}
        Settings the policy accepts. Setup checks them and fills omitted ones
        with the policy's defaults.
    """

    name: str
    config: Mapping[str, Value] = field(default_factory=dict)

    def __post_init__(self) -> None:
        text(self.name, "policy name")
        object.__setattr__(self, "config", mapping(self.config, "policy config"))


class _Omitted:
    pass


_OMITTED = _Omitted()


@dataclass(frozen=True, init=False)
class BuildOptions(Record):
    """Fixed build policy choices.

    Omitted options inherit the preparation preset and then the engine
    default. For stage policies, an explicit None is kept. Parameter options
    use mappings keyed by parameter names or globs.

    Parameters
    ----------
    partition : Policy or mapping, optional
        Policy that places checkpoint-stage boundaries. The engine default is
        ``Policy("localmotion/partition@1", {"mode": "auto"})``, which also
        accepts ``"whole"`` mode. None is refused during setup.
    chunking : Policy or mapping or None, optional
        Policy that splits execution regions into chunks. The engine default,
        None, leaves every computation unchunked.
    graph_pair_policy : Policy or mapping or None, optional
        Retention policy: what each stage's save and recompute variants keep
        for the backward pass. The engine default, None, uses cost-input
        retention.
    mapped_parameters : mapping of str to str, optional
        Parameter names or globs selecting pinned host spill (``host``) or a
        file-backed frozen embedding with a pinned row cache (``ssd``).
    ssd_cache_rows : mapping of str to int, optional
        Maximum resident rows per SSD table. By default the cache uses up to
        64 MiB per table. Larger requests run in batches.
    sparse_gradient_rows : mapping of str to int, optional
        Distinct rows per update to reserve for compatible mapped parameters.
        Requires a row-gradient producer and optimizer with compact-row support.

    Attributes
    ----------
    values : mapping
        The supplied policies, parameter placement and gradient capacities.
    """

    values: Mapping[str, Value]

    def __init__(
        self,
        *,
        partition: Policy | Mapping[str, Any] | _Omitted | None = _OMITTED,
        chunking: Policy | Mapping[str, Any] | _Omitted | None = _OMITTED,
        graph_pair_policy: Policy | Mapping[str, Any] | _Omitted | None = _OMITTED,
        mapped_parameters: Mapping[str, str] | None = None,
        ssd_cache_rows: Mapping[str, int] | None = None,
        sparse_gradient_rows: Mapping[str, int] | None = None,
    ) -> None:
        values = {}
        for name, value in (
            ("partition", partition),
            ("chunking", chunking),
            ("graph_pair_policy", graph_pair_policy),
        ):
            if value is not _OMITTED:
                values[name] = (
                    None if value is None else record(Policy, value, name).to_dict()
                )
        for name, limits in (
            ("ssd_cache_rows", ssd_cache_rows),
            ("sparse_gradient_rows", sparse_gradient_rows),
        ):
            if limits is None:
                continue
            if not isinstance(limits, Mapping) or any(
                not isinstance(key, str) or not key or type(n) is not int or n < 1
                for key, n in limits.items()
            ):
                raise ValueError(
                    f"{name} must map selectors to positive row capacities"
                )
            values[name] = dict(limits)
        if mapped_parameters is not None:
            if not isinstance(mapped_parameters, Mapping) or any(
                not isinstance(name, str) or not name or backing not in ("host", "ssd")
                for name, backing in mapped_parameters.items()
            ):
                raise ValueError(
                    "mapped_parameters must map parameter names or globs to host or ssd"
                )
            values["mapped_parameters"] = dict(mapped_parameters)
        object.__setattr__(self, "values", mapping(values, "build options"))

    def to_dict(self) -> dict[str, Any]:
        """Return the given options as plain containers.

        Returns
        -------
        dict
            Supplied policies and parameter options by name.
        """
        return dict(plain(self.values))

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> Self:
        """Rebuild options from a `to_dict` record.

        Parameters
        ----------
        value : mapping
            Options with the same names as the constructor arguments.

        Returns
        -------
        BuildOptions
            The options.

        Raises
        ------
        TypeError
            If ``value`` is not a mapping or names an unknown option.
        """
        if not isinstance(value, Mapping):
            raise TypeError("build options require an object")
        return cls(**value)


def positive_choices(value: Sequence[int] | None, name: str) -> tuple[int, ...] | None:
    if value is None:
        return None
    if not isinstance(value, (tuple, list)) or not value:
        raise ValueError(f"{name} must be a nonempty sequence")
    choices = tuple(integer(v, name, minimum=1) for v in value)
    if len(set(choices)) != len(choices):
        raise ValueError(f"{name} must not contain duplicates")
    return choices


@dataclass(frozen=True)
class BuildCase(Record):
    """One complete build case: a microbatch size and its policies.

    Use cases when a policy depends on the microbatch size, such as a chunk
    policy sized to the buffer.

    Parameters
    ----------
    microbatch_size : int
        Physical microbatch size, at least one, in the preset's units: tokens
        for packed text, examples for stacked inputs.
    build : BuildOptions, default BuildOptions()
        Stage partitioning, chunking and graph-pair policies for this case.
        Omitted policies inherit the installed preset.
    max_datums : int, optional
        Maximum number of examples in one physical buffer, at least one. None
        uses the preset's choice; the stacked preset accepts only
        ``microbatch_size``.
    parallelism : Parallelism, optional
        Rank layout used to compile this case.
    """

    microbatch_size: int
    build: BuildOptions = field(default_factory=BuildOptions)
    max_datums: int | None = None
    parallelism: Parallelism | None = field(default=None, kw_only=True)

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> Self:
        layout = value.get("parallelism")
        if isinstance(layout, Mapping):
            value = {**value, "parallelism": Parallelism.from_dict(layout)}
        return super().from_dict(value)

    def to_dict(self) -> dict[str, Any]:
        values = super().to_dict()
        if self.parallelism is None:
            del values["parallelism"]
        else:
            values["parallelism"] = self.parallelism.to_dict()
        return values

    def __post_init__(self) -> None:
        integer(self.microbatch_size, "microbatch_size", minimum=1)
        if self.max_datums is not None:
            integer(self.max_datums, "max_datums", minimum=1)
        object.__setattr__(self, "build", record(BuildOptions, self.build, "build"))
        if self.parallelism is not None:
            object.__setattr__(self, "parallelism", _layout(self.parallelism))


@dataclass(frozen=True)
class BuildCandidates(Record):
    """Build cases for preparation to compare.

    Give candidate axes, whose cross product forms the cases, or complete
    `BuildCase` records, not both. An axis left out inherits the preparation
    preset. Each sequence
    given is nonempty and without duplicates; at most 256 cases result.

    Parameters
    ----------
    microbatch_sizes : sequence of int, optional
        Candidate physical microbatch sizes, each at least one, in the
        preset's units: tokens for packed text, examples for stacked inputs.
    chunking : sequence of Policy or None, optional
        Candidate chunking policies. None among them leaves every
        computation unchunked.
    graph_pair_policies : sequence of Policy or None, optional
        Candidate retention policies. None among them uses cost-input
        retention.
    cases : sequence of BuildCase, optional
        Complete build cases, in place of the axes.
    partitioning : sequence of Policy, optional
        Policies that divide the model into executable stages.
    parallelism : sequence of Parallelism, optional
        Layouts to build and measure. Each layout sets the logical rank count,
        ownership of training state, collective groups and input placement.
    microbatch_limits : mapping of str to int, optional
        Input-schema limits for one physical microbatch. Packed text uses
        ``max_sequence_length`` and ``max_sequences``. All cases share these limits.
    typical : mapping, optional
        Preset-specific hints for representative microbatch inputs used in measurement.

    Raises
    ------
    ValueError
        If a sequence is empty or repeats a choice, or ``cases`` is given
        with an axis.
    """

    microbatch_sizes: Sequence[int] | None = None
    chunking: Sequence[Policy | None] | None = None
    graph_pair_policies: Sequence[Policy | None] | None = None
    cases: Sequence[BuildCase] | None = None
    partitioning: Sequence[Policy] | None = field(default=None, kw_only=True)
    parallelism: Sequence[Parallelism] | None = field(default=None, kw_only=True)
    microbatch_limits: Mapping[str, int] = field(default_factory=dict, kw_only=True)
    typical: Mapping[str, Value] = field(default_factory=dict, kw_only=True)

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> Self:
        layouts = value.get("parallelism")
        if isinstance(layouts, (list, tuple)):
            value = {
                **value,
                "parallelism": [
                    Parallelism.from_dict(layout)
                    if isinstance(layout, Mapping)
                    else layout
                    for layout in layouts
                ],
            }
        return super().from_dict(value)

    def to_dict(self) -> dict[str, Any]:
        values = super().to_dict()
        if self.parallelism is not None:
            values["parallelism"] = [layout.to_dict() for layout in self.parallelism]
        else:
            del values["parallelism"]
        if self.partitioning is None:
            del values["partitioning"]
        if not self.typical:
            del values["typical"]
        if not self.microbatch_limits:
            del values["microbatch_limits"]
        return values

    def by_layout(self) -> tuple[tuple[Parallelism | None, BuildCandidates], ...]:
        """Group correlated cases by layout before resolving model and input defaults.

        Returns
        -------
        tuple
            Each distinct layout and the compilation choices belonging to it.
        """
        if self.cases is None:
            geometries = replace(self, parallelism=None)
            return tuple((layout, geometries) for layout in self.parallelism or (None,))
        layouts: list[Parallelism | None] = []
        groups: list[list[BuildCase]] = []
        for case in self.cases:
            if case.parallelism not in layouts:
                layouts.append(case.parallelism)
                groups.append([])
            groups[layouts.index(case.parallelism)].append(
                replace(case, parallelism=None)
            )
        return tuple(
            (
                layout,
                BuildCandidates(
                    cases=cases,
                    microbatch_limits=self.microbatch_limits,
                    typical=self.typical,
                ),
            )
            for layout, cases in zip(layouts, groups, strict=True)
        )

    def __post_init__(self) -> None:
        object.__setattr__(self, "typical", mapping(self.typical, "typical"))
        limits = mapping(self.microbatch_limits, "microbatch_limits")
        for name, value in limits.items():
            integer(value, name, minimum=1)
        object.__setattr__(self, "microbatch_limits", limits)
        object.__setattr__(
            self,
            "microbatch_sizes",
            positive_choices(self.microbatch_sizes, "microbatch_sizes"),
        )
        if self.parallelism is not None:
            if (
                not isinstance(self.parallelism, (tuple, list))
                or not 1 <= len(self.parallelism) <= 256
            ):
                raise ValueError("parallelism requires between 1 and 256 layouts")
            layouts = tuple(_layout(value) for value in self.parallelism)
            if any(v in layouts[:i] for i, v in enumerate(layouts)):
                raise ValueError("duplicate parallelism choices")
            object.__setattr__(self, "parallelism", layouts)
        for name in ("chunking", "graph_pair_policies", "partitioning", "cases"):
            values = getattr(self, name)
            if values is None:
                continue
            if not isinstance(values, (list, tuple)) or not values:
                raise ValueError(f"{name} must be a nonempty sequence")
            kind = BuildCase if name == "cases" else Policy
            choices = tuple(
                None
                if value is None and name in ("chunking", "graph_pair_policies")
                else record(kind, value, name)
                for value in values
            )
            if any(v in choices[:i] for i, v in enumerate(choices)):
                raise ValueError(f"duplicate {name} choices")
            object.__setattr__(self, name, choices)
        if self.cases is not None and any(
            value is not None
            for value in (
                self.microbatch_sizes,
                self.chunking,
                self.graph_pair_policies,
                self.partitioning,
                self.parallelism,
            )
        ):
            raise ValueError("complete build cases cannot be mixed with candidate axes")


@dataclass(frozen=True)
class MeasurementConfig(Record):
    """Bounds on how each task is timed during preparation.

    Time floors count device time; wall-time limits bound further runs.
    Timing stops once the minimum count, the device-time floor and both
    stability checks are met, or at a wall-time or count limit. Counts are at
    least one; durations and thresholds are at least zero.

    Parameters
    ----------
    conditioning_seconds : float, default 0.25
        Device time, in seconds, to run a task before timing it. Zero
        disables this floor.
    conditioning_wall_seconds : float, default 3.0
        Wall-time limit, in seconds, on conditioning runs.
    conditioning_max_samples : int, default 32
        Maximum conditioning runs, even if the time floor is unmet.
    minimum_samples : int, default 3
        Timing samples always taken.
    maximum_samples : int, default 128
        Maximum timing samples, at least ``minimum_samples``.
    measurement_seconds : float, default 0.18
        Device time, in seconds, to accumulate across timing samples. Zero
        disables this floor.
    measurement_wall_seconds : float, default 2.0
        Wall-time limit, in seconds, on timing samples after the minimum
        count.
    relative_mad_threshold : float, default 0.03
        Largest median absolute deviation, as a fraction of the median, at
        which samples are stable.
    half_drift_threshold : float, default 0.03
        Largest difference between the medians of the first and second half
        of the samples, as a fraction of the overall median, at which samples
        are stable.
    """

    conditioning_seconds: float = 0.25
    conditioning_wall_seconds: float = 3.0
    conditioning_max_samples: int = 32
    minimum_samples: int = 3
    maximum_samples: int = 128
    measurement_seconds: float = 0.18
    measurement_wall_seconds: float = 2.0
    relative_mad_threshold: float = 0.03
    half_drift_threshold: float = 0.03

    def __post_init__(self) -> None:
        counts = {"conditioning_max_samples", "minimum_samples", "maximum_samples"}
        for name, value in self.to_dict().items():
            if name in counts:
                integer(value, name, minimum=1)
            else:
                number(value, name, minimum=0)
        if self.maximum_samples < self.minimum_samples:
            raise ValueError("maximum_samples must be >= minimum_samples")


@dataclass(frozen=True)
class PlanningOptions(Record):
    """How planning searches for each worker's Plan.

    A field left out inherits the preparation preset, then the engine
    default.

    Parameters
    ----------
    microbatch_counts : sequence of int, optional
        Candidate numbers of microbatches per update on each worker, each at
        least one and without duplicates. Schedules whose padded size exceeds
        the batch limits are rejected. The engine default is ``(1,)``.
    search : mapping, optional
        Complete search settings, with ``"generic"`` and ``"algorithm"``
        entries in the engine's ``SearchOptions`` record form; a partial or
        extended record is refused.
    workers : int, optional
        Threads the search uses, at least zero. Zero uses every available
        logical CPU and one searches serially. It changes how long planning
        takes, not its result. The engine default is zero.
    recompute_fractions : sequence of numbers or str, optional
        Fractions of flexible groups that PressureFit may recompute. Supply
        numbers between zero and one or exact fractions such as ``"1/3"``.
    tail_save_counts : sequence of int, optional
        Numbers of final eligible forward invocations to save in each pass.
        Each count is tried with each recompute fraction on the remaining groups.
    communication : TransferRates, optional
        Apply a named timing scenario when the service plans. Measurement
        exports retain the original hardware observations.
    """

    microbatch_counts: Sequence[int] | None = None
    search: Mapping[str, Value] | None = None
    workers: int | None = None
    recompute_fractions: Sequence[float | str] | None = None
    tail_save_counts: Sequence[int] | None = None

    communication: TransferRates | None = None

    def __post_init__(self) -> None:
        if self.communication is not None:
            object.__setattr__(
                self,
                "communication",
                record(TransferRates, self.communication, "communication"),
            )
        object.__setattr__(
            self,
            "microbatch_counts",
            positive_choices(self.microbatch_counts, "microbatch_counts"),
        )
        if self.search is not None:
            # SearchOptions.to_dict() is the existing engine's portable question.
            # Its operational worker count is supplied separately here.
            object.__setattr__(self, "search", mapping(self.search, "search"))
        if self.workers is not None:
            integer(self.workers, "workers")
        if self.recompute_fractions is not None:
            values = self.recompute_fractions
            if not isinstance(values, (list, tuple)) or not values:
                raise ValueError("recompute_fractions must be a nonempty sequence")
            try:
                fractions = sorted({Fraction(str(value)) for value in values})
            except (ValueError, ZeroDivisionError) as error:
                raise ValueError("invalid recompute fraction") from error
            if fractions[0] < 0 or fractions[-1] > 1:
                raise ValueError("recompute fractions must be between zero and one")
            object.__setattr__(
                self, "recompute_fractions", tuple(str(value) for value in fractions)
            )
        if self.tail_save_counts is not None:
            counts = self.tail_save_counts
            if not isinstance(counts, (list, tuple)) or not counts:
                raise ValueError("tail_save_counts must be a nonempty sequence")
            object.__setattr__(
                self,
                "tail_save_counts",
                tuple(sorted({integer(value, "tail_save_counts") for value in counts})),
            )

    def to_dict(self) -> dict[str, Any]:
        # Resolved settings store the options in the algorithm's plan key.
        # Keep existing workload and artifact identities when no override was given.
        values = super().to_dict()
        for name in ("recompute_fractions", "tail_save_counts", "communication"):
            if values[name] is None:
                del values[name]
        return values


@dataclass(frozen=True)
class PresetDefaults(Record):
    """Phase defaults supplied by an installed workload component.

    A setting left out inherits the installed preparation preset, then the
    engine default. A preview's ``config.preparation`` reports every resolved
    choice and its origin.

    Parameters
    ----------
    build : BuildOptions, default BuildOptions()
        Policy choices fixed for every build case.
    candidates : BuildCandidates, default BuildCandidates()
        Build cases to prepare and compare.
    measurement : MeasurementConfig, optional
        Task timing bounds.
    planning : PlanningOptions, default PlanningOptions()
        Plan search settings.
    preset : str, optional
        Exact ID of the installed preparation preset, such as
        ``"localmotion/stacked@1"``. None uses the preset the model
        names, or ``"localmotion/stacked@1"`` if it names none.
    reuse : mapping, default {}
        Earlier measurements to reuse, as
        `PreparationHandle.reuse
        <localmotion_client.preparation.PreparationHandle.reuse>` gives them
        for a completed preparation the caller owns. A case with a matching
        capture reuses its build, and its measurements when the measurement
        settings and headroom also match; other cases are prepared again.
    external_headroom_bytes : int, optional
        Device memory, in bytes, reserved on each worker outside its
        execution pool for allocations the Plan does not manage. At least
        zero; it counts toward the `Memory` device budget. None inherits the
        preset, then 512 MiB.

    Raises
    ------
    ValueError
        If a choice fixed in ``build`` is also a candidate axis or is
        repeated in a build case.
    """

    build: BuildOptions = field(default_factory=BuildOptions)
    candidates: BuildCandidates = field(default_factory=BuildCandidates)
    measurement: MeasurementConfig | None = None
    planning: PlanningOptions = field(default_factory=PlanningOptions)
    preset: str | None = None
    reuse: Mapping[str, Value] = field(default_factory=dict)
    external_headroom_bytes: int | None = None

    def __post_init__(self) -> None:
        if self.external_headroom_bytes is not None:
            integer(self.external_headroom_bytes, "external_headroom_bytes")
        for name, kind in (
            ("build", BuildOptions),
            ("candidates", BuildCandidates),
            ("planning", PlanningOptions),
        ):
            object.__setattr__(self, name, record(kind, getattr(self, name), name))
        if self.measurement is not None:
            object.__setattr__(
                self,
                "measurement",
                record(MeasurementConfig, self.measurement, "measurement"),
            )
        if self.preset is not None:
            text(self.preset, "preset")
        object.__setattr__(self, "reuse", mapping(self.reuse, "reuse"))
        fixed = self.build.values.keys()
        for axis, option in (
            ("chunking", "chunking"),
            ("graph_pair_policies", "graph_pair_policy"),
        ):
            if getattr(self.candidates, axis) is not None and option in fixed:
                raise ValueError(f"{option} is both a fixed value and a candidate axis")
        for case in self.candidates.cases or ():
            if overlap := fixed & case.build.values.keys():
                raise ValueError(f"build case repeats fixed choices: {sorted(overlap)}")


# Saved setup records use the original nested keys. Calls accept phase keywords.
PHASE_ARGUMENTS = {
    "build_candidates": "candidates",
    "measurement": "measurement",
    "planning": "planning",
    "preparation_preset": "preset",
    "reuse": "reuse",
    "external_headroom_bytes": "external_headroom_bytes",
}


def phase_options(keywords: Mapping[str, Any]) -> PresetDefaults:
    return PresetDefaults(
        **{
            PHASE_ARGUMENTS[key]: value
            for key, value in keywords.items()
            if value is not None
        }
    )
