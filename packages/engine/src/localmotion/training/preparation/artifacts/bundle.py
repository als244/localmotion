"""Self-contained prepared Plans, without live weights or hidden preparation."""

from __future__ import annotations

import hashlib
import os
import zipfile
from collections.abc import Mapping
from dataclasses import dataclass, replace
from functools import partial
from types import MappingProxyType
from typing import Any, BinaryIO, ClassVar

from localmotion.artifacts._values import digest, freeze, plain
from localmotion.artifacts.archive import Artifact, _json_object
from localmotion.artifacts.measured_program import MeasuredProgram
from localmotion.artifacts.plan import Plan
from localmotion.serialization.sharing import share
from localmotion.training.components.registry import Registry
from localmotion.training.preparation.artifacts.manifest import manifest
from localmotion.training.preparation.capture.templates import capture_inventory
from localmotion.training.preparation.configuration.layouts import prepare_layouts
from localmotion.training.preparation.identity import without_initialization
from localmotion.training.preparation.planning.records import PreparedPlans
from localmotion.training.preparation.planning.sharing import plan_sources
from localmotion.training.preparation.setup import resolve_plan_setup
from localmotion_client._records import integer
from localmotion_client.protocol.training import ResolvedTraining

_PLAN_METADATA_LIMIT = 16 << 30


@dataclass(frozen=True)
class TrainingBundle(Artifact):
    """An inspectable archive of executable plans and their admission evidence.

    Raw loading verifies the archive and decodes CPU artifacts. Rechecking also
    requires the declared component sources and their runtime contracts. Neither path
    constructs a model, initializes weights, measurements, or searches for a Plan.
    """

    artifact_kind: ClassVar[str] = "training_bundle"
    shared_metadata: ClassVar[bool] = True
    # Bound the expanded records even when the binary tables share subtrees.
    metadata_limit_bytes: ClassVar[int | None] = _PLAN_METADATA_LIMIT
    payload_limit_bytes: ClassVar[int | None] = 8 << 30
    config: ResolvedTraining
    sources: Mapping[str, MeasuredProgram]
    plans: Mapping[int, Mapping[str, Plan]]
    metadata: Mapping[str, Any]

    def __post_init__(self) -> None:
        if not isinstance(self.config, ResolvedTraining):
            raise TypeError("bundle config must be ResolvedTraining")
        for key, source in self.sources.items():
            _identity(key)
            if not isinstance(source, MeasuredProgram):
                raise TypeError("bundle sources must be MeasuredPrograms")
        for rank, plans in self.plans.items():
            integer(rank, "logical rank")
            for key, plan in plans.items():
                _identity(key)
                if not isinstance(plan, Plan):
                    raise TypeError("bundle plans must be Plans")
        object.__setattr__(self, "sources", MappingProxyType(dict(self.sources)))
        object.__setattr__(
            self,
            "plans",
            MappingProxyType(
                {
                    rank: MappingProxyType(dict(plans))
                    for rank, plans in self.plans.items()
                }
            ),
        )
        object.__setattr__(self, "metadata", freeze(self.metadata))

    @classmethod
    def from_prepared(
        cls, prepared: PreparedPlans, sources: Mapping[str, MeasuredProgram]
    ) -> TrainingBundle:
        """Retain only the captures needed by the admitted capability family."""
        if sources.keys() != prepared.inventory.templates.keys():
            raise ValueError(
                "provide source measurements for exactly the capture inventory"
            )
        needed = {
            use.template
            for rows in prepared.families.values()
            for candidate in rows
            for worker in candidate.source.workers.values()
            for use in (worker.main, worker.optimizer)
            if use is not None
        } | plan_sources(prepared.plans)
        return cls(
            prepared.inventory.layouts.setup.config,
            {key: sources[key] for key in sorted(needed)},
            prepared.plans,
            manifest(prepared),
        )

    def with_initialization(self, config: ResolvedTraining) -> TrainingBundle:
        """Retain executable Plans while selecting fresh weights or a checkpoint.

        Execution validates the saved computation independently of initialization.
        Weight provenance, capture and default/override provenance can change.
        """
        if without_initialization(config) != without_initialization(self.config):
            raise ValueError(
                "saved Plans differ from the resolved computation settings"
            )
        return replace(self, config=config)

    @property
    def topology(self) -> Mapping[str, tuple[int, ...]]:
        """Measured host membership shared by the distributed schedules."""
        for schedules in self.plans.values():
            for plan in schedules.values():
                return plan.communication_info.topology
        raise ValueError("saved Plans contain no rank schedule")

    def recheck(self, registry: Registry) -> PreparedPlans:
        """Fail closed on missing/changed capabilities; never repair or replan."""
        from localmotion.training.preparation.artifacts.validation import recheck_bundle

        setup = resolve_plan_setup(registry, self.config, check_weights=False)
        return recheck_bundle(self, capture_inventory(prepare_layouts(setup)))

    def to_dict(self) -> dict[str, Any]:
        return self._value(checksums=True)

    def _archive_value(self) -> dict[str, Any]:
        # The archive checks the entire metadata table and every binary blob.
        # Nested checksums would serialize/hash the expanded shared tree again
        # on load. Source identities and Plan admission checks remain unchanged.
        return self._value(checksums=False)

    def _value(self, *, checksums: bool) -> dict[str, Any]:
        # The planner shares an immutable Plan across equivalent workers. Record
        # its owners explicitly so the expansion guard counts the schedule once.
        # Never infer sharing from a name, timing estimate or logical layout.
        owners: dict[tuple[str, int], list[int]] = {}
        if not checksums and len(self.plans) > 1:
            for rank, plans in sorted(self.plans.items()):
                for key, plan in sorted(plans.items()):
                    owners.setdefault((key, id(plan)), []).append(rank)
        grouped = any(len(ranks) > 1 for ranks in owners.values())
        return {
            "version": 3 if grouped else (1 if checksums else 2),
            "config": self.config.to_dict(),
            "sources": [
                {"id": key, **_saved(source, checksums=checksums)}
                for key, source in sorted(self.sources.items())
            ],
            ("shared_plans" if grouped else "plans"): [
                {
                    "ranks": ranks,
                    "id": key,
                    "value": self.plans[ranks[0]][key]._archive_value(),
                }
                for (key, _), ranks in owners.items()
            ]
            if grouped
            else [
                {
                    "rank": rank,
                    "id": key,
                    **_saved(plan, checksums=checksums),
                }
                for rank, plans in sorted(self.plans.items())
                for key, plan in sorted(plans.items())
            ],
            "metadata": plain(self.metadata) if checksums else self.metadata,
        }

    def _archive_payloads(self) -> Mapping[str, bytes]:
        return {
            key: value
            for artifact in (
                *self.sources.values(),
                *(p for ps in self.plans.values() for p in ps.values()),
            )
            for key, value in artifact._archive_payloads().items()
        }

    @classmethod
    def from_dict(
        cls, value: dict[str, Any], *, payloads: Mapping[str, bytes] | None = None
    ) -> TrainingBundle:
        grouped = value.get("version") == 3
        field = "shared_plans" if grouped else "plans"
        if (
            set(value) != {"version", "config", "sources", field, "metadata"}
            or type(value["version"]) is not int
            or value["version"] not in (1, 2, 3)
        ):
            raise ValueError("unsupported training bundle schema")
        config = ResolvedTraining.from_dict(value["config"])
        checksums = value["version"] == 1
        sources = {}
        for row in value["sources"]:
            _entry(row, {"id", "value"}, checksums=checksums)
            key = _identity(row["id"])
            if key in sources:
                raise ValueError("duplicate bundle source")
            sources[key] = MeasuredProgram.from_dict(row["value"], payloads=payloads)
        plans: dict[int, dict[str, Plan]] = {}
        for row in value[field]:
            _entry(
                row,
                {"ranks" if grouped else "rank", "id", "value"},
                checksums=checksums,
            )
            ranks = row["ranks"] if grouped else [row["rank"]]
            if not isinstance(ranks, list) or not ranks:
                raise ValueError("expected nonempty bundle Plan ranks")
            key = _identity(row["id"])
            value_row = row["value"]
            plan = share(
                Plan,
                value_row,
                partial(Plan.from_dict, value_row, payloads=payloads),
            )
            previous = -1
            for owner in ranks:
                rank = integer(owner, "logical rank")
                if grouped and not previous < rank < config.parallelism.world_size:
                    raise ValueError("invalid bundle Plan rank order or range")
                if key in plans.setdefault(rank, {}):
                    raise ValueError("duplicate bundle Plan")
                plans[rank][key] = plan
                previous = rank
        return cls(config, sources, plans, value["metadata"])


def read_saved_plan_config(
    source: str | os.PathLike[str] | BinaryIO,
    *,
    max_metadata_bytes: int = _PLAN_METADATA_LIMIT,
) -> ResolvedTraining:
    """Read ``ResolvedTraining`` from a saved Plans archive without loading blobs."""
    with zipfile.ZipFile(source) as archive:
        entries = {entry.filename: entry for entry in archive.infolist()}
        metadata_names = entries.keys() & {"artifact.json", "artifact.bin"}
        if (
            len(entries) != len(archive.infolist())
            or "manifest.json" not in entries
            or len(metadata_names) != 1
        ):
            raise ValueError("invalid Plans archive contents")
        metadata_name = next(iter(metadata_names))
        metadata_bytes = sum(
            entries[name].file_size for name in ("manifest.json", metadata_name)
        )
        if metadata_bytes > max_metadata_bytes:
            raise ValueError("Plans archive exceeds metadata byte limit")
        manifest_data = _json_object(archive.read("manifest.json"))
        version = manifest_data.get("version")
        kind = manifest_data.get("kind")
        if (
            manifest_data.get("format") != "localmotion.phase-artifact"
            or type(version) is not int
            or version not in (1, 2)
            or kind not in ("training_bundle", "local_training_plans")
            or manifest_data.get("payload") != metadata_name
            or metadata_name != ("artifact.bin" if version == 2 else "artifact.json")
        ):
            raise ValueError("artifact is not a saved Plans archive")
        data = archive.read(metadata_name)
        if hashlib.sha256(data).hexdigest() != manifest_data.get("sha256"):
            raise ValueError("Plans archive metadata checksum mismatch")
    if version == 2:
        from localmotion.serialization.tables import decode as decode_tables

        value, _ = decode_tables(data, expanded_limit=max_metadata_bytes)
    else:
        value = _json_object(data)
    if not isinstance(value, dict) or not isinstance(value.get("config"), Mapping):
        raise ValueError("Plans archive has no resolved training configuration")
    return ResolvedTraining.from_dict(value["config"])


def _identity(value: object) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(c not in "0123456789abcdef" for c in value)
    ):
        raise ValueError("bundle identity must be a SHA-256 digest")
    return value


def _entry(row: Mapping[str, Any], keys: set[str], *, checksums: bool) -> None:
    if set(row) != (keys | {"digest"} if checksums else keys) or (
        checksums and row["digest"] != digest(row["value"])
    ):
        raise ValueError("bundle artifact identity differs from its saved value")


def _saved(artifact: Artifact, *, checksums: bool) -> dict[str, Any]:
    value = plain(artifact.to_dict()) if checksums else artifact._archive_value()
    return {"digest": digest(value), "value": value} if checksums else {"value": value}
