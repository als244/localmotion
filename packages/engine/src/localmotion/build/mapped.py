"""Resolve mapped memory placement by logical parameter name before finalization."""

from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from typing import Any

from torch import nn

from localmotion.artifacts._values import digest, plain
from localmotion.artifacts.program import Program, TaskDefinition
from localmotion.ir import SharedResidencyPolicy, TaskSpec
from localmotion.parallelism.selectors import select, validate_selectors
from localmotion.schema import TASK_FORM_KEY


def parameter_placements(
    named: Iterable[tuple[str, int]],
    defaults: Mapping[str, str] | None,
    overrides: Mapping[str, str] | None,
) -> dict[str, str]:
    """Resolve selectors once for all names of each tied parameter."""
    groups: dict[int, list[str]] = defaultdict(list)
    for name, identity in named:
        groups[identity].append(name)
    names = [name for group in groups.values() for name in group]
    for patterns in (defaults, overrides):
        if patterns:
            validate_selectors(names, patterns)
            if any(value not in ("host", "ssd") for value in patterns.values()):
                raise ValueError("mapped parameter placement must be host or ssd")
    selected = {}
    for names in groups.values():
        placement = select(names, overrides or {}, select(names, defaults or {}, None))
        if placement is not None:
            selected.update(dict.fromkeys(names, placement))
    return selected


def model_placements(
    model: nn.Module, overrides: Mapping[str, str] | None
) -> dict[str, str]:
    return parameter_placements(
        (
            (name, id(value))
            for name, value in model.named_parameters(remove_duplicate=False)
        ),
        getattr(model, "mapped_parameters", None),
        overrides,
    )


@dataclass(frozen=True)
class FileCache:
    rows: int
    row_bytes: int
    double_buffer: bool = False

    @property
    def nbytes(self) -> int:
        # Contiguous rows, then one naturally aligned int64 slot per lookup.
        bank = (self.rows * self.row_bytes + 7) // 8 * 8 + self.rows * 8
        return bank * (2 if self.double_buffer else 1)


def file_caches(
    model: nn.Module,
    placements: Mapping[str, str],
    selectors: Mapping[str, int] | None,
) -> dict[str, FileCache]:
    if not selectors and "ssd" not in placements.values():
        return {}
    selectors = selectors or {}
    parameters = dict(model.named_parameters(remove_duplicate=False))
    validate_selectors(tuple(parameters), selectors)
    if any(type(n) is not int or n < 1 for n in selectors.values()):
        raise ValueError("ssd_cache_rows must give a positive row capacity")
    groups: dict[int, list[str]] = defaultdict(list)
    for name, value in parameters.items():
        groups[id(value)].append(name)
    result = {}
    for names in groups.values():
        name = names[0]
        capacity = select(names, selectors, None)
        if placements.get(name) != "ssd":
            if capacity is not None:
                raise ValueError(f"{name}: ssd_cache_rows requires SSD placement")
            continue
        table = parameters[name]
        if table.requires_grad:
            raise ValueError(
                f"{name}: SSD placement requires a frozen table. Use host for training"
            )
        if (
            table.ndim != 2
            or not table.numel()
            or not table.is_contiguous()
            or table.storage_offset()
            or table.untyped_storage().nbytes() != table.nbytes
        ):
            raise ValueError(f"{name}: SSD placement requires a contiguous 2D table")
        row_bytes = table.size(1) * table.element_size()
        hints = getattr(model, "ssd_prefetch_rows", {})
        ahead = max((hints.get(alias, 0) for alias in names), default=0)
        # An explicit smaller cache keeps the windowed, synchronous contract.
        rows = capacity or ahead or max(1, (64 << 20) // (row_bytes + 8))
        spec = FileCache(
            min(table.size(0), rows),
            row_bytes,
            double_buffer=bool(ahead and capacity is None and ahead <= table.size(0)),
        )
        result.update(dict.fromkeys(names, spec))
    return result


def map_parameters(
    program: Program, selected: Mapping[str, str], caches: Mapping[str, FileCache]
) -> Program:
    if not selected:
        return program
    aliases = {o.object_id: o.alias_group_id for o in program.objects}
    mapped = {
        aliases[row["object_id"]]: selected[row["name"]]
        for row in program.bindings["registrations"]
        if row["name"] in selected
    }
    layouts = {
        aliases[row["object_id"]]: caches[row["name"]]
        for row in program.bindings["registrations"]
        if row["name"] in caches
    }
    if layouts:
        for row in program.bindings["registrations"]:
            layout = layouts.get(aliases[row["object_id"]])
            if layout is not None and layout != caches.get(row["name"]):
                raise ValueError(
                    "all views of an SSD table must use the same row cache"
                )
    for row in program.bindings.get("gradients", ()):
        name = row["parameter_name"]
        if name in selected:
            mapped[aliases[row["gradient_object_id"]]] = selected[name]
    # Master weights and optimizer moments follow the parameter. Scalar step
    # counters retain their normal placement.
    for row in program.bindings.get("optimizer_bindings", ()):
        if (
            row.get("object_id") is not None
            and row.get("parameter_name") in selected
            and row["role"] not in ("gradient", "compute_copy")
            and len(row["shape"]) > 0
        ):
            mapped[aliases[row["object_id"]]] = selected[row["parameter_name"]]
    if not mapped:
        return program

    bindings = plain(program.bindings)
    tasks, definitions, executables = _specialize_calls(
        program, bindings, mapped, aliases
    )
    writes = {aliases[m.object_id] for t in program.tasks for m in t.mutations}
    writes.update(aliases[o] for t in program.tasks for o in t.outputs)
    bindings["mapped_initial"] = sorted(mapped)
    if any(layout.double_buffer for layout in layouts.values()):
        bindings["mapped_prefetch"] = sorted(
            key for key, layout in layouts.items() if layout.double_buffer
        )
    bindings["mapped_gradients"] = sorted(
        {
            aliases[row["gradient_object_id"]]
            for row in bindings.get("gradients", ())
            if row["parameter_name"] in selected
        }
    )
    return replace(
        program,
        bindings=bindings,
        alias_groups=tuple(
            replace(
                a,
                mapped_backing=mapped[a.alias_group_id],
                mapped_cache_bytes=(
                    layouts[a.alias_group_id].nbytes
                    if a.alias_group_id in layouts
                    else None
                ),
                shared_residency=SharedResidencyPolicy.SHARED_WRITABLE_CAUSAL
                if a.alias_group_id in writes
                else SharedResidencyPolicy.SHARED_READ_ONLY,
            )
            if a.alias_group_id in mapped
            else a
            for a in program.alias_groups
        ),
        initial_residency=tuple(
            r for r in program.initial_residency if r.alias_group_id not in mapped
        ),
        final_residency=tuple(
            r for r in program.final_residency if r.alias_group_id not in mapped
        ),
        tasks=tasks,
        task_definitions=definitions,
        executables=executables,
    )


def _specialize_calls(
    program: Program,
    bindings: dict[str, Any],
    mapped: Mapping[str, str],
    aliases: Mapping[str, str],
) -> tuple[tuple[TaskSpec, ...], tuple[TaskDefinition, ...], dict[str, bytes]]:
    """Measure identical code separately for each input placement."""
    definitions = {item.measurement_key: item for item in program.task_definitions}
    specializations: dict[str, dict[str, dict[str, str]]] = defaultdict(dict)

    def specialize(key: str, slots: Iterable[Mapping[str, Any]]) -> str:
        pattern = {
            str(s["leaf_index"]): mapped[aliases[s["object_id"]]]
            for s in slots
            if aliases[s["object_id"]] in mapped
        }
        selected = digest({"code": key, "mapped": pattern}) if pattern else key
        specializations[key][selected] = pattern
        return selected

    entries = {entry["task_id"]: entry for entry in bindings["entrypoints"]}
    tasks = tuple(
        replace(
            task,
            measurement_id=specialize(
                task.measurement_id, entries[task.task_id]["input_slots"]
            ),
        )
        if task.task_id in entries
        else task
        for task in program.tasks
    )
    for inventory in bindings.get("training_templates", ()):
        for stage in inventory:
            for form in stage:
                for phase in ("forward", "backward"):
                    if phase in form:
                        component = form[phase]
                        component[TASK_FORM_KEY] = specialize(
                            component[TASK_FORM_KEY], component["inputs"]
                        )
    for component in bindings.get("optimizer_templates", ()):
        component[TASK_FORM_KEY] = specialize(
            component[TASK_FORM_KEY], component["inputs"]
        )

    executables = dict(program.executables)
    metadata_tables = (
        "compiler_memory",
        "manifests",
        "task_metadata",
        "operator_dependencies",
    )
    for original, variants in specializations.items():
        source = definitions[original]
        for key, pattern in variants.items():
            if key == original:
                continue
            if original not in executables:
                raise ValueError(f"collective {source.name} requires a device buffer")
            for table in metadata_tables:
                if original in bindings.get(table, {}):
                    bindings[table][key] = bindings[table][original]
            bindings["task_inputs"][key] = {
                **bindings["task_inputs"][original],
                "mapped_inputs": pattern,
            }
            definitions[key] = replace(
                source,
                measurement_key=key,
                compatibility_digest=digest(
                    {"task": source.compatibility_digest, "mapped_inputs": pattern}
                ),
            )
            executables[key] = executables[original]
        if original not in variants:
            del definitions[original], executables[original]
            for table in ("task_inputs", *metadata_tables):
                bindings.get(table, {}).pop(original, None)
    return tasks, tuple(definitions.values()), executables
