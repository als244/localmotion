"""Share one unfinalized capture across equivalent logical ranks on one device."""

from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from typing import Any

from localmotion.artifacts._values import digest
from localmotion.artifacts.program import Program
from localmotion.training.inputs.adapters import AdaptedInputs
from localmotion.training.preparation.capture.allocation_coverage import (
    allocation_coverage,
)
from localmotion.training.preparation.capture.templates import CaptureTemplate


def _capture_keys(
    template: CaptureTemplate, example: AdaptedInputs
) -> tuple[str, str | None]:
    signature = template.signature()
    del signature["id"]
    binding = signature["binding"]
    del binding["logical_rank"], binding["buffer"]
    inputs = template.binding.inputs
    layout = inputs.layout
    # The adapter can inspect the rank and fill metadata differently on each
    # worker. Compare the actual underlying buffers plus the slices that form
    # the model inputs. Their shared views, shapes and dtypes are in the ABI.
    frames = [
        (path, value.shape, value.strides, sha256(value.data).hexdigest())
        for path, value in sorted(inputs.frame_fields(example).items())
    ]
    regions = []
    for path in sorted(inputs.frame_sources.values()):
        shape = layout.buffer.fields[path]
        slices = layout.placement.region(path, shape, layout.logical_rank)
        regions.append(
            (
                path,
                [item.indices(size) for item, size in zip(slices, shape, strict=True)],
            )
        )
    exact = digest((signature, frames, regions, template.binding.tensor_shapes))
    if not (
        template.model_build.rank_independent_capture
        and template.binding.contract.objective.component.rank_independent_capture
    ):
        return exact, None

    from localmotion.pytorch.guards import capture_input_signature

    # Compare the tensors presented to the graph, not where a worker sliced
    # them out of a logical batch. Include strides, storage sizes and aliasing.
    arguments = template.binding.arguments(example)
    geometry = capture_input_signature(arguments).digest
    return exact, digest((signature, geometry, template.binding.tensor_shapes))


def _rebind_task_inputs(
    program: Program, template: CaptureTemplate, example: AdaptedInputs
) -> dict[str, Any] | None:
    """Regenerate direct control samples from this worker's ordered inputs.

    A stage output or a saved subview can require actual graph evaluation.
    Decline reuse if such a value is embedded in the measurement contract.
    """
    from torch.utils._pytree import tree_leaves

    from localmotion.pytorch.control_samples import encode_sample

    if "task_inputs" not in program.bindings or "root_sources" not in program.bindings:
        return None
    leaves = tree_leaves(template.binding.arguments(example))
    roots = {
        f"input_{row['root_index']}": leaves[row["user_leaf"]]
        for row in program.bindings["root_sources"]
        if row["kind"] == "USER_INPUT"
    }
    samples: dict[str, dict[str, Any]] = {}
    result = dict(program.bindings["task_inputs"])
    for key, task in result.items():
        provenance = list(task.get("provenance", ()))
        changed = False
        for index, item in enumerate(provenance):
            if item["role"] != "control" or not (
                {"value", "value_bytes"} & item.keys()
            ):
                continue
            name = item["source"]
            value = roots.get(name)
            geometry = task["tensor_geometry"][index]
            if (
                value is None
                or str(value.dtype) != geometry["dtype"]
                or value.shape != tuple(geometry["shape"])
                or value.stride() != tuple(geometry["stride"])
                or value.storage_offset() != geometry["storage_offset"]
            ):
                return None
            if name not in samples:
                samples[name] = encode_sample(value)
            provenance[index] = {**item, **samples[name]}
            changed = True
        if changed:
            result[key] = {**task, "provenance": provenance}
    return result


class RankCaptures:
    """Representatives already written by a single-device prebuild invocation."""

    def __init__(self, directory: Path) -> None:
        self.directory = directory
        self.sources: dict[str, str] = {}
        self.by_geometry: dict[str, str] = {}

    def reuse(
        self, template: CaptureTemplate, example: AdaptedInputs
    ) -> Program | None:
        exact, geometry = _capture_keys(template, example)
        source = self.sources.setdefault(exact, template.id)
        rebind = source == template.id
        if rebind:
            if geometry is None:
                return None
            source = self.by_geometry.setdefault(geometry, template.id)
            if source == template.id:
                return None
        program = Program.load(self.directory / f"{source}.lm")
        signature = template.signature()
        bindings = {
            **program.bindings,
            "preparation_template": signature,
            "training_operation": {
                **program.bindings["training_operation"],
                **signature["binding"],
            },
        }
        if rebind:
            tasks = _rebind_task_inputs(program, template, example)
            if tasks is None:
                return None
            bindings["task_inputs"] = tasks
        rebound = replace(program, bindings=bindings)
        print(f"Reuse capture {source[:12]} for {template.id[:12]}", flush=True)
        return replace(
            rebound,
            bindings={
                **rebound.bindings,
                "allocation_coverage": allocation_coverage(template, rebound),
            },
        )
