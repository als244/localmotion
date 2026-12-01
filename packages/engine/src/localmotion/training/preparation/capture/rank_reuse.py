"""Share one unfinalized capture across equivalent logical ranks on one device."""

from dataclasses import replace
from hashlib import sha256
from pathlib import Path

from localmotion.artifacts._values import digest
from localmotion.artifacts.program import Program
from localmotion.training.inputs.adapters import AdaptedInputs
from localmotion.training.preparation.capture.allocation_coverage import (
    allocation_coverage,
)
from localmotion.training.preparation.capture.templates import CaptureTemplate


def _capture_identity(template: CaptureTemplate, example: AdaptedInputs) -> str:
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
    return digest((signature, frames, regions, template.binding.tensor_shapes))


class RankCaptures:
    """Representatives already written by a single-device prebuild invocation."""

    def __init__(self, directory: Path) -> None:
        self.directory = directory
        self.sources: dict[str, str] = {}

    def reuse(
        self, template: CaptureTemplate, example: AdaptedInputs
    ) -> Program | None:
        source = self.sources.setdefault(
            _capture_identity(template, example), template.id
        )
        if source == template.id:
            return None
        program = Program.load(self.directory / f"{source}.lm")
        signature = template.signature()
        rebound = replace(
            program,
            bindings={
                **program.bindings,
                "preparation_template": signature,
                "training_operation": {
                    **program.bindings["training_operation"],
                    **signature["binding"],
                },
            },
        )
        print(f"Reuse capture {source[:12]} for {template.id[:12]}", flush=True)
        return replace(
            rebound,
            bindings={
                **rebound.bindings,
                "allocation_coverage": allocation_coverage(template, rebound),
            },
        )
