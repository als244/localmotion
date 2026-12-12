"""Model export and stage capture without runtime storage or an ArtifactStore."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.utils._pytree import TreeSpec, tree_flatten

from localmotion.diagnostics.progress import timed
from localmotion.errors import CaptureError
from localmotion.pytorch.capture.artifacts import (
    GraphArtifact,
    capture_forward_stage_artifacts,
)
from localmotion.pytorch.capture.export import ExportCapture, capture_forward
from localmotion.pytorch.capture.fake import fake_device_inputs, fake_device_model
from localmotion.pytorch.capture.forward import restore_module_paths, select_forward
from localmotion.pytorch.capture.inputs import flat_runtime_arguments
from localmotion.pytorch.guards import InputSignature, capture_input_signature
from localmotion.pytorch.partition import (
    PartitionedExport,
    PartitionSpec,
    partition_export,
)

from .constants import literal_values
from .file_embedding import logical_roots, specialize_file_lookups
from .mapped import FileCache
from .outputs import own_public_outputs


@dataclass(frozen=True)
class ForwardCapture:
    model: nn.Module
    exported: ExportCapture
    partitioned: PartitionedExport
    artifacts: tuple[GraphArtifact, ...]
    output_tree: TreeSpec
    input_signature: InputSignature
    output_literals: tuple[tuple[int, Any], ...]
    constant_values: Mapping[str, torch.Tensor]


@timed("Capture forward graph")
def capture_forward_model(
    model: nn.Module,
    args: Sequence[Any],
    kwargs: Mapping[str, Any],
    *,
    forward_fn: Callable[..., Any] | None,
    partition: PartitionSpec,
    device_index: int,
    preserve_buffers: Sequence[str] = (),
    caches: Mapping[str, FileCache] | None = None,
) -> ForwardCapture:
    if preserve_buffers:
        from localmotion.pytorch.capture.buffers import preserved_buffer_names

        preserve_buffers = preserved_buffer_names(model, preserve_buffers)
    signature = capture_input_signature((tuple(args), dict(kwargs)))
    mode = FakeTensorMode(allow_non_fake_inputs=True)
    replica = fake_device_model(model, mode, device_index=device_index)
    view = select_forward(replica, forward_fn) if forward_fn is not None else None
    fake_args, fake_kwargs = fake_device_inputs(
        (tuple(args), dict(kwargs)), mode, device_index=device_index
    )
    with mode, torch.no_grad():
        try:
            output_values, output_tree = tree_flatten(
                replica(*fake_args, **fake_kwargs)
            )
        except Exception as error:
            raise CaptureError(f"forward output capture failed: {error}") from error
        exported = capture_forward(replica, fake_args, kwargs=fake_kwargs)
        if view is not None:
            restore_module_paths(exported, replica, view)
        if caches:
            exported = specialize_file_lookups(exported, caches)
        constants = literal_values(exported)
        own_public_outputs(exported)
        if preserve_buffers:
            from localmotion.pytorch.capture.buffers import preserve_buffers as preserve

            exported = preserve(exported, preserve_buffers)
        roots = tuple(
            flat_runtime_arguments(
                exported,
                model,
                args,
                kwargs=kwargs,
                constant_values=constants,
                nonresident_parameters=frozenset(caches or ()),
            )
        )
        partitioned = partition_export(
            exported,
            replica,
            partition=partition,
            representative_root_inputs=roots,
            derive_controls=False,
        )
        artifacts = capture_forward_stage_artifacts(partitioned)
        if caches:
            partitioned = logical_roots(partitioned, replica, caches)
    return ForwardCapture(
        replica,
        exported,
        partitioned,
        artifacts,
        output_tree,
        signature,
        tuple(
            (index, value)
            for index, value in enumerate(output_values)
            if not isinstance(value, torch.Tensor)
        ),
        constants,
    )
