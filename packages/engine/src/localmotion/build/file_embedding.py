"""Specialize frozen lookup inputs without changing model or checkpoint shapes."""

from collections.abc import Mapping
from dataclasses import replace

import torch
from torch.export.graph_signature import InputKind

from localmotion.pytorch.capture.export import ExportCapture
from localmotion.pytorch.partition import PartitionedExport
from localmotion.task.inputs import TaskInputRole

from .mapped import FileCache


def specialize_file_lookups(
    capture: ExportCapture, caches: Mapping[str, FileCache], *, prefix: str = ""
) -> ExportCapture:
    from localmotion.pytorch.file_embedding import FILE_EMBEDDING

    program = capture.exported_program
    flat = list(capture.flat_inputs)
    placeholders = (n for n in program.graph.nodes if n.op == "placeholder")
    for index, (node, spec) in enumerate(
        zip(placeholders, program.graph_signature.input_specs, strict=True)
    ):
        if spec.kind != InputKind.PARAMETER or spec.target is None:
            continue
        cache = caches.get(spec.target.removeprefix(prefix))
        if cache is None:
            continue
        for user in tuple(node.users):
            op = str(user.target)
            args = user.args
            scale = None
            if op == "aten.embedding.default" and args[0] is node:
                indices = args[1]
            elif (
                op == "aten.index_select.default"
                and args[0] is node
                and args[1] in (0, -2)
                and isinstance(args[2], torch.fx.Node)
                and args[2].meta["val"].ndim == 1
            ):
                indices = args[2]
            elif (
                op == "mlops.embedding_builtin_deterministic_fwd.default"
                and args[1] is node
            ):
                indices = args[0]
            elif op == "mlops.scaled_fp8_embedding.default" and args[1] is node:
                indices, scale = args[0], args[2]
            else:
                raise ValueError(
                    f"{spec.target}: SSD placement supports row lookups only, got {op}"
                )
            user.target = FILE_EMBEDDING
            user.args = (indices, node, scale)
            user.kwargs = {}
        # Export owns a separate state dictionary. Only task inputs have the
        # cache shape. Lowering registers the original module's logical weight.
        value = node.meta["val"]
        compact = torch.nn.Parameter(
            value.new_empty((cache.rows, value.size(1))), requires_grad=False
        )
        node.meta["val"] = compact
        program.state_dict[spec.target] = compact
        flat[index] = compact
    program.graph.lint()
    program.graph_module.recompile()
    return replace(capture, flat_inputs=tuple(flat))


def logical_roots(
    partitioned: PartitionedExport,
    replica: torch.nn.Module,
    caches: Mapping[str, FileCache],
    *,
    prefix: str = "",
) -> PartitionedExport:
    """Link each compiled cache input back to the model object for lowering."""
    roots = list(partitioned.root_inputs)
    for i, provenance in enumerate(partitioned.root_input_provenance):
        if provenance.role is TaskInputRole.PARAMETER and provenance.source:
            name = provenance.source.removeprefix(prefix)
            if name in caches:
                roots[i] = replica.get_parameter(name)
    return replace(partitioned, root_inputs=tuple(roots))
