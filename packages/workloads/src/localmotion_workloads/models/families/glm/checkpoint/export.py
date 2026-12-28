"""Invert GLM's physical checkpoint layout for a dense text export."""

from contextlib import contextmanager

import torch
from mlops.kernels.block_fp8 import dequantize_blocks
from mlops.sequential_moe.precision.storage import materialize

from localmotion_workloads.initialization.checkpoint import bank, concatenated, tensor
from localmotion_workloads.models.families import family_module

from ..initialization.loader import Initialize
from .experts import _projections
from .tensors import physical_state


class GlmExport:
    def __init__(self, family):
        self.reader = family_module(family, "checkpoint").GLMCheckpoint
        self.embedding_key = self.reader.source_name("embed_tokens.weight")

    @contextmanager
    def loader(self, model, initial, directory):
        if initial.kind == "random":
            yield Initialize(model, seed=initial.seed)
            return
        with self.reader(
            directory, expert_storage=model.config.expert_storage
        ) as source:
            source.build_model()
            yield Initialize(model, initialization="checkpoint", source=source)

    state = staticmethod(physical_state)

    @staticmethod
    def export_values(model, names, read):
        """Only expand the trained decoder's native 128x128 FP8 storage."""
        for name in names:
            if name.endswith("._data"):
                owner = name.removesuffix("._data")
                data, scale = read(name), read(owner + "._scale")
                # Limit FP32 scratch to one expert even for large stacked banks.
                value = torch.empty_like(data, dtype=torch.bfloat16)
                for i in range(len(data)):
                    value[i] = dequantize_blocks(
                        data[i : i + 1], scale[i : i + 1], dtype=torch.bfloat16
                    )[0]
                del data, scale
                yield owner, value
                del value
            elif name.endswith(".components.0"):
                owner = name.removesuffix(".components.0")
                spec = model.get_submodule(owner).spec
                parts = [read(name), read(owner + ".components.1")]
                spec.validate(parts)
                yield owner + ".weight", materialize(parts, spec, torch.bfloat16)
                del parts
            elif name.endswith((".experts.gate_up_weight", ".experts.down_weight")):
                # GLM checkpoints use BF16 for dense expert matrices, including
                # when an export contains FP32 optimizer masters.
                yield name, read(name).bfloat16()
            elif not name.endswith(("._scale", ".components.1")):
                yield name, read(name)

    def sources(self, name, config):
        key = self.reader.source_name(name)
        if name.endswith(".self_attn.conv1d.weight"):
            prefix = key.removesuffix("conv1d.weight")
            return concatenated(*(prefix + x + "_conv1d.weight" for x in "qkv"))
        if name.endswith((".experts.gate_up_weight", ".experts.down_weight")):
            prefix, _, kind = key.rpartition(".")
            return bank(
                [
                    concatenated(
                        *(
                            f"{prefix}.{i}.{projection}.weight"
                            for projection in _projections(kind)
                        )
                    )
                    for i in range(config.num_local_experts)
                ]
            )
        return tensor(key)
