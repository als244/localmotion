"""Both GLM readers use the same bounded initialization protocol as other families."""

from itertools import pairwise
from math import prod

import pytest
import torch

from localmotion.artifacts.tensors import TensorChunk
from localmotion.parallelism import GroupRef
from localmotion_workloads.models.families import family_module
from localmotion_workloads.models.families.glm.checkpoint import physical_state
from localmotion_workloads.models.families.glm.initialization.experts import (
    Initialize as ExpertInitialize,
)
from localmotion_workloads.models.families.glm.initialization.loader import Initialize
from workload_tests.initialization.test_glm53_checkpoint import _materialized, _write
from workload_tests.initialization.test_glm53_initialization import (
    mixed_checkpoint as mixed_checkpoint,
)


@pytest.mark.parametrize("family", ["glm53", "glm53_flash"])
@pytest.mark.parametrize("fp8", [False, True])
def test_chunk_loading_matches_whole_import_without_assembling_banks(
    tmp_path, monkeypatch, family, fp8
):
    module = family_module(family, "checkpoint")
    config = family_module(family, "config").Config.tiny(hidden_size=128)
    _write(
        tmp_path,
        fp8_experts=fp8,
        config=config,
        model_type=module.Model,
        name_for=module.source_name,
        prefix=module.GLMCheckpoint.source_prefix.removesuffix("."),
        nested=family == "glm53_flash",
    )
    with module.GLMCheckpoint(tmp_path) as reader:
        model = _materialized(reader.build_model())
        reader.load_into(model)

        def forbidden(*args, **kwargs):
            raise AssertionError("chunk loading assembled checkpoint tensors")

        with monkeypatch.context() as patch:
            patch.setattr(torch, "cat", forbidden)
            patch.setattr(torch, "stack", forbidden)
            for name, expected in physical_state(model).items():
                count = expected.numel()
                actual = torch.empty(count, dtype=expected.dtype)
                cuts = sorted({0, min(7, count), count // 2, max(count - 5, 0), count})
                for left, right in pairwise(cuts):
                    reader.copy_chunk(name, expected.shape, left, actual[left:right])
                assert torch.equal(
                    actual.view(torch.uint8),
                    expected.detach().view(-1).view(torch.uint8),
                ), name


def test_copy_chunk_reads_only_the_requested_expert(tmp_path, monkeypatch):
    from localmotion_workloads.models.families.glm.glm53_flash.checkpoint import (
        GLMCheckpoint,
    )

    _write(tmp_path, fp8_experts=True)
    with GLMCheckpoint(tmp_path) as reader:
        model = reader.build_model()
        name = "layers.1.mlp.experts.gate_up_weight._data"
        weight = physical_state(model)[name]
        calls = []
        original = reader.weights.source.copy_into

        def record(key, offset, destination):
            calls.append(key)
            return original(key, offset, destination)

        monkeypatch.setattr(reader.weights.source, "copy_into", record)
        destination = torch.empty(13, dtype=weight.dtype)
        reader.copy_chunk(name, weight.shape, 2 * weight[0].numel() + 3, destination)
        assert calls == ["model.language_model.layers.1.mlp.experts.2.gate_proj.weight"]

        with pytest.raises(ValueError, match="bounds"):
            reader.copy_chunk(name, weight.shape, weight.numel() - 1, destination)
        with pytest.raises(ValueError, match="shape or dtype"):
            reader.copy_chunk(name, (weight.numel(),), 0, destination)
        with pytest.raises(ValueError, match="flat contiguous"):
            reader.copy_chunk(name, weight.shape, 0, destination[::2])


def test_mixed_dense_fp8_and_bf16_checkpoint_chunks(mixed_checkpoint):
    from localmotion_workloads.models.families.glm.glm53_flash.checkpoint import (
        GLMCheckpoint,
    )

    with GLMCheckpoint(mixed_checkpoint) as reader:
        model = _materialized(
            reader.build_model(lora_rank=8, router_weight_dtype=torch.float32)
        )
        reader.load_into(model)
        for name, expected in physical_state(model).items():
            if name in reader.lora_initializers:
                continue
            actual = torch.empty(expected.numel(), dtype=expected.dtype)
            middle = actual.numel() // 2
            for left, right in ((0, middle), (middle, actual.numel())):
                reader.copy_chunk(name, expected.shape, left, actual[left:right])
            assert torch.equal(
                actual.view(torch.uint8), expected.detach().view(-1).view(torch.uint8)
            ), name
        name = next(iter(reader.lora_initializers))
        with pytest.raises(ValueError, match="adapter initialization"):
            reader.copy_chunk(name, (), 0, torch.empty(1))


def test_rank_local_expert_file_ranges_match_scalar_loader(mixed_checkpoint):
    from localmotion_workloads.models.families.glm.glm53_flash.checkpoint import (
        GLMCheckpoint,
    )

    experts = GroupRef("experts", ((2, 0), (1, 3)))
    with GLMCheckpoint(mixed_checkpoint) as source:
        model = source.build_model(lora_rank=8, router_weight_dtype=torch.float32)
        base = Initialize(model, source=source, initialization="checkpoint")
        for rank in range(4):
            loader = ExpertInitialize(
                base, rank=experts.index(rank), ranks=experts.size
            )
            checked = set()
            for name, (shape, dtype) in base.geometry.items():
                if ".mlp.experts." not in name:
                    continue
                replicated = name.endswith((".lora_gate_up_a", ".lora_down_b"))
                if replicated:
                    assert shape[0] == 1
                local_shape = (
                    shape if replicated else (shape[0] // experts.size, *shape[1:])
                )
                total = prod(local_shape)
                start = min(1, total - 1)
                count = min(37, total - start)
                request = TensorChunk(
                    name,
                    local_shape,
                    dtype,
                    start,
                    total,
                    region_offset=start,
                    region_elements=count,
                )
                spans = loader.checkpoint_ranges(request, count)
                if "lora_" in name:
                    assert spans is None
                    continue
                expected = torch.empty(count, dtype=dtype)
                loader(request, expected)
                contents = bytearray()
                for span in spans:
                    with span.path.open("rb") as stream:
                        stream.seek(span.offset)
                        contents.extend(stream.read(span.nbytes))
                assert contents == expected.view(torch.uint8).numpy().tobytes(), (
                    rank,
                    name,
                )
                checked.add(name.rsplit(".", 1)[1])
            assert {"_data", "_scale"} <= checked
