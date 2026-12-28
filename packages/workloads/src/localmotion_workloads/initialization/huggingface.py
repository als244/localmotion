"""Invert decoder checkpoint layouts without building a second model in RAM."""

import json
import shutil
from contextlib import contextmanager
from dataclasses import asdict, replace
from pathlib import Path

import torch
from safetensors.torch import save_file

from localmotion.artifacts.tensors import TensorChunk
from localmotion.checkpoint.logical_weights import LogicalWeights
from localmotion_workloads.components.decoder.configuration import create
from localmotion_workloads.models.catalog import reader

from . import hub, local_files, weight_files
from .decoder import LORA_LEAVES, FromCheckpoint, Initialize


def _json(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def _save(directory: Path, tensors, limit: int, embedding_key: str):
    pending, files, index = {}, [], {}
    size = total = 0
    dtype = None

    def flush():
        if pending:
            path = directory / f"part-{len(files)}.safetensors"
            save_file(pending, path, metadata={"format": "pt"})
            files.append(path)
            pending.clear()

    for name, value in tensors:
        if name in index:
            raise ValueError(f"duplicate Hugging Face tensor {name}")
        if value.dtype not in (
            torch.float32,
            torch.float16,
            torch.bfloat16,
            torch.int32,
            torch.int64,
        ):
            raise ValueError(f"unsupported checkpoint type {name} {value.dtype}")
        if name == embedding_key:
            dtype = str(value.dtype).removeprefix("torch.")
        if size + value.nbytes > limit:
            flush()
            size = 0
        index[name] = len(files)
        pending[name] = value.contiguous()
        total += value.nbytes
        size += value.nbytes
    flush()
    if dtype is None:
        raise ValueError("no decoder embedding in exported weights")
    names = []
    for part, path in enumerate(files, 1):
        name = (
            "model.safetensors"
            if len(files) == 1
            else f"model-{part:05d}-of-{len(files):05d}.safetensors"
        )
        path.rename(directory / name)
        names.append(name)
    if len(files) > 1:
        _json(
            directory / "model.safetensors.index.json",
            {
                "metadata": {"total_size": total},
                "weight_map": {key: names[i] for key, i in index.items()},
            },
        )
    return dtype


def _pretrained_base(initial):
    """Find a recorded local source or an exact Hub snapshot without downloading."""
    reference = initial.reference
    if local_files.accepts(reference):
        directory = Path(reference)
        if directory.is_dir():
            return directory
    elif hub.immutable_revision(initial.revision) and hub.accepts(reference):
        from huggingface_hub import try_to_load_from_cache

        cached = try_to_load_from_cache(
            reference, "config.json", revision=initial.revision
        )
        if isinstance(cached, str):
            # The cache entry may be a symlink into blobs/. Keep the snapshot path.
            return Path(cached).parent
    raise ValueError(
        "no local copy of the pinned base checkpoint was found; "
        "supply the original Hugging Face directory via base_checkpoint"
    )


@contextmanager
def _base_directory(initial, base, root):
    if initial.kind == "random":
        yield None
        return
    if initial.kind != "pretrained":
        raise ValueError(
            "Hugging Face export cannot reconstruct a frozen base stored as a "
            "LocalMotion artifact"
        )
    local = local_files.accepts(initial.reference)
    files = weight_files.files(initial.metadata.get("files"), local=local)
    if local and local_files.revision(files) != initial.revision:
        raise ValueError("local checkpoint manifest differs from its revision")
    for file in files:
        if not (base / file.name).is_file():
            raise ValueError(
                f"base checkpoint is missing {file.name}; "
                "supply the complete original directory via base_checkpoint"
            )
    with local_files.verified_directory(base, files, root) as directory:
        yield directory


@contextmanager
def _loader(model, checkpoint, config, frozen, base, root):
    if frozen is None:
        yield None
        return
    initial = frozen.model.initialize
    with _base_directory(initial, base, root) as directory:
        if hasattr(checkpoint, "loader"):
            with checkpoint.loader(model, initial, directory) as loader:
                yield loader
        elif directory is None:
            yield Initialize(config.model_family, config, seed=initial.seed)
        else:
            with FromCheckpoint(
                config.model_family, directory, **asdict(config)
            ) as loader:
                yield loader


def _merged(value, a, b, scale, splits=None):
    """Apply shared outer factors, or independent factors for each split."""
    if value.ndim == 3:
        # Keep temporary FP32 products bounded to one expert.
        out = torch.empty_like(value)
        for i, expert in enumerate(value):
            out[i] = _merged(
                expert,
                a[0 if len(a) == 1 else i],
                b[0 if len(b) == 1 else i],
                scale,
                splits,
            )
        return out
    splits = splits or (len(value),)
    out = torch.empty_like(value)
    for dst, base, left, right in zip(
        out.split(splits),
        value.split(splits),
        b.split(splits),
        a.chunk(len(splits)),
        strict=True,
    ):
        dst.copy_(torch.addmm(base.float(), left.float(), right.float(), alpha=scale))
    return out


def _merge(model, name, value, weights):
    owner, _, leaf = name.rpartition(".")
    module = model.get_submodule(owner)
    if not hasattr(module, "lora_config"):
        return value
    leaf = {"w13": "gate_up_weight", "w2": "down_weight"}.get(leaf, leaf)
    if leaf == "weight":
        prefix = owner + ".lora"
        splits = getattr(module, "splits", None)
    elif leaf in ("gate_up_weight", "down_weight"):
        prefix = owner + ".lora_" + leaf.removesuffix("_weight")
        splits = (
            (value.size(1) // 2,) * 2
            if leaf == "gate_up_weight"
            and module.lora_config.routed_experts == "shared_outer"
            else None
        )
    else:
        return value
    return _merged(
        value,
        weights[prefix + "_a"],
        weights[prefix + "_b"],
        module.lora_config.scale,
        splits,
    )


def _component_name(key, layout, *, block_fp8):
    """Match the encodings declared by the decoder's EP and storage layouts."""
    encoding = layout["encoding"]
    axes = tuple(layout["axes"])
    blocks = tuple(layout.get("blocks", (1,) * len(axes)))
    if (
        encoding == "mlops/bf16-compute@1"
        and key.component_path == ("_data",)
        and axes == tuple(range(len(axes)))
        and blocks == (1,) * len(axes)
    ):
        return key.name
    if (
        block_fp8
        and encoding == "mlops/block-fp8@1"
        and key.name.endswith((".experts.gate_up_weight", ".experts.down_weight"))
        and axes == (0, 1, 2)
        and (key.component_path, blocks)
        in (
            (("_data",), (1, 1, 1)),
            (("_scale",), (1, 128, 128)),
        )
    ):
        return key.name + "." + key.component_path[0]
    raise ValueError(f"unsupported checkpoint encoding for {key}: {encoding}")


def _state(model, checkpoint):
    expected = dict(model.named_parameters())
    expected.update(
        (k, v)
        for k, v in model.named_buffers()
        if k.split(".")[-1] in checkpoint.checkpoint_buffers
    )
    return expected


def _tensors(model, weights, source, config, loader, checkpoint):
    expected = (
        checkpoint.state(model)
        if hasattr(checkpoint, "state")
        else _state(model, checkpoint)
    )
    adapters = {name for name in expected if name.split(".")[-1] in LORA_LEAVES}
    missing = expected.keys() - weights.keys()
    extra = weights.keys() - expected.keys()
    # Plan registrations retain both names of tied parameters. Transformers
    # expects one file key and reconstructs the tie from the configuration.
    if (
        extra
        and getattr(config, "tied_embeddings", False)
        and "lm_head.weight" in extra
    ):
        if "embed.weight" not in weights or not torch.equal(
            weights["lm_head.weight"], weights["embed.weight"]
        ):
            raise ValueError("tied embedding and head weights disagree")
        extra.remove("lm_head.weight")
    if (missing and loader is None) or missing & adapters or extra:
        raise ValueError(
            f"decoder weights mismatch, missing {sorted(missing)[:3]}, "
            f"unexpected {sorted(extra)[:3]}"
        )

    def read(name):
        parameter = expected[name]
        if name in weights:
            value = weights[name]
        else:
            value = torch.empty_like(parameter, device="cpu")
            request = TensorChunk(
                name, tuple(value.shape), value.dtype, 0, value.numel()
            )
            loader(request, value.view(-1))
        if value.shape != parameter.shape:
            raise ValueError(f"incorrect weight shape for {name}")
        return value

    names = (name for name in expected if name not in adapters)
    values = (
        checkpoint.export_values(model, names, read)
        if hasattr(checkpoint, "export_values")
        else ((name, read(name)) for name in names)
    )
    for name, value in values:
        yield from source(name, config).split(_merge(model, name, value, weights))


def _adapter(model, weights, source, config, output, frozen):
    if frozen is None or frozen.model.initialize.kind != "pretrained":
        raise ValueError("adapter-only export needs a pretrained base")
    adapters = {}
    targets = []
    expected = set()
    options = None
    for name, module in model.named_modules():
        if not hasattr(module, "lora_config"):
            continue
        current = module.lora_config
        if options is None:
            options = current
        elif (current.rank, current.alpha) != (options.rank, options.alpha):
            raise ValueError(
                "use a merged export for adapters with varying rank or alpha"
            )
        if getattr(module, "splits", None) or not hasattr(module, "lora_a"):
            raise ValueError("use a merged export for split or expert adapters")
        mapping = source(name + ".weight", config)
        if len(mapping.keys) != 1 or mapping.assemble is not None:
            raise ValueError("use a merged export for transformed projections")
        target = mapping.keys[0].removesuffix(".weight")
        targets.append(target)
        for factor in ("a", "b"):
            key = f"{name}.lora_{factor}"
            expected.add(key)
            value = weights[key]
            if value.shape != getattr(module, "lora_" + factor).shape:
                raise ValueError(f"invalid adapter shape for {key}")
            adapters[f"base_model.model.{target}.lora_{factor.upper()}.weight"] = value
    if options is None or set(weights) != expected:
        raise ValueError("adapter-only export needs exactly the trained LoRA factors")
    initial = frozen.model.initialize
    metadata = dict(
        peft_type="LORA",
        task_type="CAUSAL_LM",
        inference_mode=True,
        bias="none",
        r=options.rank,
        lora_alpha=options.alpha,
        lora_dropout=0.0,
        target_modules=targets,
    )
    if not local_files.accepts(initial.reference):
        metadata.update(
            base_model_name_or_path=initial.reference, revision=initial.revision
        )
    _json(output / "adapter_config.json", metadata)
    save_file(adapters, output / "adapter_model.safetensors", metadata={"format": "pt"})


@torch.no_grad()
def export_decoder(settings, weights, output, base, limit, frozen, merge_lora=True):
    name = settings.family
    if name not in {
        "qwen3",
        "qwen35",
        "qwen3moe",
        "qwen35moe",
        "qwen4moe",
        "llama3",
        "olmoe",
        "inkling2_mini",
        "glm53",
        "glm53_flash",
    } or getattr(settings, "vision", None):
        raise ValueError(f"Hugging Face export does not support this {name} model")
    config = settings.catalog.Config(**settings.architecture)
    if getattr(config, "fp8_checkpoint", False):
        raise ValueError("FP8 weight export requires an encoded checkpoint mapping")
    if name == "inkling2_mini":
        config = config.resolve_experts(lora=bool(settings.lora))
        settings = replace(settings, architecture=asdict(config))
    metadata = settings.catalog.to_huggingface(config)
    if merge_lora and base is None and frozen is not None:
        initial = frozen.model.initialize
        if initial.kind == "pretrained":
            base = _pretrained_base(initial)
    if base is not None and (base / "config.json").is_file():
        # The architecture comes from training. Tokenizer settings belong to
        # the source. Some multimodal checkpoints put them on the wrapper.
        original = hub.read_config(base / "config.json")
        text = original.get("text_config") or original
        if any(
            key in text and text[key] != metadata[key]
            for key in ("vocab_size", "unpadded_vocab_size")
            if key in metadata
        ):
            raise ValueError("base checkpoint vocabulary differs from the decoder")
        for key in ("bos_token_id", "eos_token_id", "pad_token_id"):
            value = text.get(key, original.get(key))
            if value is not None:
                metadata[key] = value
    if name in ("glm53", "glm53_flash"):
        from localmotion_workloads.models.families.glm.checkpoint.export import (
            GlmExport,
        )
        from localmotion_workloads.models.families.glm.training.configuration import (
            create as create_glm,
        )

        if config.expert_storage not in ("bf16", "fp8_block"):
            raise ValueError(
                "GLM export requires BF16 or native block-FP8 expert storage"
            )
        checkpoint = GlmExport(name)
        factory = create_glm
    else:
        checkpoint = reader(name)
        factory = create
    if isinstance(weights, LogicalWeights):
        block_fp8 = getattr(config, "expert_storage", None) == "fp8_block"
        weights = weights.with_components(
            lambda key, layout: _component_name(key, layout, block_fp8=block_fp8)
        )
    source = getattr(checkpoint, "text_source", checkpoint.sources)
    with torch.device("meta"):
        model = factory(settings)
    if not merge_lora:
        return _adapter(model, weights, source, config, output, frozen)
    with _loader(model, checkpoint, config, frozen, base, output.parent) as loader:
        dtype = _save(
            output,
            _tensors(model, weights, source, config, loader, checkpoint),
            limit,
            getattr(checkpoint, "embedding_key", "model.embed_tokens.weight"),
        )
    metadata["torch_dtype"] = dtype
    _json(output / "config.json", metadata)
    if base is not None:
        for filename in (
            "generation_config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "special_tokens_map.json",
            "tokenizer.model",
            "merges.txt",
            "vocab.json",
            "added_tokens.json",
            "chat_template.jinja",
        ):
            if (base / filename).is_file():
                shutil.copyfile(base / filename, output / filename)
