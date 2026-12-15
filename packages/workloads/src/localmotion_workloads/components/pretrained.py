"""Resolve supported Hub architectures through the public metadata interface."""

from dataclasses import asdict, replace

from localmotion.training.components import ModelReferenceComponent
from localmotion_client._records import plain
from localmotion_workloads.initialization import headers, hub, hub_files, local_files
from localmotion_workloads.models.families import (
    checkpoint_families,
    families,
    family_module,
    source_directory,
)
from localmotion_workloads.models.families import family as family_definition

from .source import component_source

# These settings select the stored tensors or their layout. Other supported
# overrides (e.g. rotary capacity/frequencies or top-k) do not reshape weights.
WEIGHT_GEOMETRY = {
    "fp8_checkpoint",
    "n_layers",
    "d_model",
    "n_heads",
    "n_kv_heads",
    "head_dim",
    "d_ff",
    "vocab_size",
    "tied_embeddings",
    "n_experts",
    "d_ff_expert",
    "d_ff_shared",
    "full_attention_interval",
    "lin_k_heads",
    "lin_v_heads",
    "lin_k_head_dim",
    "lin_v_head_dim",
    "lin_conv_kernel",
    "attention_gate",
    "hidden_size",
    "num_hidden_layers",
    "first_k_dense_replace",
    "intermediate_size",
    "moe_intermediate_size",
    "num_local_experts",
    "n_shared_experts",
    "num_attention_heads",
    "q_lora_rank",
    "kv_lora_rank",
    "qk_nope_head_dim",
    "qk_rope_head_dim",
    "v_head_dim",
    "linear_num_heads",
    "linear_head_dim",
    "linear_conv_kernel_dim",
    "hc_mult",
    "hc_count",
    "hc_lowrank",
    "indexer_n_heads",
    "indexer_kv_heads",
    "indexer_head_dim",
    "ple_layer_ids",
    "ple_embed_dim",
    "ple_conv_kernel_size",
    "ngram_size",
    "heads_per_ngram",
    "ngram_vocab_size_base",
    "make_ngram_vocab_size_divisible_by",
    "split_ngram_parts",
}


def architecture(metadata, overrides):
    text = metadata.get("text_config", metadata)
    if not isinstance(text, dict):
        raise ValueError("pretrained text_config must be a JSON object")
    kind = text.get("model_type", metadata.get("model_type"))
    supported = checkpoint_families(training=True)
    if kind not in supported:
        raise ValueError(f"unsupported pretrained model type: {kind!r}")
    registration = supported[kind]
    family = registration.name
    module = family_module(family, "config")
    defaults = {}
    if "max_position_embeddings" in text:
        capacity = text["max_position_embeddings"]
        if type(capacity) is not int or capacity <= 0:
            raise ValueError("pretrained maximum sequence length must be positive")
        defaults["max_seq_len"] = capacity
    original = module.from_huggingface(metadata, **defaults)
    if registration.validate_pretrained is not None:
        registration.validate_pretrained(text, original)
    values = asdict(original)
    for name in WEIGHT_GEOMETRY & overrides.keys():
        if name in values and plain(values[name]) != plain(overrides[name]):
            raise ValueError(f"pretrained override changes checkpoint geometry: {name}")
    return family, asdict(replace(original, **overrides))


def resolve(requested):
    weights = requested.initialize
    revision, metadata = hub.config(weights.reference, weights.revision)
    manifest = hub_files.describe(weights.reference, revision)
    from localmotion_workloads.initialization.weight_files import quantization_file

    if recipe := quantization_file(metadata):
        from pathlib import Path
        from tempfile import TemporaryDirectory

        file = hub_files.metadata(weights.reference, revision, recipe)
        with TemporaryDirectory(prefix="localmotion-weight-recipe-") as root:
            metadata[recipe] = hub.read_config(
                hub_files.fetch(weights.reference, revision, file, Path(root))
            )
        manifest = [*manifest, asdict(file)]
    return _resolved(requested, revision, metadata, manifest)


def resolve_local(requested):
    weights = requested.initialize
    if weights.metadata and set(weights.metadata) != {"files"}:
        raise ValueError("local checkpoint requires a resolved file manifest")
    _, metadata, manifest = local_files.describe(
        weights.reference,
        weights.metadata.get("files"),
        verify_checksums=weights.verify_checksums,
    )
    revision = local_files.revision(manifest)
    if weights.revision is not None and weights.revision != revision:
        raise ValueError("local checkpoint differs from its pinned content revision")
    return _resolved(requested, revision, metadata, [asdict(file) for file in manifest])


def _resolved(requested, revision, metadata, manifest):
    weights = requested.initialize
    config = plain(requested.config)
    overrides = config.get("architecture", {})
    if not isinstance(overrides, dict):
        raise ValueError("pretrained architecture overrides must be a mapping")
    family, values = architecture(metadata, overrides)
    config = {**config, "architecture": values}
    if config.get("input_preset") in ("image_text", "image_video_text"):
        from localmotion_workloads.inputs.vision.config import (
            from_checkpoint,
            processor_files,
        )

        described_vision = asdict(
            from_checkpoint(
                family, metadata, video=config["input_preset"] == "image_video_text"
            )
        )
        if config.get("vision", described_vision) != described_vision:
            raise ValueError("pretrained vision geometry cannot be overridden")
        config["vision"] = described_vision
        if local_files.accepts(weights.reference):
            pin = processor_files(weights.reference)[0]
            if config.get("processor_revision", pin) != pin:
                raise ValueError("checkpoint message processor changed")
            if pin:
                config["processor_revision"] = pin
    definition = family_definition(family)
    describe = definition.pretrained_config
    text = metadata.get("text_config", metadata)
    quantized = metadata.get("quantization_config") or text.get("quantization_config")
    if describe is not None and (quantized or not definition.inspect_quantized_only):
        from pathlib import Path

        from localmotion_workloads.initialization.weight_files import files

        inventory = files(manifest, local=local_files.accepts(weights.reference))
        tensors = (
            headers.read(Path(weights.reference), inventory)
            if local_files.accepts(weights.reference)
            else headers.from_hub(weights.reference, revision, inventory)
        )
        described = describe(metadata, tensors, values)
        for name, value in described.get("architecture", {}).items():
            if name in overrides and overrides[name] != value:
                raise ValueError(f"checkpoint storage differs from requested {name}")
        for name, value in described.items():
            if name != "architecture" and name in config and config[name] != value:
                raise ValueError(f"checkpoint {name} differs from requested storage")
        config.update(described)
    return replace(
        requested,
        name=f"localmotion/{family}@1",
        config=config,
        initialize=replace(
            weights,
            revision=revision,
            metadata={"files": manifest},
        ),
    )


def register(registry):
    source = component_source(
        (
            "components/pretrained.py",
            "inputs/vision/config.py",
            "initialization/hub.py",
            "initialization/hub_files.py",
            "initialization/weight_files.py",
            "initialization/local_files.py",
            "initialization/headers.py",
            "models/families/glm/initialization/metadata.py",
            "models/families/__init__.py",
            "models/registration.py",
            "components/text_metadata.py",
            *(
                path
                for family in families()
                for path in (
                    f"{source_directory(family.name)}/registration.py",
                    *(
                        (f"{source_directory(family.name)}/config.py",)
                        if family.training and family.checkpoint_types
                        else ()
                    ),
                )
            ),
            "models/families/qwen/moe/config.py",
            "models/families/qwen/moe/fp8_metadata.py",
        ),
        providers=("huggingface_hub", "httpx", "httpcore", "httpx2", "httpcore2"),
    )
    for name, accepts, resolve_reference in (
        ("huggingface", hub.accepts, resolve),
        ("local_safetensors", local_files.accepts, resolve_local),
    ):
        registry.add_model_reference(
            ModelReferenceComponent(
                f"localmotion/{name}@1", accepts, resolve_reference
            ),
            source=source,
        )
