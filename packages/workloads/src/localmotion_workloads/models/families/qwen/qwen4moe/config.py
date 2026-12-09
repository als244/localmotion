"""Qwen4 MoE text architecture and checkpoint metadata."""

from dataclasses import dataclass
from typing import ClassVar

from localmotion_workloads.components.text_metadata import validate_decoder
from localmotion_workloads.models.families.qwen.moe.config import (
    from_huggingface as mixture_config,
)
from localmotion_workloads.models.families.qwen.qwen35moe import config as qwen35


@dataclass(frozen=True, kw_only=True)
class Config(qwen35.Config):
    model_family: ClassVar[str] = "qwen4moe"
    max_seq_len: int = 1_048_576
    hc_count: int = 4
    hc_lowrank: int = 256
    indexer_n_heads: int = 4
    indexer_kv_heads: int = 1
    indexer_head_dim: int = 128
    indexer_budget: int = 2048
    indexer_compress_ratio: int = 4
    ple_layer_ids: tuple[int, ...] = (2,)
    ple_embed_dim: int = 2048
    ple_conv_kernel_size: int = 4
    ngram_size: int = 3
    heads_per_ngram: int = 8
    ngram_vocab_size_base: int = 10_000_000
    make_ngram_vocab_size_divisible_by: int = 512
    split_ngram_parts: int = 128
    seed: int = 1234
    eos_token_id: int = 248044
    output_gate_type: str = "sigmoid"
    fp8_checkpoint: bool = False
    bf16_from_fp8: tuple[str, ...] = ()

    def __post_init__(self):
        super().__post_init__()
        object.__setattr__(self, "bf16_from_fp8", tuple(self.bf16_from_fp8))
        if self.fp8_checkpoint and self.d_ff_expert % 128:
            raise ValueError(
                "block-FP8 fused gate/up requires 128-row-aligned expert width"
            )
        layers = tuple(self.ple_layer_ids)
        if tuple(sorted(set(layers))) != layers or any(
            not 1 <= i <= self.n_layers or self.layer_kind(i - 1) != "linear"
            for i in layers
        ):
            raise ValueError(
                "ple_layer_ids must list distinct one-based linear layers in order"
            )
        object.__setattr__(self, "ple_layer_ids", layers)
        if self.hc_count < 2 or self.hc_lowrank < 1:
            raise ValueError("invalid hyper-connection stream count or rank")
        if (
            self.indexer_n_heads < 1
            or self.indexer_kv_heads != 1
            or self.indexer_head_dim < self.rotary_width
            or self.indexer_budget < 1
            or self.indexer_compress_ratio < 1
            or self.indexer_budget % self.indexer_compress_ratio
        ):
            raise ValueError("invalid QSA indexer geometry or budget")
        if (
            self.ngram_size < 2
            or self.heads_per_ngram < 1
            or self.ple_embed_dim < 1
            or self.ple_embed_dim % ((self.ngram_size - 1) * self.heads_per_ngram)
            or min(
                self.ple_conv_kernel_size,
                self.ngram_vocab_size_base,
                self.make_ngram_vocab_size_divisible_by,
                self.split_ngram_parts,
            )
            < 1
            or not 0 <= self.eos_token_id < self.vocab_size
        ):
            raise ValueError("invalid PLE geometry or EOS token")
        if (
            not self.zero_centered_norm
            or not self.attention_gate
            or self.output_gate_type not in {"sigmoid", "silu"}
            or self.d_ff_shared < 1
        ):
            raise ValueError("invalid Qwen4 normalization, gate, or shared expert")


PRESETS = {
    "tiny": Config(
        n_layers=2,
        d_model=128,
        n_heads=4,
        n_kv_heads=2,
        head_dim=32,
        n_experts=8,
        top_k=2,
        d_ff_expert=128,
        d_ff_shared=128,
        vocab_size=256,
        max_seq_len=256,
        full_attention_interval=2,
        lin_k_heads=2,
        lin_v_heads=4,
        lin_k_head_dim=32,
        lin_v_head_dim=32,
        hc_lowrank=16,
        indexer_n_heads=2,
        indexer_head_dim=16,
        indexer_budget=4,
        indexer_compress_ratio=2,
        ple_layer_ids=(1,),
        ple_embed_dim=32,
        heads_per_ngram=2,
        ngram_vocab_size_base=31,
        make_ngram_vocab_size_divisible_by=8,
        split_ngram_parts=2,
        eos_token_id=2,
    ),
    "35b-a3b": Config(),
}

_TYPES = ("qwen4_moe", "qwen4_moe_text")
_EXTRA = (
    "hc_count",
    "hc_lowrank",
    "indexer_n_heads",
    "indexer_kv_heads",
    "indexer_head_dim",
    "indexer_budget",
    "indexer_compress_ratio",
    "ple_embed_dim",
    "ple_conv_kernel_size",
    "ngram_size",
    "heads_per_ngram",
    "ngram_vocab_size_base",
    "make_ngram_vocab_size_divisible_by",
    "split_ngram_parts",
    "seed",
)


def validate_pretrained(text, config):
    layers = text.get("layer_types")
    if layers is not None:
        text = {
            **text,
            "layer_types": [
                "full_attention" if k == "indexed_attention" else k for k in layers
            ],
        }
    validate_decoder(text, config, mixture=True, attention_gate=True)
    if (
        text.get("attention_dropout", 0)
        or text.get("mamba_ssm_dtype", "float32") != "float32"
    ):
        raise ValueError("Qwen4 requires zero attention dropout and FP32 recurrence")


def from_huggingface(metadata, **overrides):
    text = metadata.get("text_config", metadata)
    eos = text.get("eos_token_id")
    if isinstance(eos, list):
        eos = eos[0]
    values = {key: int(text[key]) for key in _EXTRA if key in text}
    values.update(
        ple_layer_ids=tuple(text.get("ple_layer_ids") or ()),
        eos_token_id=eos,
        max_seq_len=int(text["max_position_embeddings"]),
        output_gate_type=text.get("output_gate_type") or text.get("hidden_act", "silu"),
    )
    quantization = metadata.get("quantization_config") or text.get(
        "quantization_config"
    )
    if quantization and (
        quantization.get("quant_method") != "fp8"
        or quantization.get("fmt", "e4m3") != "e4m3"
        or quantization.get("weight_block_size") != [128, 128]
        or quantization.get("activation_scheme") != "dynamic"
    ):
        raise ValueError(
            "Qwen4 FP8 requires dynamic activations and E4M3 128x128 expert scales"
        )
    if "fp8_checkpoint" in overrides and overrides["fp8_checkpoint"] != bool(
        quantization
    ):
        raise ValueError(
            "Qwen4 storage differs from the checkpoint quantization declaration"
        )
    values["fp8_checkpoint"] = bool(quantization)
    config = mixture_config(Config, metadata, _TYPES, **(values | overrides))
    validate_pretrained(text, config)
    return config


def to_huggingface(config):
    metadata = qwen35.to_huggingface(config)
    metadata.update(
        architectures=["Qwen4MoeForCausalLM"],
        model_type="qwen4_moe_text",
        ple_layer_ids=list(config.ple_layer_ids),
        eos_token_id=config.eos_token_id,
        output_gate_type=config.output_gate_type,
        **{key: getattr(config, key) for key in _EXTRA},
    )
    return metadata


def pretrained_storage(metadata, tensors, architecture):
    """Validate native expert and embedding geometry at checkpoint resolution."""
    if not architecture["fp8_checkpoint"]:
        if any(t["dtype"].startswith("F8_") for t in tensors.values()):
            raise ValueError("Qwen4 FP8 weights require quantization metadata")
        return {}
    config = Config(**architecture)
    prefix = (
        "model." if "model.embed_tokens.weight" in tensors else "model.language_model."
    )
    expected_fp8 = set()

    def require(key, shape, dtype):
        item = tensors.get(key)
        if item is None or tuple(item["shape"]) != shape or item["dtype"] != dtype:
            raise ValueError(f"expected {dtype} {shape} for {key}")
        if dtype == "F8_E4M3":
            expected_fp8.add(key)

    for layer in range(config.n_layers):
        root = f"{prefix}layers.{layer}."
        for expert in range(config.n_experts):
            for proj in ("gate_proj", "up_proj", "down_proj"):
                n, k = config.d_ff_expert, config.d_model
                if proj == "down_proj":
                    n, k = k, n
                name = f"{root}mlp.experts.{expert}.{proj}."
                require(name + "weight", (n, k), "F8_E4M3")
                require(name + "weight_scale_inv", (-(-n // 128), -(-k // 128)), "F32")
        if layer + 1 in config.ple_layer_ids:
            from .ngram import constants

            base = root + "ple.ple_embedding.ngram_embedding."
            sizes = constants(config, layer)["ngram_heads_vocab_sizes"]
            multiple = config.make_ngram_vocab_size_divisible_by
            rows = -(-sum(sizes) // multiple) * multiple
            width = config.ple_embed_dim // len(sizes)
            total = 0
            for i in range(config.split_ngram_parts):
                key = f"{base}shard_{i}.weight"
                shape = tensors.get(key, {}).get("shape", ())
                if len(shape) != 2 or shape[0] < 1:
                    raise ValueError(f"missing or invalid Qwen4 Engram shard {key}")
                require(key, (shape[0], width), "F8_E4M3")
                total += shape[0]
            if total != rows:
                raise ValueError("Qwen4 Engram shard rows differ from model geometry")
            require(base + "weight_scale", (1,), "BF16")
    for key, entry in tensors.items():
        if (
            key.startswith((prefix, "lm_head."))
            and entry["dtype"].startswith("F8_")
            and key not in expected_fp8
        ):
            raise ValueError(f"unsupported quantized Qwen4 tensor {key}")
    return {}
