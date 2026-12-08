"""qwen35 catalog and training integration; no framework imports."""

from functools import partial

from localmotion_workloads.components.text_metadata import validate_decoder
from localmotion_workloads.models.registration import Family, ParameterInitialization

FAMILY = Family(
    name="qwen35",
    lora_targets=(
        "blocks.*.mixer.wq",
        "blocks.*.mixer.wk",
        "blocks.*.mixer.wv",
        "blocks.*.mixer.wo",
        "blocks.*.mixer.w_qkvz",
        "blocks.*.mixer.w_out",
        "blocks.*.mlp.w1",
        "blocks.*.mlp.w3",
        "blocks.*.mlp.w2",
    ),
    shared_expert_targets=(),
    presets=(
        ("numerical", "the exact-scale shape the numerical gate runs"),
        ("tiny", "a smoke-test shape"),
        ("0.8b", "Qwen3.5-0.8B's text decoder, with tied embeddings"),
        ("2b", "Qwen3.5-2B's text decoder, with tied embeddings"),
        ("4b", "Qwen3.5-4B's text decoder, with tied embeddings"),
        ("9b", "Qwen3.5-9B's text decoder"),
        (
            "27b",
            "Qwen3.5-27B's text decoder, without its multi-token prediction layer",
        ),
    ),
    checkpoint_reader="Qwen35Checkpoint",
    checkpoint_types=("qwen3_5", "qwen3_5_text"),
    initialization=ParameterInitialization(),
    parameter_dtypes={
        "blocks.*.mixer.A_log": "float32",
        "blocks.*.mixer.dt_bias": "float32",
    },
    training="localmotion_workloads.models.families.qwen.qwen35.training:register",
    validate_pretrained=partial(validate_decoder, attention_gate=True),
)
