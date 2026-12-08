"""qwen3 catalog and training integration; no framework imports."""

from localmotion_workloads.components.text_metadata import validate_activation
from localmotion_workloads.models.registration import Family, ParameterInitialization

FAMILY = Family(
    name="qwen3",
    lora_targets=(
        "blocks.*.attn.wq",
        "blocks.*.attn.wk",
        "blocks.*.attn.wv",
        "blocks.*.attn.wo",
        "blocks.*.mlp.w1",
        "blocks.*.mlp.w3",
        "blocks.*.mlp.w2",
    ),
    shared_expert_targets=(),
    presets=(
        ("tiny", "a smoke-test shape"),
        ("0.6b", "Qwen3-0.6B, with tied embeddings"),
        ("1.7b", "Qwen3-1.7B, with tied embeddings"),
        ("4b", "Qwen3-4B, with tied embeddings"),
        ("8b", "Qwen3-8B"),
        ("14b", "Qwen3-14B"),
        ("32b", "Qwen3-32B"),
    ),
    checkpoint_reader="Qwen3Checkpoint",
    checkpoint_types=("qwen3",),
    initialization=ParameterInitialization(),
    training="localmotion_workloads.models.families.qwen.qwen3.training:register",
    validate_pretrained=validate_activation,
)
