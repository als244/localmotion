"""llama3 catalog and training integration; no framework imports."""

from localmotion_workloads.components.text_metadata import validate_activation
from localmotion_workloads.models.registration import Family, ParameterInitialization

FAMILY = Family(
    name="llama3",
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
        ("numerical", "the exact-scale shape the numerical gate runs"),
        ("tiny", "a smoke-test shape"),
        ("1b", "Llama-3.2-1B's decoder, with tied embeddings"),
        ("3b", "Llama-3.2-3B's decoder, with tied embeddings"),
        ("8b", "Llama-3.1-8B's decoder"),
        ("70b", "Llama-3.1-70B's decoder"),
        ("405b", "Llama-3.1-405B's decoder"),
    ),
    checkpoint_reader="Llama3Checkpoint",
    checkpoint_types=("llama",),
    initialization=ParameterInitialization(),
    training="localmotion_workloads.models.families.llama3.training:register",
    validate_pretrained=validate_activation,
)
