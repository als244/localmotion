"""olmoe catalog and training integration; no framework imports."""

from functools import partial

from localmotion_workloads.components.text_metadata import validate_decoder
from localmotion_workloads.models.registration import Family, ParameterInitialization

FAMILY = Family(
    name="olmoe",
    lora_targets=(
        "blocks.*.attn.wq",
        "blocks.*.attn.wk",
        "blocks.*.attn.wv",
        "blocks.*.attn.wo",
        "blocks.*.moe",
    ),
    shared_expert_targets=(),
    presets=(
        ("numerical", "the exact-scale shape the numerical gate runs"),
        ("tiny", "a smoke-test shape"),
        ("7b-a1b", "OLMoE-1B-7B"),
    ),
    mixture=True,
    expert_parallel=True,
    checkpoint_reader="OLMoECheckpoint",
    checkpoint_types=("olmoe",),
    initialization=ParameterInitialization(),
    training="localmotion_workloads.models.families.olmoe.training:register",
    validate_pretrained=partial(validate_decoder, mixture=True, unclipped=True),
)
