"""qwen3moe catalog and training integration; no framework imports."""

from functools import partial

from localmotion_workloads.components.text_metadata import validate_decoder
from localmotion_workloads.models.registration import Family, ParameterInitialization

FAMILY = Family(
    name="qwen3moe",
    lora_targets=(
        "blocks.*.mixer.wq",
        "blocks.*.mixer.wk",
        "blocks.*.mixer.wv",
        "blocks.*.mixer.wo",
        "blocks.*.moe",
    ),
    shared_expert_targets=("blocks.*.moe.shared.gate_up", "blocks.*.moe.shared.down"),
    implementation_paths={
        "mlops": "localmotion_workloads.models.families.qwen.moe.model:Qwen3MoE"
    },
    presets=(
        ("tiny", "a smoke-test shape"),
        ("30b-a3b", "Qwen3-30B-A3B"),
        ("235b-a22b", "Qwen3-235B-A22B"),
    ),
    implementations=("mlops",),
    mixture=True,
    expert_parallel=True,
    checkpoint_reader="Qwen3MoECheckpoint",
    checkpoint_types=("qwen3_moe",),
    initialization=ParameterInitialization(
        log_uniform_decay=True,
        time_bias=1,
        normal_leaves=("gate_up_weight", "down_weight", "weight"),
    ),
    training="localmotion_workloads.models.families.qwen.qwen3moe.training:register",
    validate_pretrained=partial(validate_decoder, mixture=True),
)
