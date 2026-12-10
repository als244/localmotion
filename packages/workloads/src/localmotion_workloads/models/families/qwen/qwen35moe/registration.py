"""qwen35moe catalog and training integration; no framework imports."""

from functools import partial

from localmotion_workloads.components.text_metadata import validate_decoder
from localmotion_workloads.models.registration import Family, ParameterInitialization

from .config import pretrained_storage

FAMILY = Family(
    name="qwen35moe",
    lora_targets=(
        "blocks.*.mixer.wq",
        "blocks.*.mixer.wk",
        "blocks.*.mixer.wv",
        "blocks.*.mixer.wo",
        "blocks.*.mixer.w_qkvz",
        "blocks.*.mixer.w_out",
        "blocks.*.moe",
    ),
    shared_expert_targets=("blocks.*.moe.shared.gate_up", "blocks.*.moe.shared.down"),
    implementation_paths={
        "mlops": "localmotion_workloads.models.families.qwen.moe.model:Qwen35MoE"
    },
    presets=(
        ("tiny", "a smoke-test shape"),
        ("35b-a3b", "Qwen3.5-35B-A3B's text decoder"),
        ("122b-a10b", "Qwen3.5-122B-A10B's text decoder"),
        ("397b-a17b", "Qwen3.5-397B-A17B's text decoder"),
        ("2.4t-a95b", "Qwen3.8-2.4T-A95B's text decoder"),
    ),
    implementations=("mlops",),
    mixture=True,
    expert_parallel=True,
    parameter_dtypes={
        "blocks.*.mixer.A_log": "float32",
        "blocks.*.mixer.dt_bias": "float32",
    },
    checkpoint_reader="Qwen35MoECheckpoint",
    checkpoint_types=("qwen3_5_moe", "qwen3_5_moe_text"),
    initialization=ParameterInitialization(
        log_uniform_decay=True,
        time_bias=1,
        normal_leaves=("gate_up_weight", "down_weight", "weight"),
    ),
    training="localmotion_workloads.models.families.qwen.qwen35moe.training:register",
    validate_pretrained=partial(validate_decoder, mixture=True),
    pretrained_config=pretrained_storage,
    inspect_quantized_only=True,
)
