"""Qwen4 MoE catalog and training integration."""

from dataclasses import replace

from ..qwen35moe.registration import FAMILY as QWEN35
from .config import pretrained_storage, validate_pretrained
from .ngram import buffer_values

FAMILY = replace(
    QWEN35,
    name="qwen4moe",
    presets=(
        ("tiny", "a hybrid decoder with sparse attention and PLE"),
        ("35b-a3b", "Qwen4-35B-A3B's text decoder"),
    ),
    implementation_paths={
        "mlops": "localmotion_workloads.models.families.qwen.qwen4moe.model:Model"
    },
    initialization=replace(
        QWEN35.initialization,
        buffer_values=buffer_values,
        zero_suffixes=(".norm_conv.weight", ".norm_key.weight", ".norm_query.weight"),
    ),
    checkpoint_reader="Qwen4MoECheckpoint",
    checkpoint_types=("qwen4_moe", "qwen4_moe_text"),
    training="localmotion_workloads.models.families.qwen.qwen4moe.training:register",
    pretrained_config=pretrained_storage,
    inspect_quantized_only=False,
    validate_pretrained=validate_pretrained,
)
