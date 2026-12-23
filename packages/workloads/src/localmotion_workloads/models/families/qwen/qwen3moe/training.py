"""qwen3moe settings using the shared decoder training hooks."""

from localmotion_workloads.components.decoder import register as register_decoder
from localmotion_workloads.components.decoder.configuration import (
    Settings as DecoderSettings,
)

from . import config


class Settings(DecoderSettings):
    family = "qwen3moe"
    catalog = config
    moe = True
    expert_lora = True
    block_activation_group_size = None
    hybrid = False


def register(registry):
    register_decoder(
        registry,
        Settings,
        context_parallel=True,
        sources=("models/families/qwen/moe", "models/families/qwen/delta_net.py"),
    )
