"""OLMoE registration using shared decoder preparation and initialization."""

from localmotion_workloads.components.decoder import register as register_decoder
from localmotion_workloads.components.decoder.configuration import (
    Settings as DecoderSettings,
)

from . import config


class Settings(DecoderSettings):
    family = "olmoe"
    catalog = config
    moe = True
    expert_lora = True
    block_activation_group_size = None

    def __post_init__(self):
        super().__post_init__()
        if self.architecture["head_dim"] % 2:
            raise ValueError("OLMoE rotary head width must be even")


def register(registry):
    register_decoder(registry, Settings, context_parallel=True)
