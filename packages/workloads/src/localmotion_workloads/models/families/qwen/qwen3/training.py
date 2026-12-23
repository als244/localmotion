"""qwen3 settings using the shared decoder training hooks."""

from localmotion_workloads.components.decoder import register as register_decoder
from localmotion_workloads.components.decoder.configuration import (
    Settings as DecoderSettings,
)

from . import config


class Settings(DecoderSettings):
    family = "qwen3"
    catalog = config
    moe = False
    hybrid = False


def register(registry):
    register_decoder(registry, Settings, context_parallel=True)
