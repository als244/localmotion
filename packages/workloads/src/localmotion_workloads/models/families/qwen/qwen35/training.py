"""qwen35 settings using the shared decoder training hooks."""

from localmotion_workloads.components.decoder import register as register_decoder
from localmotion_workloads.components.decoder.configuration import (
    ImageSettings as DecoderSettings,
)

from . import config


class Settings(DecoderSettings):
    family = "qwen35"
    catalog = config
    moe = False
    hybrid = True


def register(registry):
    register_decoder(
        registry,
        Settings,
        context_parallel=True,
        sources=("models/families/qwen/delta_net.py",),
    )
