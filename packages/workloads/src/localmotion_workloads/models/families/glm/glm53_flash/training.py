"""glm53_flash settings using shared GLM and public decoder hooks."""

from dataclasses import dataclass

from localmotion_workloads.components.decoder.configuration import ImageSettings
from localmotion_workloads.models.families.glm.training import register as register_glm
from localmotion_workloads.models.families.glm.training.configuration import (
    Settings as GLMSettings,
)

from . import config


@dataclass(frozen=True)
class Settings(GLMSettings, ImageSettings):
    family = "glm53_flash"
    catalog = config
    moe = True
    hybrid = True


def register(registry):
    register_glm(registry, Settings)
