"""Shared GLM integration with the ordinary installed decoder components."""

from localmotion_workloads.components.decoder import register as register_decoder

from .configuration import build, capture_context, create
from .initialization import describe


def register(registry, settings):
    register_decoder(
        registry,
        settings,
        create=create,
        context_parallel=True,
        build=build,
        initialization=describe,
        capture_context=capture_context,
        capabilities=("target_logprobs",),
        sources=(
            "models/families/glm/layers.py",
            "models/families/glm/inputs.py",
            "models/families/glm/lora.py",
            "models/families/glm/moe.py",
            "models/families/glm/partitioning.py",
            "models/families/glm/training",
            "models/families/glm/initialization",
            "models/families/glm/checkpoint",
        ),
        providers=("tilelang", "cudnn", "flash_mla", "deep_gemm", "tile_kernels"),
    )
