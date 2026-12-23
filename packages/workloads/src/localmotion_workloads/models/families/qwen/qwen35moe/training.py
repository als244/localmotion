"""Qwen hybrid MoE training with floating or block-FP8 expert banks."""

from dataclasses import dataclass, replace
from fnmatch import fnmatchcase

from localmotion_workloads.components import training_options
from localmotion_workloads.components.decoder import configuration
from localmotion_workloads.components.decoder import register as register_decoder
from localmotion_workloads.components.decoder.configuration import (
    ImageSettings as DecoderSettings,
)

from . import config


@dataclass(frozen=True)
class Settings(DecoderSettings):
    trainable_compute_weights: str = "bfloat16"
    family = "qwen35moe"
    catalog = config
    moe = True
    hybrid = True
    expert_lora = True
    block_activation_group_size = 128

    @property
    def native_expert_banks(self):
        if not self.architecture["fp8_checkpoint"]:
            return ()
        c = self.catalog.Config(**self.architecture)
        return tuple(
            name
            for layer in range(c.n_layers)
            for name, native_updates in c.fp8_parameters(layer)
            if native_updates and name not in c.bf16_from_fp8
        )

    @classmethod
    def configure(cls, model):
        values = training_options.configure(model, label=cls.family)
        policy = values.get("trainable_compute_weights", "bfloat16")
        if policy not in ("bfloat16", "checkpoint"):
            raise ValueError("trainable_compute_weights must be bfloat16 or checkpoint")
        architecture = values.get("architecture", {})
        if not architecture.get("fp8_checkpoint"):
            return values
        preset = values.get("preset", "tiny")
        if preset not in cls.catalog.PRESETS:
            raise ValueError(f"unknown {cls.family} preset: {preset}")
        c = replace(cls.catalog.PRESETS[preset], **architecture)
        converted = []
        for layer in range(c.n_layers):
            for name, native_updates in c.fp8_parameters(layer):
                selected = (
                    model.lora is None and native_updates
                    if model.trainable is None
                    else any(fnmatchcase(name, pattern) for pattern in model.trainable)
                )
                if selected:
                    if policy == "bfloat16":
                        converted.append(name)
                    elif not native_updates:
                        raise ValueError(
                            f"training {name} requires bfloat16 compute weights"
                        )
        values["architecture"] = {**architecture, "bf16_from_fp8": tuple(converted)}
        return values


def build(settings, context):
    from localmotion.training.components import ComponentLayout

    result = configuration.build(settings, context)
    layouts = list(result.component_layouts)
    for name in settings.native_expert_banks:
        layouts.extend(
            (
                ComponentLayout(name, ("_data",), (0, 1, 2), "mlops/block-fp8@1"),
                ComponentLayout(
                    name,
                    ("_scale",),
                    (0, 1, 2),
                    "mlops/block-fp8@1",
                    blocks=(1, 128, 128),
                ),
            )
        )
    projection = "mlops/block-fp8-grouped-projection@1"
    encoding = "mlops/block-fp8-encoding@1"
    return replace(
        result,
        component_layouts=tuple(layouts),
        allocation_invariants={
            **result.allocation_invariants,
            "torch.ops.mlops.block_fp8_grouped_projection.default": projection,
            "torch.ops.mlops.requantize_block_fp8.default": encoding,
        },
    )


def register(registry):
    register_decoder(
        registry,
        Settings,
        build=build,
        configure=Settings.configure,
        context_parallel=True,
        sources=("models/families/qwen/moe", "models/families/qwen/delta_net.py"),
    )
