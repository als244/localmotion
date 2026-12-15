"""Checkpoint-precision GLM values for the common bounded tensor loader."""

import math
from dataclasses import replace

import torch

from localmotion.checkpoint.initialization import (
    fill_generated,
    validate_chunk,
    validate_range,
)
from localmotion_workloads.models.expert_names import current_name, seed_name
from localmotion_workloads.models.families.glm.checkpoint import physical_state
from localmotion_workloads.models.families.glm.initialization.roles import (
    physical_state_roles,
)


class Initialize:
    block_elements = 256 << 10

    def __init__(self, model, *, source=None, initialization="random", seed=0):
        self.seed, self.std = seed, model.config.initializer_range
        self.source = source if initialization == "checkpoint" else None
        self.checkpoint_ranges = self._ranges if self.source is not None else None
        tensors = physical_state(model)
        self.geometry = {
            name: (tuple(tensor.shape), tensor.dtype)
            for name, tensor in tensors.items()
        }
        if self.source is None:
            self.roles = physical_state_roles(model, tensors)
        else:
            if source.conversions:
                raise ValueError(
                    "bounded initialization requires checkpoint expert storage; "
                    "this recipe does not convert expert formats"
                )
            self.roles = {
                name: "lora_a" if name.endswith("_a") else "zero"
                for name in tensors
                if name.rsplit(".", 1)[-1].startswith("lora_")
            }

        if "visual.inv_freq" in tensors:
            self.roles["visual.inv_freq"] = "vision_frequency"

    def __call__(self, request, destination):
        request = replace(request, name=current_name("glm", request.name))
        validate_chunk(request, destination)
        if self.geometry[request.name] != (tuple(request.shape), destination.dtype):
            raise ValueError(
                f"initialization shape or dtype differs for {request.name}"
            )
        if request.name not in self.roles:
            assert self.source is not None
            self.source.copy_chunk(
                request.name, request.shape, request.offset, destination
            )
        else:
            fill_generated(
                request,
                destination,
                sample=self.values,
                seed=self.seed,
                seed_name=seed_name("glm", request.name),
                block_elements=self.block_elements,
                constant={"zero": 0.0, "one": 1.0, "fp8_scale": self.std / 64}.get(
                    self.roles[request.name]
                ),
            )

    def _ranges(self, request, elements):
        validate_range(request, elements)
        name = current_name("glm", request.name)
        if name in self.roles:
            return None
        if self.geometry[name] != (tuple(request.shape), request.dtype):
            raise ValueError(f"initialization shape or dtype differs for {name}")
        return self.source.checkpoint_ranges(replace(request, name=name), elements)

    def values(self, name, shape, start, stop, generator):
        role = self.roles[name]
        if role == "vision_frequency":
            from localmotion_workloads.inputs.vision.tower import frequencies

            return frequencies(shape[0])[start:stop]
        sample = torch.empty(stop - start, dtype=torch.float32)
        if role == "lora_a":
            bound = shape[-1] ** -0.5
            return sample.uniform_(-bound, bound, generator=generator)
        if role == "dt_bias":
            sample.uniform_(math.log(1e-3), math.log(1e-1), generator=generator)
            dt = sample.exp_()
            return dt + torch.log(-torch.expm1(-dt))
        sample.normal_(std=64 if role == "fp8" else self.std, generator=generator)
        return sample.clamp_(-448, 448) if role == "fp8" else sample
