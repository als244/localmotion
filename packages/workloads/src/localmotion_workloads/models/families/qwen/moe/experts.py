"""Normalized top-k experts, with optional caller-selected expert parallelism
and routed-expert LoRA factors (``localmotion_workloads.lora.routed``)."""

import mlops
import torch
from mlops.lora.experts import expert_lora
from torch import nn

from localmotion_workloads.lora.routed import factors, reset_factors
from localmotion_workloads.models.expert_names import accept_legacy_state
from localmotion_workloads.models.experts import ExpertBanks, take_router
from localmotion_workloads.models.moe import parallel_forward
from localmotion_workloads.models.moe.routing import masked_statistics

from .initialization import Linear


class SharedExpert(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.gate_up = Linear(
            config.d_model, 2 * config.d_ff_shared, std=config.initializer_range
        )
        self.gate_up.lora_splits = (config.d_ff_shared, config.d_ff_shared)
        self.down = Linear(
            config.d_ff_shared, config.d_model, std=config.initializer_range
        )
        self.gate = Linear(config.d_model, 1, std=config.initializer_range)

    def forward(self, hidden):
        gate, up = self.gate_up(hidden).chunk(2, dim=-1)
        return self.down(mlops.swiglu(gate, up)) * self.gate(hidden).sigmoid()


class MoE(nn.Module):
    def __init__(self, config, index=None, *, expert_factory, block_fp8=None):
        super().__init__()
        accept_legacy_state(self, config.model_family)
        self.config = config
        shared = SharedExpert(config) if config.d_ff_shared else None
        experts = expert_factory()
        self.expert_parallel = experts is not None
        if block_fp8 is None:
            # Decoder blocks select precision by layer. Standalone callers can
            # supply either bank's layout explicitly and default to floating weights.
            encoded = index is not None and getattr(config, "fp8_checkpoint", False)
            block_fp8 = tuple(
                encoded
                and f"blocks.{index}.moe.experts.{bank}" not in config.bf16_from_fp8
                for bank in ("gate_up_weight", "down_weight")
            )
        self.expert_compute_precision = "auto_block_128" if any(block_fp8) else None
        # Preserve parameter order for PyTorch optimizers saved by ordinal.
        if self.expert_parallel:
            self.shared = shared
            self.router = take_router(experts)
            self.experts = experts
        else:
            self.experts = ExpertBanks.empty(*self.expert_shapes, block_fp8=block_fp8)
            self.shared = shared
            self.router = Linear(
                config.d_model, config.n_experts, std=config.initializer_range
            )
            self.reset_parameters()

    @property
    def expert_shapes(self):
        """The routed experts' gate/up and down banks, ``[E, out, in]``."""
        c = self.config
        return (
            (c.n_experts, 2 * c.d_ff_expert, c.d_model),
            (c.n_experts, c.d_model, c.d_ff_expert),
        )

    def reset_parameters(self):
        if not self.expert_parallel:
            from mlops.block_fp8 import BlockFP8Weight

            for weight in (self.experts.gate_up_weight, self.experts.down_weight):
                if isinstance(weight, BlockFP8Weight):
                    if weight.device.type != "meta":
                        with torch.no_grad():
                            weight.copy_(
                                nn.init.normal_(
                                    torch.empty_like(weight),
                                    std=self.config.initializer_range,
                                )
                            )
                else:
                    nn.init.normal_(weight, std=self.config.initializer_range)
            if getattr(self.experts, "lora_config", None) is not None:
                reset_factors(self.experts)

    def forward(self, hidden, residual, *, router_mask=None):
        c = self.config
        lora = getattr(self.experts, "lora_config", None)
        routing = {"top_k": c.top_k, "routing_mode": "topk_then_softmax"}
        if self.expert_parallel:
            routed, counts, probability_sum = parallel_forward(
                self.experts, hidden, self.router.weight, router_mask=router_mask
            )
            output = residual + routed
        elif lora is None:
            output, _auxiliary, counts, probability_sum = mlops.moe(
                hidden,
                residual,
                self.router.weight,
                self.experts.gate_up_weight,
                self.experts.down_weight,
                compute_precision=self.expert_compute_precision,
                **routing,
            )
        else:
            output, _auxiliary, counts, probability_sum = expert_lora(
                hidden,
                residual,
                self.router.weight,
                self.experts.gate_up_weight,
                self.experts.down_weight,
                *factors(self.experts),
                scale=lora.scale,
                compute_precision=self.expert_compute_precision,
                **routing,
            )
        if self.shared is not None:
            output = output + self.shared(hidden)
        if router_mask is not None and not self.expert_parallel:
            counts, probability_sum = masked_statistics(
                hidden,
                self.router.weight,
                router_mask,
                **routing,
            )
        return output, counts, probability_sum
