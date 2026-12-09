"""PyTorch parameter owners shared by local and distributed expert models."""

import torch
from torch import nn


class ExpertBanks(nn.Module):
    """Gate/up and down matrices, each stored as an [experts, out, in] bank."""

    def __init__(self, gate_up_weight, down_weight):
        super().__init__()
        self.gate_up_weight = gate_up_weight
        self.down_weight = down_weight

    @classmethod
    def empty(cls, gate_up, down, *, block_fp8=(False, False)):
        def parameter(shape, encoded):
            if not encoded:
                return nn.Parameter(torch.empty(shape))
            from mlops.block_fp8 import BlockFP8Weight
            from mlops.kernels.block_fp8 import scale_shape

            return nn.Parameter(
                BlockFP8Weight(
                    torch.empty(shape, dtype=torch.float8_e4m3fn),
                    torch.empty(scale_shape(*shape), dtype=torch.float32),
                    dtype=torch.get_default_dtype(),
                )
            )

        return cls(parameter(gate_up, block_fp8[0]), parameter(down, block_fp8[1]))


def take_router(experts):
    """Give the model sole ownership of the provider's router for explicit routing."""
    weight = experts.router_weight
    out_features, in_features = weight.shape
    router = nn.Linear(in_features, out_features, bias=False, device="meta")
    router.weight = weight
    experts.register_parameter("router_weight", None)
    return router
