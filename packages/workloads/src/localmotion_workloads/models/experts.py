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
    def empty(cls, gate_up, down):
        return cls(nn.Parameter(torch.empty(gate_up)), nn.Parameter(torch.empty(down)))


def take_router(experts):
    """Give the model sole ownership of the provider's router for explicit routing."""
    weight = experts.router_weight
    out_features, in_features = weight.shape
    router = nn.Linear(in_features, out_features, bias=False, device="meta")
    router.weight = weight
    experts.register_parameter("router_weight", None)
    return router
