"""A generic module-entry checkpoint cut preserves the surrounding base stages."""

import pytest
import torch
from torch import nn

from localmotion.pytorch.partition.policy import resolve_partition_assignments
from localmotion_workloads.components.module_boundaries import BeforeModules


class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = nn.ModuleList(
            [
                nn.Sequential(nn.Linear(4, 4), nn.SiLU(), nn.Linear(4, 4))
                for _ in range(2)
            ]
        )

    def forward(self, x):
        for block in self.blocks:
            x = x + block(x)
        return x


@pytest.mark.parametrize("base", ("whole", "auto"))
def test_split_at_module_entry(base):
    module = Decoder()
    graph = torch.export.export(module, (torch.ones(3, 4),)).graph_module
    original, _ = resolve_partition_assignments(graph, module, base)
    selected, _ = resolve_partition_assignments(
        graph, module, BeforeModules(("blocks.*.1",), base)
    )
    assert len(set(selected.values())) == len(set(original.values())) + 2
    for path in ("blocks.0.1", "blocks.1.1"):
        (activation,) = [
            n
            for n in selected
            if any(owner == path for owner, _ in n.meta["nn_module_stack"].values())
        ]
        assert selected[activation] > selected[activation.args[0]]
    with pytest.raises(ValueError, match="no module matched"):
        BeforeModules(("blocks.*.missing",)).assign_stages(graph, module)
