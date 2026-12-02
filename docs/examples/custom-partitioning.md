# Stage partitioning

A stage is a contiguous group of operations in an exported PyTorch graph.
Build derives its tensor inputs and outputs. For training, it can compile
different ways to save or recompute activations within that stage. Plan
chooses among those implementations using measured costs.

## How `auto` finds stages

Consider a model with two repeated blocks and a separate output head.

```python
import torch
from torch import nn

class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(8)
        self.blocks = nn.ModuleList([nn.Linear(8, 8), nn.Linear(8, 8)])
        self.head = nn.Linear(8, 2)

    def forward(self, x):
        x = self.norm(x)
        for block in self.blocks:
            x = block(x).relu()
        return self.head(x)

model = Decoder()
rows = torch.randn(17, 8)
```

1. Build looks for outer groups with at least two direct children of the same
   module class. Here it finds `blocks`. A group can be a `ModuleList`,
   `Sequential` or an ordinary module.
2. It walks executable FX nodes in graph order. Module paths in
   `node.meta["nn_module_stack"]` identify calls belonging to `blocks.0` and
   `blocks.1`. Moving to a different child starts a stage. The root-level
   `relu()` after each call stays with that block.
3. Operations before the first block form a prologue. After the last block,
   a call attributed to a module outside the group starts an epilogue.
   Here these are `norm` and `head`. Without a repeated group in the exported
   computation, `auto` produces one stage.

| Policy | Stage boundaries in this model |
| --- | --- |
| `"auto"` (default) | `norm` → `blocks.0 + relu` → `blocks.1 + relu` → `head` |
| `"whole"` | One stage from `norm` through `head` |
| `EveryNNodes(3)` below | `norm + blocks.0 + relu` → `blocks.1 + relu + head` |

Each arrow is a boundary where Build derives data dependencies. Repeated
stages can share compiled code while keeping their own calls and weights.
Profile measures these choices after capture.

## Write a custom policy

Implement `assign_stages(graph_module, module)`. This policy groups every
three executable FX nodes together. With six operations in the forward
graph above, it produces two stages. A model-specific policy can use operator
targets or module paths to choose a semantic boundary instead.

```python
from dataclasses import dataclass
from localmotion import build_forward

@dataclass(frozen=True)
class EveryNNodes:
    nodes_per_stage: int

    def __post_init__(self):
        if self.nodes_per_stage < 1:
            raise ValueError("nodes_per_stage must be positive")

    def assign_stages(self, graph_module, module):
        nodes = (
            node for node in graph_module.graph.nodes
            if node.op not in {"placeholder", "get_attr", "output"}
        )
        return {
            node.name: index // self.nodes_per_stage
            for index, node in enumerate(nodes)
        }

program = build_forward(model, example_args=(rows,), partition=EveryNNodes(3))
```

Give every executable node one nonnegative integer label. Each label must
cover one contiguous run in graph order. Leave the graph and model unchanged.
Build checks the assignments and derives aliases, mutations and backward
dependencies. For a training step, the exported graph also contains the loss
computation. The policy sees those additional operations.

```python
from localmotion import build_step

def objective(model, rows, targets):
    return (model(rows) - targets).square().mean(), {}

step = build_step(
    model,
    objective=objective,
    optimizer=torch.optim.AdamW(model.parameters(), lr=0.001, foreach=False),
    example_args=(rows, torch.randn(17, 2)),
    partition=EveryNNodes(3),
)
```

## Compare partitions in a training run

Supply alternatives to `build_training` as named policies. This compares
automatic and whole-graph partitioning at one microbatch size.

```python
from localmotion_client import BuildCandidates
from localmotion_client.preparation import Policy

candidates = BuildCandidates(
    microbatch_sizes=[128],
    partitioning=[
        Policy("localmotion/partition@1", {"mode": "auto"}),
        Policy("localmotion/partition@1", {"mode": "whole"}),
    ],
)
```

For a custom training workload, register the policy in your package’s
registration hook. Here `source()` supplies that package's
`ComponentSource`, as in the [extension example](../python/advanced/writing-extensions.md).
The frozen dataclass serves as both configuration and policy.

```python
from localmotion.training.components import PolicyComponent

def register(registry):
    registry.add_policy(
        PolicyComponent("my_package/every_n_nodes@1", "partition",
                        EveryNNodes, lambda config: config),
        source=source(),
    )
```

Select it with `Policy("my_package/every_n_nodes@1", {"nodes_per_stage": 3})`
in `BuildCandidates.partitioning`. The GLM
workload uses module paths to bound decoder and vision blocks. Inkling can
also introduce expert boundaries on selected attention layers.
[Policy registration](../python/advanced/components.md#preparation-and-capture) ·
[GLM policy](../../packages/workloads/src/localmotion_workloads/models/shared/glm/partitioning.py) ·
[Inkling build cases](../../packages/workloads/src/localmotion_workloads/models/inkling2_mini/README.md#attention-memory-at-long-sequence-lengths)

To split work inside a stage along a tensor axis, see
[Axis chunking](../python/advanced/build/chunking.md).
[Partitioning architecture](../architecture/partitioning.md) describes stage
occurrences, graph contracts and how training folds control-only stages.
