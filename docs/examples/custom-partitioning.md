# Stage partitioning

A stage is a contiguous group of operations in an exported PyTorch graph.
Build derives its tensor inputs and outputs. For training, it can compile
different ways to save or recompute activations within that stage. Plan
chooses among those implementations using measured costs.

## Compare `auto` and `whole` on Qwen3-30B-A3B

The installed `localmotion/partition@1` policy has two modes. Pass these
candidates to `build_training` to compile both modes for the same microbatch.

```python
from localmotion_client import BuildCandidates
from localmotion_client.preparation import Policy

candidates = BuildCandidates(
    microbatch_sizes=[131072],
    microbatch_limits={"max_sequence_length": 131072, "max_sequences": 1},
    partitioning=[
        Policy("localmotion/partition@1", {"mode": "auto"}),
        Policy("localmotion/partition@1", {"mode": "whole"}),
    ],
)
```

With 48 decoder blocks, one 131072-token sequence and a cross-entropy
objective, the two modes produce these forward stages.

| Mode | Stages in the compiled training step |
| --- | --- |
| `auto` (default) | Packing and embedding → one stage for each of decoder blocks 0–47 → final normalization and loss |
| `whole` | One stage covering the model and loss |

Each decoder block retains its own activation boundary under `auto`, so
Plan can choose a save or recompute pair for it. Optimizer tasks are
separate from these forward stages. Run
`python examples/advanced/qwen_build_policies.py partitioning` to write
`partitioning/builds.lm`.
[Runnable Qwen example](../../examples/advanced/qwen_build_policies.py)

## How `auto` finds stages

1. Build inspects the module hierarchy for outer groups with at least two
   direct children of the same class. Qwen3’s `blocks` is a `ModuleList`
   of 48 decoder blocks. Other models can use a `Sequential` or an ordinary
   module with repeated children.
2. Build walks executable FX nodes in graph order. Their
   `nn_module_stack` metadata identifies operations from `blocks.0` and
   subsequent blocks through `blocks.47`. Moving into the next block
   starts a new stage. A residual add can stay with its block.
3. Operations before the first block form the prologue. After the last
   block, a call to a module outside that group starts the epilogue.
   Qwen3’s final normalization and objective run there. Without a repeated
   group in the exported computation, `auto` produces one stage.

Build derives tensor dependencies at each boundary. Repeated stages can
share compiled code while keeping their own calls and weights.
[Built-in partition policy](../../packages/engine/src/localmotion/pytorch/partition/policy.py)

## Write a custom policy

This six-operation example uses a width of 2048 and two linear blocks.
A projection produces 128 scores per token. Meta tensors describe the
128K-token input without allocating training data.

```python
import torch
from torch import nn

class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(2048)
        self.blocks = nn.ModuleList([nn.Linear(2048, 2048) for _ in range(2)])
        self.head = nn.Linear(2048, 128)

    def forward(self, x):
        x = self.norm(x)
        for block in self.blocks:
            x = block(x).relu()
        return self.head(x)

with torch.device("meta"):
    model = Decoder().to(torch.bfloat16)
    rows = torch.empty(131072, 2048, dtype=torch.bfloat16)
```

Implement `assign_stages(graph_module, module)`. This policy groups every
three executable FX nodes together. Its first stage contains normalization,
the first linear layer and its ReLU. Its second contains the remaining
linear layer, ReLU and output head. A model-specific policy can use operator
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
    example_args=(rows, rows.new_empty(131072, 128)),
    partition=EveryNNodes(3),
)
```

## Compare partitions in a training run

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
workload uses module paths to bound decoder and vision blocks. For Inkling,
the installed `localmotion/inkling2_mini_split_global_experts@1` policy
starts from `auto` and adds a boundary before the expert MLP at global-
attention visits in the repeated core.
[Policy registration](../python/advanced/components.md#preparation-and-capture) ·
[GLM policy](../../packages/workloads/src/localmotion_workloads/models/families/glm/partitioning.py) ·
[Inkling build cases](../../packages/workloads/src/localmotion_workloads/models/families/inkling2_mini/README.md#attention-memory-at-long-sequence-lengths)

To split work inside a stage along a tensor axis, see
[Axis chunking](../python/advanced/build/chunking.md).
[Partitioning architecture](../architecture/partitioning.md) describes stage
occurrences, graph contracts and how training folds control-only stages.
