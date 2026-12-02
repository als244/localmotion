# Parallelism and ownership

Put rank layouts in `BuildCandidates.parallelism`. Each layout declares which
weights each rank computes with, where weights, gradients and optimizer state
live, and how each global batch reaches the ranks. Build captures the rank
programs, Profile measures them on the target GPUs, and Plan compares the
cost of a complete update.

## Data and expert parallelism

This Qwen example compares eight-way data parallelism and eight-way expert
parallelism at the same global batch and microbatch size.

```python
from localmotion import build_training
from localmotion_client import BuildCandidates
from localmotion_client.parallelism import data_parallel, expert_parallel

expert_weights = [
    "blocks.*.moe.experts.gate_up_weight",
    "blocks.*.moe.experts.down_weight",
]
build_training(
    "build.lm",
    workload,
    build_candidates=BuildCandidates(
        microbatch_sizes=[65536],
        parallelism=[data_parallel(8), expert_parallel(8, experts=expert_weights)],
    ),
)
```

With DP, each rank receives its own data and computes with the full weights of
each layer. Persistent storage can be sharded. With EP, the Qwen workload
constructs a local slice of each expert bank. Its expert kernels route tokens
among ranks. A custom workload using sharded parameters supplies the matching
local shapes and collective operations.

## ZeRO-style storage

Choose the state to shard using `Parallelism.dp`. These three layouts each
run ordinary data-parallel compute on eight independent input partitions.

| Layout | Weights | Gradients | Optimizer state and masters |
| --- | --- | --- | --- |
| ZeRO-1 | replicated | replicated | sharded |
| ZeRO-2 | replicated | sharded | sharded |
| ZeRO-3 | sharded | sharded | sharded |

```python
from localmotion_client import Parallelism
from localmotion_client.parallelism import data_parallel

zero2 = Parallelism.dp(
    ranks_per_replica=8,
    inputs=data_parallel(8).inputs,
    weights="replicated",
    gradients="sharded",
    optimizer="sharded",
    min_shard_bytes=0,
)
```

The zero threshold applies the declared modes to every trainable tensor.
The default threshold of 2 MiB keeps smaller tensors replicated. Planning
accounts for the resulting storage and transfers on each rank.

## Groups, replicas and custom layouts

Two four-rank replicas can process eight independent input partitions. Rank
0 and rank 4 store copies of the same quarter of each sharded parameter.

```python
two_replicas = Parallelism.dp(
    ranks_per_replica=4,
    num_replicas=2,
    inputs=data_parallel(8).inputs,
)
```

For a custom scheme, define named rank groups within **one replica**.
`Replicated()` and `Sharded(group, dim)` describe the tensor a rank uses
in compute. `ParameterStorage` sets the storage groups for each component
of that tensor. Use `parameter_placements` and `parameter_storage` to
override the defaults by parameter name or glob. Input partition groups use
rank numbers across **the entire run**. Declare which members receive each
field, how they combine outputs, and which contribute to the loss.
[Full declaration, selector and group rules](../../../reference/client/parallelism.rst)
· [Input routing](../../data.md)

## Matrix optimizer sharding

A matrix optimizer such as Muon operates on complete matrices. For a bank
of `[experts, rows, columns]` weights, shard the **expert axis**. With 128
experts on eight ranks, each rank's optimizer sees 16 complete matrices.
Keep the local bank's weights, gradients and optimizer state together.

```python
from localmotion_client import Optimizer, Parallelism
from localmotion_client.parallelism import ParameterStorage, Sharded, data_parallel

layout = Parallelism(
    ranks_per_replica=8,
    groups={"all_ranks": [list(range(8))], "local": [[rank] for rank in range(8)]},
    parameter_placements={name: Sharded("all_ranks", dim=0) for name in expert_weights},
    default_parameter_storage=ParameterStorage(
        group="all_ranks", weights="replicated", gradients="replicated",
        optimizer="replicated",
    ),
    parameter_storage={name: ParameterStorage(group="local") for name in expert_weights},
    inputs=data_parallel(8).inputs,
)
```

The workload exposes each rank's local banks. A custom optimizer component
can assign the expert matrices to its matrix update and other parameters to
AdamW. In its optimizer factory, the parameter groups would look like this.

```python
matrix_params, adamw_params = [], []
for name, parameter in model.named_parameters():
    if parameter.requires_grad:
        if name.endswith((".experts.gate_up_weight", ".experts.down_weight")):
            matrix_params.append(parameter)
        else:
            adamw_params.append(parameter)

groups = [
    {"params": matrix_params, "algorithm": "muon"},
    {"params": adamw_params, "algorithm": "adamw"},
]
```

Pass those groups to the component's capturable PyTorch optimizer. Its
matrix update applies orthogonalization independently to each matrix in
the local bank. Its AdamW update handles the second group. Register the
factory as an `OptimizerComponent` and select its installed ID, for example
`Optimizer("my_package/muon_adamw@1")`, on the workload. This example uses
an application-provided optimizer. The layout controls **where** it updates,
and the component implements **how**. Flat optimizer-state sharding suits
elementwise updates. It can split a single matrix into pieces and does not
preserve this matrix optimizer's update.
[Register an optimizer](../writing-extensions.md) · [Optimizer API](../../../reference/client/settings.rst)
