# Parallelism

Use `BuildCandidates.parallelism` to compare ways to split a training update
across workers. Each worker has a rank, numbered from zero. Build compiles
each candidate, Measure records its costs on your hardware, and Plan compares
complete updates under your memory budgets.

## Data parallelism (DP)

With `data_parallel(8)`, eight ranks process eight independent microbatches
at a time. Each rank uses the full weights of each layer for computation.
By default, ranks [shard weights, gradients and optimizer state](#zero-style-storage)
for large parameters and gather weights as needed.

## Expert parallelism (EP)

For a mixture-of-experts model, `expert_parallel(8, experts=expert_weights)`
splits the selected expert banks across eight ranks. Each rank starts with
its own microbatch and runs the experts it owns for the whole group. With
128 experts, each rank owns 16 experts per layer.

Select expert banks by their names in `model.named_parameters()`. For example,
`blocks.0.moe.experts.gate_up_weight` names the same Qwen parameter under DP
and EP. Its local shape changes with the number of experts on each rank.
The router keeps the name `blocks.0.moe.router.weight`. For adapter training,
see [which LoRA factors to shard](moe-lora.md#use-the-same-layout-in-data-and-expert-parallel-training).
A custom workload supplies the local shapes and collective operations for its
sharded parameters.

## Context parallelism (CP)

Use `context_parallel(base, size=4)` to split one packed text or multimodal
microbatch across four ranks. Submit complete examples to `training.step`.
The microbatch size counts tokens in the whole pack, and each rank processes
one quarter of its decoder rows.

CP preserves the base layout's expert groups, parameter storage and replica
reductions. See the [context parallelism guide](context-parallelism.md) for
supported models, group sizes, sequence boundaries and multimodal inputs.

## Combine parallelism strategies

Start with a data or expert layout for the total GPU count. CP groups those
same GPUs into fewer independent input partitions. All four layouts below
use eight GPUs and 65,536 tokens per full microbatch for the
[Qwen3-30B-A3B workload](../../../examples/qwen-pretraining.md#workload).

```python
from localmotion_client import BuildCandidates
from localmotion_client.parallelism import (
    context_parallel, data_parallel, expert_parallel,
)

expert_weights = [
    "blocks.*.moe.experts.gate_up_weight",
    "blocks.*.moe.experts.down_weight",
]
dp = data_parallel(8)
ep = expert_parallel(8, experts=expert_weights)
candidates = BuildCandidates(
    microbatch_limits={"max_sequence_length": 4096, "max_sequences": 128},
    microbatch_sizes=[65536],
    parallelism=[dp, ep, context_parallel(dp, size=4), context_parallel(ep, size=4)],
)
```

| Layout | Packs in parallel | Tokens/GPU per microbatch | Local experts per layer |
| --- | ---: | ---: | ---: |
| DP8 | 8 | 65,536 | 128 |
| EP8 | 8 | 65,536 | 16 |
| DP8 + CP4 | 2 | 16,384 | 128 |
| EP8 + CP4 | 2 | 16,384 | 16 |

With CP4, ranks 0–3 share one pack and ranks 4–7 share another. With EP8
and CP4 together, all eight ranks still form one expert group serving both
packs.

Pass `build_candidates=candidates` to `build_training` or the
[training client](../../client.md). At a fixed global batch of 2,097,152
tokens, one update uses 32 full packs. Each GPU processes four microbatches
without CP and 16 with CP4.

## ZeRO-style storage

Choose the state to shard using `Parallelism.dp`. These three layouts each
run ordinary data-parallel compute on eight independent input partitions.

| Layout | Compute weights | Gradients | Optimizer state and masters |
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
    compute_weights="replicated",
    gradients="sharded",
    optimizer="sharded",
    min_shard_bytes=0,
)
```

The zero threshold applies the declared modes to every trainable tensor.
The default 2 MiB threshold uses the size of the compute weight before storage
sharding. A smaller weight stays replicated. With eight-way sharding, each rank
contributes 256 KiB to the all-gather for a weight of exactly 2 MiB.

When the optimizer and persistent weights use the same ordered shards, each
rank can write its updated shard directly to spill. Plan omits the post-update
all-gather if no later task or caller needs the full weight. The next full-weight
fetch gathers the updated shards. Replicated weight storage with a sharded
optimizer still requires each rank to receive the other ranks' updates.

When fetching a sharded weight, Execute copies the local shard into its
place in the full device buffer, then gathers the remaining shards. During
that gather the next eligible fetch can start its host copy. This uses the
next fetch's planned destination and respects its trigger and memory reuse
dependencies. Training tasks wait for the entire weight. Replanning from
saved measurements enables this overlap. Older saved plans keep their
original serial fetches.

With `stage_delayed`, Plan can also give the optimizer a device buffer the size
of its local weight shard. The full weight can then leave device memory after
its last backward use, before the optimizer runs. Both device buffers fetch
from the same persistent host shard. Plan charges the extra local fetch and
counts the host storage once. This requires matching shard sizes and rank
order, a terminal update, and explicit dependencies on all old-weight readers.
Gradient reductions still finish before the update.

## Groups, replicas and custom layouts

For automatic replica placement and explicit per-rank GPU selection on a
cluster, see [Rank placement across nodes](rank-placement.md).

Two four-rank replicas can process eight independent input partitions. Rank
0 and rank 4 store copies of the same quarter of each sharded parameter.

For a gradient sharded within each replica, reduce-scatter combines the
gradients within that replica. An all-reduce between the owners of the same
shard then combines contributions across replicas before the optimizer runs.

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

(replicated-compute-weights)=
## Replicated BF16 compute weights with sharded FP32 masters

These layouts use the Qwen pretraining workload's BF16 compute weights and
FP32 AdamW masters, gradients and moments. Ranks 0–7 are on the first node
and ranks 8–15 on the second. [Qwen pretraining walkthrough](../../../examples/qwen-pretraining.md)

### Flat DP16 with a BF16 copy per node

All 16 ranks contribute independent data. Each node holds a complete BF16
weight, sharded across its eight GPUs. A single FP32 master is sharded across
all 16 GPUs, together with its gradients and optimizer state.

```python
from localmotion_client import Parallelism
from localmotion_client.parallelism import ParameterStorage, data_parallel

nodes = (tuple(range(8)), tuple(range(8, 16)))
# Consecutive master shards belong to corresponding ranks on opposite nodes.
owners = (0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5, 13, 6, 14, 7, 15)

flat_dp16 = Parallelism(
    ranks_per_replica=16,
    groups={"nodes": nodes, "owners": (owners,)},
    inputs=data_parallel(16).inputs,
    default_parameter_storage=ParameterStorage(
        group="owners",
        compute_weights="sharded",
        compute_weight_group="nodes",
        gradients="sharded",
        optimizer="sharded",
    ),
)
```

Ranks 0 and 8 update adjacent sixteenths of the master. Each casts its result
to BF16 and exchanges it with the other rank. Both can now store the first
eighth of the compute weight. The other seven pairs do the same. The next
forward fetch gathers within each node. A layout whose owner slices do not
line up this way can gather the full updated weight within the optimizer
group before each holder stores its range.

### Two EP8 groups with replicated BF16 experts

Each group splits Qwen's 128 experts eight ways. Ranks 0 and 8 each retain
all the BF16 weights for experts 0–15. Each owns half of the FP32 master,
gradients and AdamW moments for those same experts.

```python
from localmotion_client.parallelism import expert_parallel

two_ep8 = expert_parallel(
    16,
    ranks_per_expert_group=8,
    experts=[
        "blocks.*.moe.experts.gate_up_weight",
        "blocks.*.moe.experts.down_weight",
    ],
)
```

Token exchange stays within each EP8 group. Ranks 0 and 8 reduce-scatter
their expert gradients, update their master halves, then all-gather the
updated BF16 halves **with each other**. The other seven rank pairs do the
same for their own experts. Dense and router parameters keep their compute
weights and gradients on every rank. Their masters and moments are sharded
over all 16 ranks for tensors at or above `min_shard_bytes`.

Pass `parallelism=[flat_dp16, two_ep8]` in `BuildCandidates` to build,
measure and compare both layouts for the same workload.

## Matrix optimizer sharding

A matrix optimizer such as Muon operates on complete matrices. For
Qwen3-30B-A3B, apply Muon to attention projections and each matrix in a
routed expert bank. AdamW updates the MoE routers, language-model output
head, token embedding, normalization scales and any biases.

Dense linear weights, their gradients and optimizer state are replicated, so
each rank can update a whole dense matrix. Shard expert banks of shape
`[experts, rows, columns]` along the **expert axis**. With 128 experts on
eight ranks, each rank updates 16 complete matrices per bank.

```python
from localmotion_client import Optimizer, Parallelism
from localmotion_client.parallelism import ParameterStorage, Sharded, data_parallel

layout = Parallelism(
    ranks_per_replica=8,
    groups={"all_ranks": [list(range(8))], "local": [[rank] for rank in range(8)]},
    parameter_placements={name: Sharded("all_ranks", dim=0) for name in expert_weights},
    default_parameter_storage=ParameterStorage(
        group="all_ranks", compute_weights="replicated", gradients="replicated",
        optimizer="replicated",
    ),
    parameter_storage={name: ParameterStorage(group="local") for name in expert_weights},
    inputs=data_parallel(8).inputs,
)
```

Qwen uses the same PyTorch parameter names under DP and EP. Assign the
attention projections and expert banks to Muon. The routers and output head
use AdamW alongside embeddings and norms.

```python
from torch import nn

def optimizer_groups(model):
    linear_weights = {
        id(layer.weight) for layer in model.modules() if isinstance(layer, nn.Linear)
    }
    expert_banks = (
        ".moe.experts.gate_up_weight",
        ".moe.experts.down_weight",
    )
    matrix, adamw = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        is_projection = id(param) in linear_weights or name.endswith(expert_banks)
        is_router_or_head = (
            name.endswith(".moe.router.weight") or param is model.lm_head.weight
        )
        if is_projection and not is_router_or_head:
            matrix.append(param)
        else:
            adamw.append(param)
    return [
        {"params": matrix, "algorithm": "muon"},
        {"params": adamw, "algorithm": "adamw"},
    ]
```

With all 48 Qwen3-30B-A3B blocks trainable, Muon updates 192 attention
projections and 96 expert banks, for 288 parameter tensors in total. AdamW
updates 243 tensors, including all 48 routers, `lm_head.weight` and `embed.weight`.

Pass these groups to an application-provided, capturable PyTorch optimizer
that implements both updates and reads the `algorithm` key. Apply
orthogonalization independently to each matrix in a local bank. Register
the factory as an `OptimizerComponent` and select its ID on the workload,
for example `Optimizer("my_package/muon_adamw@1")`. Ordinary flat sharding
can split rows or columns of one matrix. Using it for this update would
require reconstructing the matrix or implementing distributed matrix math.
[Register an optimizer](../writing-extensions.md) · [Optimizer API](../../../reference/client/settings.rst)

```{toctree}
:hidden:
:maxdepth: 1

context-parallelism
rank-placement
```
