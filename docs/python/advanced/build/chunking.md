# Axis chunking

Long-context training increases the workspace needed by projections and
MLPs as the token count grows. Axis chunking runs token-independent work
a slice at a time, bounding the temporary tensors each call needs.
The microbatch keeps its token count and each packed sequence keeps its full
attention context.

## Compare full projections with 8K chunks

Qwen3-30B-A3B can pack four 32K sequences into one 128K-token microbatch.
The built-in packed-text policy lets Build compare full projections with
projections evaluated on 8K tokens at a time.

```python
from localmotion_client.text import text_build_candidates

candidates = text_build_candidates(
    microbatch_tokens=[131072],
    projection_chunks=[0, 8192],
)
```

`0` is the default and uses the full microbatch. With `8192`, each eligible
projection runs **16 times with the same weights**. Profile measures the
complete task for each candidate so Plan can weigh the workspace savings
against the cost of the additional calls. Run
`python examples/qwen_build_policies.py chunking` to write `chunking/build.lm`.
[Runnable Qwen example](../../../../examples/qwen_build_policies.py)

## How chunk regions work

A checkpoint **stage** is where Plan can choose how much to save for backward.
A **chunk region** groups operations inside one forward or backward task.
In `ChunkRegions(partition=..., chunking=...)`, the partition policy sets the
region boundaries. The chunking policy receives a `StageInfo` for each region.
It returns `AxisChunks` to slice that region along a chosen tensor axis, or
`None` to run it whole. Each region belongs to the same checkpoint stage. The built-in text policy
cuts around operations that consume complete sequences or routing metadata.
[Packed-text chunk policy](../../../../packages/workloads/src/localmotion_workloads/policies/text/execution.py)

The attention path through a Qwen3-30B-A3B decoder block uses both kinds of region.

| Operations in forward order | Execution for 128K packed tokens |
| --- | --- |
| Input normalization and Q, K, V projections | Process 16 slices of 8192 token rows. Assemble the Q, K and V inputs for attention. |
| Packed attention | Run once across all 131072 positions. Sequence offsets preserve four independent 32768-token attention contexts. |
| Attention output projection, residual and normalization | Process 16 slices of 8192 rows. Each slice writes its corresponding output rows. |
| Routed expert computation | The default grouped-GEMM provider consumes the full token extent. It routes each token to 8 of 128 experts. |

The full model declares 30.53 billion parameters (56.87 GiB of BF16 weights).
One block’s query projection has a `[4096, 2048]` BF16 weight (16 MiB).
For 131072 tokens, its `[131072, 4096]` output is **1 GiB**. An 8192-row
call produces **64 MiB** using the same 16 MiB weight. The next region still
needs the full query for attention. These sizes describe individual tensors.
Profile measures peak workspace with all live tensors present.
[Qwen model dimensions](../../../../packages/workloads/src/localmotion_workloads/models/qwen3moe/config.py)

Backward uses the same sequence offsets. Input gradients from a token-local
projection occupy disjoint rows. Its weight gradient adds contributions from
all 16 slices. The graph-pair policy determines which activations live from
forward to backward.
[Graph-pair policies](stage-policies.md)

Expert computation has a separate `moe_chunks` setting. The Qwen example
uses the default full-size expert computation. For a supported expert
implementation, `ChunkRegions` can nest. For example, the policy can run
an expert region in 16384-token slices and its router projection in
8192-token slices inside each one.

## Write a custom chunk policy

To reproduce the query projection above on its own, select the token axis
of the linear layer’s input. Build reads the shapes from meta tensors.

```python
from dataclasses import dataclass

import torch
from torch import nn

from localmotion import build_forward
from localmotion.pytorch import AxisChunks, StageInfo
from localmotion.task import TaskInputRole

@dataclass(frozen=True)
class ProjectionRows:
    size: int

    def configure_stage(self, stage: StageInfo) -> AxisChunks | None:
        if stage.terminal or stage.operators != ("aten.linear.default",):
            return None
        rows = {
            index: 0
            for index, role in enumerate(stage.input_roles)
            if role in (TaskInputRole.USER_INPUT, TaskInputRole.ACTIVATION)
        }
        return AxisChunks(chunk_size=self.size, inputs=rows) if rows else None

with torch.device("meta"):
    projection = nn.Linear(2048, 4096, bias=False, dtype=torch.bfloat16)
    inputs = torch.empty(131072, 2048, dtype=torch.bfloat16)

program = build_forward(
    projection, example_args=(inputs,), chunking=ProjectionRows(8192)
)
```

`StageInfo` describes the current stage’s operators, tensor geometry, input
roles and module paths. In `AxisChunks.inputs`, a **key** is a position in
the stage’s input list. Its **value** is a dimension of that tensor. Here
dimension 0 is the row axis. Omitting the parameter input shares the
weight across slices. Returning `None` runs a stage whole.

A shorter final slice gets its own compiled shape. Operations such as a
softmax across rows mix information along that axis and must run whole or
use a different valid axis. Build checks the axis through supported operations.
For an opaque operator, its adapter can supply an `OperatorRule` describing
sliced outputs and additive reductions.

For a custom workload, register a factory returning the policy with kind
`"chunking"` and pass its name in `BuildCandidates.chunking`. The
[partitioning example](../../../examples/custom-partitioning.md#compare-partitions-in-a-training-run)
shows the registration hook.
[Frontend API](../../../reference/engine/frontend.rst) ·
[Axis propagation and bounded composition](../../../architecture/axis-chunking.md)
