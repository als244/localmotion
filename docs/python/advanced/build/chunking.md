# Axis chunking

Chunking runs a computation on slices of one logical tensor axis within a
microbatch. A projection can process rows independently, which can reduce
temporary memory. Each microbatch can contain several chunks. Profile
measures the complete chunked task, including the cost of repeated calls.

## A row-wise projection

A linear layer with input `[17, 8]` and weight `[12, 8]` produces `[17, 12]`.
A chunk size of 7 runs rows **7 + 7 + 3**. Every call uses the full weight
matrix and writes its own rows into the output. Build compiles a separate
form for the shorter last slice.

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

projection = nn.Linear(8, 12, bias=False)
inputs = torch.randn(17, 8)
program = build_forward(
    projection, example_args=(inputs,), chunking=ProjectionRows(7)
)
```

`StageInfo` describes the current stage’s operators, tensor geometry, input
roles and module paths. In `AxisChunks.inputs`, a **key** is a position in
the stage’s input list. Its **value** is a dimension of that tensor. Here
dimension 0 is the row axis. Omitting the parameter input shares the
weight across slices. Returning `None` runs a stage whole.

During backward, input gradients cover disjoint rows. Contributions to a
shared weight gradient add across chunks. Operations such as a softmax
across rows mix information along that axis and must run whole or use a
different valid axis. Build checks the axis through supported operations.
For an opaque operator, its adapter can supply an `OperatorRule` describing
sliced outputs and additive reductions.

## Choose candidates

Direct builders default to `chunking=None`, which runs stages whole. A
workload can supply a default policy or offer several measured
alternatives. For packed text, this example compares a full projection with
8192-token slices at the same 32768-token microbatch size.

```python
from localmotion_client.text import text_build_candidates

candidates = text_build_candidates(
    microbatch_tokens=[32768],
    projection_chunks=[0, 8192],
)
```

Here `0` requests a full projection. Attention preserves sequence boundaries.
Use `moe_chunks` for a separate expert chunk size. For a custom workload,
follow the [partition policy registration example](../../../examples/custom-partitioning.md#compare-partitions-in-a-training-run)
with kind `"chunking"`, configuration class `ProjectionRows` and a factory
that returns the configured instance. For a registration named
`my_package/projection_rows@1`, pass
`Policy("my_package/projection_rows@1", {"size": 7})` in
`BuildCandidates.chunking`. Plan compares the candidates you built and profiled.

A stage can also contain several execution regions. `ChunkRegions` applies
a partition and chunk policy to the stage's forward and backward graphs.
For example, keep attention whole while slicing a neighboring projection.
Region intermediates count as task workspace. For different inner and outer
chunk sizes, nest regions with `AxisChunks.regions`.
[Frontend API](../../../reference/engine/frontend.rst) ·
[Axis propagation and bounded composition](../../../architecture/axis-chunking.md)
