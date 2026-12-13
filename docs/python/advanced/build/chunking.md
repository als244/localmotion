# Axis chunking

Long-context training increases the workspace needed by projections and
MLPs as the token count grows. Axis chunking runs token-independent work
a slice at a time, bounding the temporary tensors each call needs.
The microbatch keeps its token count and each packed sequence keeps its full
attention context.

## Compare full projections with 8K chunks

The Qwen3-30B-A3B example uses **one 131072-token sequence** per
microbatch. It sets the model’s rotary position capacity to 131072 and the
batch limits to `max_sequence_length=131072` and `max_sequences=1`.
The built-in packed-text policy compares full projections with projections
evaluated on 8192 tokens at a time.

```python
from localmotion_client.text import text_build_candidates

candidates = text_build_candidates(
    microbatch_tokens=[131072],
    max_sequence_length=131072,
    max_sequences_per_microbatch=1,
    projection_chunks=[0, 8192],
)
```

`0` is the default and uses the full microbatch. With `8192`, each eligible
projection runs **16 times with the same weights**. Measure records the
complete task for each candidate so Plan can weigh the workspace savings
against the cost of the additional calls. Run
`python examples/advanced/qwen_build_policies.py chunking` to write `chunking/builds.lm`.
[Runnable Qwen example](../../../../examples/advanced/qwen_build_policies.py)

For a model with a large intermediate inside a decoder block, `partition` can add a checkpoint boundary at entry to a PyTorch module. Patterns match full module paths in the captured objective. Each matching call starts a new stage. With `base="auto"` the ordinary block boundaries are also kept. A new boundary can reduce one backward task's workspace and increase the activations that survive between tasks. Measure and Plan account for both effects.

```python
from localmotion_client.preparation import Policy

candidates = text_build_candidates(
    microbatch_tokens=[65536],
    max_sequence_length=65536,
    max_sequences_per_microbatch=1,
    projection_chunks=[8192],
    moe_chunks=[8192],
    partition=Policy(
        "localmotion/before_modules@1",
        {"patterns": ["*blocks.1.attn_hyper_connection"], "base": "auto"},
    ),
)
```

(how-chunk-regions-work)=
## Execution regions and chunks

A **checkpoint stage** is where Plan chooses a save or recompute form. Inside
a stage, an **execution region** is a contiguous group of operations in one
forward or backward task. A region can run whole or in slices. A **chunk**
is one slice along a tensor axis. A region that runs in slices is a
*chunked execution region*.

`ChunkRegions` combines two policies. Its `partition` policy sets execution
region boundaries. Its `chunking` policy receives a `StageInfo` for each
region and returns `AxisChunks` to select an axis and slice size, or
`None` to run that region whole. Plan schedules the parent task. Intermediate
values passed between regions count toward that task’s workspace.
[Packed-text chunk policy](../../../../packages/workloads/src/localmotion_workloads/policies/text/execution.py)

The packed-text policy enables `ChunkRegions(..., reuse_packed_views=True)`.
When a backward region already receives a packed gradient, Build can
recreate its slices there as views. For example, a region that multiplies
both the full gradient and its Q, K and V slices by different matrices can
receive just the full gradient. This avoids assembling and copying each
slice across the region boundary. Build checks that the source owns its
storage and that every use of the tensor and its views leads to a read-only
matrix product. It leaves mutations, opaque uses and task outputs alone.
Custom policies opt in because their input indices can change.

A chunk can read a contiguous, 16-byte-aligned input slice directly.
The executor keeps private copies for mutated inputs, incompatible layouts
and graphs that depend on absolute storage offsets. When a nested region
runs only once, it can return a fresh result directly if shape, strides,
storage size and aliases match the public output. An in-place update to an
unsliced accumulator without a replacement output allows the same reuse.

For multiple chunks, Build checks each output separately. It can pass a
slice of the final tensor to a compiled pointwise operation so the kernel
writes its result directly there. The slice must be contiguous and aligned,
and the output must own its storage. A single call can write two results
directly, return an input view and accumulate a gradient. Nested loops
can fill the parent slice directly if the inner result has the same layout
and no other region needs it. No policy option is required.

Dense matrix products can write directly into the result, including a
batched product or a projection reshaped back to the token layout. This
requires a matching output dtype and the same slice checks as above.

For operators with a writable overload, Build can also preserve returned
views of the same dense result. This covers split LoRA projections, where a
narrower feature view shares storage with the full projection. Other outputs
keep their usual assembly path. If one dense copy also writes a returned
view, the executor skips the redundant copy after checking both layouts.
Run Build, Measure and Plan again to use the new allocation order. Saved
executables keep their original behavior.

In the Qwen block, projection regions run once per 8K chunk. The attention
region runs once for the entire sequence.

| Operations in forward order | Execution for one 128K-token sequence |
| --- | --- |
| Input normalization and Q, K, V projections | Process 16 slices of 8192 token rows. Assemble the Q, K and V inputs for attention. |
| Causal attention | Run once for the full 131072-token sequence. Each token can attend to every earlier position, including positions in earlier projection chunks. |
| Attention output projection, residual and normalization | Process 16 slices of 8192 rows. Each slice writes its corresponding output rows. |
| Routed expert computation | The default grouped-GEMM provider consumes the full token extent. It routes each token to 8 of 128 experts. |

The full model declares 30.53 billion parameters (56.87 GiB of BF16 weights).
One block’s query projection has a `[4096, 2048]` BF16 weight (16 MiB).
For 131072 tokens, its `[131072, 4096]` output is **1 GiB**. An 8192-row
call produces **64 MiB** using the same 16 MiB weight. The next region still
needs the full query for attention. These sizes describe individual tensors.
Measure records peak workspace with all live tensors present.
[Qwen model dimensions](../../../../packages/workloads/src/localmotion_workloads/models/families/qwen/qwen3moe/config.py)

Expert computation has a separate `moe_chunks` setting. The Qwen example
uses the default full-size expert computation. For a supported expert
implementation, `ChunkRegions` can nest. For example, the policy can run
an expert region in 16384-token slices and its router projection in
8192-token slices inside each one.

For the FLA gated DeltaNet recurrence, `linear_attention_head_chunks=[0, 2]`
builds candidates with all Q/K heads together and with two Q/K heads per
call. Every group processes the complete packed sequence in forward and
backward, with its corresponding value heads. The setting is independent
of `projection_chunks` and `moe_chunks`. On Qwen4-35B-A3B, two Q/K heads
per group give eight calls of four value heads each.

## Backward through the same 128K sequence

Build differentiates the complete checkpoint stage first. It then applies
the chunk policy to the resulting backward graph. Follow the gradient
through the attention part of one Qwen block.

1. **Output projection.** After the expert and residual paths send their
   gradients back, the output projection processes 8192 token rows at a time.
   Its 16 slices fill the gradient of the attention output for all 131072
   positions.
2. **Causal attention.** One attention backward call reads the full output
   gradient, Q, K, V and the forward attention results. It produces
   full-sequence gradients for Q, K and V. For one head with uniform attention,
   a unit gradient on the final token’s output sends `1 / 131072` to the
   corresponding value component at every position, including the first.
3. **Q, K and V projections.** Backward follows each branch through its
   rotation or normalization where present, then through its projection in
   8192-row slices. The three branches contribute to the input gradient for
   the same token rows.

For the query projection `Y = X @ W.T`, each slice writes
`dX[rows] = dY[rows] @ W` to distinct input rows. Every slice used the same
`[4096, 2048]` weight, so its gradient **sums** the 16 contributions
`dY[rows].T @ X[rows]`. The optimizer receives one gradient for that weight.

The graph-pair policy determines how backward obtains its forward values.
With the default `cost-input` policy, Qwen’s `save` form retains attention
results. Its `recompute` form replays full-sequence attention to recover them.
The `cost-attention` policy also keeps the attention output and softmax
statistics in its `recompute` form. Each choice runs attention backward
once per block and microbatch.
[Graph-pair policies](stage-policies.md)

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
sliced outputs and additive reductions. The optional `destination` field
names an overload that takes the first result as a writable tensor before
the original arguments and returns the second result, if present. For
example, grouped RMSNorm writes the normalized features into the slice and
returns its inverse RMS. LocalMotion uses this contract after differentiation.

For a custom workload, register a factory returning the policy with kind
`"chunking"` and pass its name in `BuildCandidates.chunking`. The
[partitioning example](../../../examples/custom-partitioning.md#compare-partitions-in-a-training-run)
shows the registration hook.
[Frontend API](../../../reference/engine/frontend.rst) ·
[Axis propagation and bounded composition](../../../architecture/axis-chunking.md)
