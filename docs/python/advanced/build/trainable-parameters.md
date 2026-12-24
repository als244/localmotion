# Trainable parameters and LoRA

Choose trainable parameters on the model before Build. Build captures the
backward and optimizer work for that selection. Changing the selection, adapter
rank or adapter targets requires a new build and measure.

## Inspect a workload on CPU

The engine can inspect a workload before you choose a batch size, memory budget or parallel layout. It resolves the registered model, applies its adapters and trainability rules, and reads the shapes and dtypes from a PyTorch model on the meta device. This takes no GPU or storage for the weights.

```python
from localmotion import parameter_summary
from localmotion_client import Model, Objective, Optimizer, TrainingSetup

workload = TrainingSetup(
    model=Model.from_pretrained(
        "Qwen/Qwen3-30B-A3B", trainable=["blocks.46.*", "blocks.47.*"]
    ),
    objective=Objective("cross_entropy"),
    optimizer=Optimizer("adamw"),
)
summary = parameter_summary(workload)
print(summary)
selected = [p.name for p in summary.parameters if p.trainable]
assert sum(p.numel for p in summary.parameters if p.trainable) == summary.trainable_parameters
```

The printed tables show trainable and frozen tensors separately. A range such as `blocks.[46-47]` gives the exact blocks included. Each row shows the shape of one tensor and the number of elements across that row. Tied names refer to one parameter and count once. Buffers and optimizer state are excluded from parameter counts. Trainability reflects the workload's `requires_grad` flags. The loss determines which of those tensors actually receive a gradient on a step.

The header includes model compute precision, optimizer settings, and default per-update controls. A learning rate passed to `training.step(..., optim={"lr": ...})` applies to that update. The record exposes the resolved optimizer and its defaults, precision and groups.

Build also saves the grouped inventory for the **Parameter summary** section in
the plan and runtime HTML reports. You can inspect it offline after training.

A laptop using the lightweight client can send the same `TrainingSetup` to a service. The model definitions and pretrained checkpoint metadata live on the service. The client can also read a saved inventory with `ParameterSummary.from_dict(json.loads(...))`.

```python
from localmotion_client import ServiceClient

with ServiceClient("http://127.0.0.1:8000") as service:
    summary = service.parameter_summary(workload).result()
print(summary)
```

## Select parameters

A custom PyTorch model can set `requires_grad` when it constructs its
parameters. Leave `Model.trainable` unset to keep the model's choices. To set
them explicitly, pass registered parameter names or case-sensitive glob
patterns. Every pattern must match. Selecting either name of a tied parameter
makes that parameter trainable through both uses. An empty list freezes every
parameter.

## Reusing a block in a loop

One selection applies to every use of the same PyTorch parameter. For example,
in a three-iteration loop `x = cell(frozen_block(x))`, selecting
`trainable=["cell.weight"]` gives that weight one gradient and one set of
optimizer state. Each call to `cell` contributes to the gradient before
the optimizer updates the weight once per step.

If the input has no gradient, the first call to `frozen_block` runs forward
only. The later calls propagate an input gradient to the preceding `cell`
and use the ordinary save/recompute choices. Build derives this from each
call's path to the loss. Users only specify parameter names.

## Fine-tune the last two Qwen blocks

The supplied Qwen3-30B-A3B decoder has 48 blocks, numbered 0 through 47.
To fine-tune the last two from a local pretrained checkpoint, select their
parameters on the workload's `Model`.

```python
from localmotion_client import Model

model = Model.from_pretrained(
    "/models/Qwen3-30B-A3B",
    trainable=["blocks.46.*", "blocks.47.*"],
)
```

With AdamW, the 22 attention, MoE and normalization parameters in those two
blocks receive optimizer updates. The embeddings, earlier
blocks, final normalization and output head stay frozen. To train the output
head too, add `"lm_head.weight"` to the list.

## Train adapters

For models that support LoRA, `targets` selects **modules** to adapt. The model
installs the adapters before LocalMotion applies any explicit `trainable`
selection. Supplied text models train the added factors and freeze the base by
default.

```python
from localmotion_client import LoRA, Model

model = Model.from_pretrained(
    "/models/llama",
    lora=LoRA(rank=8, alpha=16, targets=["blocks.*.attn.wq", "blocks.*.attn.wv"]),
    trainable=["*.lora_*", "lm_head.weight"],
)
```

This Llama example updates the adapters **and** the head. Remove the
`trainable` argument for adapter-only training. Omit `targets` to use the
model's default modules, including shared MLPs. With explicit targets, add
`shared_experts=True` to also include the family's shared MLPs. The default
routed layout shares gate/up input factors and the down output factor
within each layer. The adapter scale is `alpha / rank`, and `alpha`
defaults to `rank`. The supplied text implementations use zero adapter dropout.
See the [model catalog](../../catalog.md) for supported models.
See [MoE LoRA and Tinker](moe-lora.md) for routed factor shapes, target selection and parameter counts by family.

## Pinned host parameters

`BuildOptions.mapped_parameters` selects parameters by their ordinary PyTorch names or glob patterns. The `"host"` placement reserves the bytes in the pinned host spill pool. Kernels read the parameter directly from pinned memory through its mapped pointer. Include the table size in the Plan's spill budget. Qwen4 selects this placement automatically when the Engram table is trainable. You can also request it for a frozen table to avoid file reads during training.

A single-rank worker can also train the table. With FP32 gradient accumulation and MLOps AdamW, `sparse_gradient_rows` sets the maximum number of distinct rows across all microbatches in one update. Repeated rows share a slot. Exceeding capacity raises an error. The parameter, its AdamW moments and any master weight each retain their own pinned storage.

```python
from localmotion_client import BuildCase, Model
from localmotion_client.preparation import BuildOptions

table = "*.ngram_embedding.weight"
model = Model.from_pretrained("/models/Qwen4-35B-A3B", trainable=(table,))
case = BuildCase(2048, build=BuildOptions(
    mapped_parameters={table: "host"},
    sparse_gradient_rows={table: 65_536},
))
```

## File-backed frozen embeddings

Use `"ssd"` for a frozen embedding when the table would take too much pinned
host memory. Qwen4 uses this placement by default for its frozen Engram table
with both BF16 and FP8 checkpoints. Other parameters and adapters can still
train. This example limits the cache to 65,536 rows per worker.

```python
from localmotion_client import BuildCase, LoRA, Model
from localmotion_client.preparation import BuildOptions

table = "*.ngram_embedding.weight"
model = Model.from_pretrained("/models/Qwen4-35B-A3B", lora=LoRA(rank=32))
case = BuildCase(2048, build=BuildOptions(
    ssd_cache_rows={table: 65_536},
))
```

For another compatible model, select file backing explicitly with
`BuildOptions(mapped_parameters={table: "ssd"})` using its parameter name.

Build accepts a contiguous, frozen 2D parameter used only for row lookups.
Supported consumers include `torch.nn.Embedding`, `index_select` on dimension
zero and the dense and scaled FP8 embedding operators used by Qwen4. A tied
output projection would need the full table, so Build rejects it. To update
the table itself, select [host placement](#pinned-host-parameters).

A workload can supply a CPU function and a row count bound through
`InputAdapter.row_lookups`. By default, `RowLookup` provides a hint and the
worker checks the device IDs at each lookup. Use `RowLookup(..., exact=True)`
only when the packed input and fixed model constants determine **every** row
ID in order, including duplicates, on every use of the table in that
microbatch. Qwen4's frozen Engram lookup satisfies this contract. The worker
can then use the verified CPU frame directly, without copying IDs back from
the GPU. A speculative read must match the frame digest and input binding.
If preparation fails, the worker uses the device IDs.

Plan budgets two windows in pinned spill. Each holds one microbatch per
worker, or up to two when the prepared schedules include multiple
microbatches per worker. Each slot holds the largest declared lookup across
the plans sharing the table. While the GPU reads one window, the worker
prepares the next from the selected task order or a queued batch. Forward
and backward can share a slot until the traversal moves to the next
window. Wider traversals may need to reload earlier rows. The first lookup
waits for any unfinished reads, and a slot becomes writable only after the
GPU finishes its last read.

Tables without a predictor use a single cache targeting 64 MiB. An explicit
`ssd_cache_rows` selects a single cache and disables lookahead. For a 128-feature BF16 row, the example
reserves 16 MiB of rows plus 512 KiB of slot indices and up to 63 bytes for
alignment in pinned spill. The full logical shape and parameter name stay
in the checkpoint and parameter summary. Use the same placement and capacity
for all plans sharing a table.

The worker collapses duplicate IDs
and uses parallel positional reads to fill missing rows directly in their
pinned slots. A GPU kernel reads the mapped indices and rows in place.
Only the lookup result needs device storage. The OS can reclaim file pages.
This path uses neither unified memory nor host-to-device copies of weights.

Requests larger than the cache run in windows. The worker remembers the
last window's IDs and slot order in ordinary CPU memory. When the next
window has exactly the same IDs in the same order, the worker can skip
sorting and file reads. To use this path for backward recomputation, size
the cache for all IDs in one lookup, including duplicates.

Keep the checkpoint files available and unchanged for the worker's lifetime.
For a matching safetensors layout, the worker opens read-only ranges without
reading the table at startup. Generated weights, conversions and archive
restores without direct ranges stream through bounded host chunks into a
private temporary file. In those cases allow one table's worth of additional
disk space per worker and put `TMPDIR` on a filesystem with enough space.
A full export streams all logical rows, including rows never accessed.

Measure uses a populated synthetic cache. The plan includes the gather
and the pinned cache allocation. Actual step times also include row-ID
synchronization and file reads, which depend on access locality, SSD speed
and the OS page cache. Compare runtime timings on representative inputs.

## What changes in the plan

- **Backward and optimizer work.** A frozen parameter has no parameter gradient
  or optimizer state to update. A fully frozen prefix runs forward only. Each
  stage passes its outputs to consumers and saves no activations for backward.
  A frozen layer after a trainable block can still need an input gradient.
  Wherever such a gradient is needed, Build captures the usual save and
  recompute forms. PyTorch AOTAutograd differentiates the required inputs,
  and Plan chooses among the forms the build policy allows. In the Qwen
  example, backward passes through the frozen output head and final
  normalization to reach block 47 and stops at the input of block 46.
  Selecting parameters in two nonadjacent blocks keeps backward through the
  blocks between them. Only the selected parameters receive optimizer state.
- **Memory and communication.** The forward pass still reads frozen weights.
  Their storage, fetches and any collectives required by their placement still
  contribute to the plan. Gradients and optimizer state follow the trainable
  parameters and their declared placements.
- **Comparing configurations.** Build and measure each trainability configuration
  on its own. Within a configuration, planning can compare the measured
  microbatch shapes, layouts and stage policies under different memory budgets.

The [Qwen LoRA training example](../../../../examples/client/qwen35_35b_lora.py)
shows the same model setting in a complete training script.
