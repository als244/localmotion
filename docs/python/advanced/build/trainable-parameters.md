# Trainable parameters and LoRA

Choose trainable parameters on the model before Build. Build captures the
backward and optimizer work for that selection. Changing the selection, adapter
rank or adapter targets requires a new build and measure.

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
model's default modules. The adapter scale is `alpha / rank`, and `alpha`
defaults to `rank`. The supplied text implementations use zero adapter dropout.
See the [model catalog](../../catalog.md) for supported models.

## Pinned host parameters

`BuildOptions.mapped_parameters` selects parameters by their ordinary PyTorch names or glob patterns. The `"host"` placement reserves the bytes in the pinned host spill pool. CUDA kernels use the mapped device pointer directly. Include the table size in the Plan's spill budget. Qwen4 uses this placement by default for its frozen Engram table.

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
