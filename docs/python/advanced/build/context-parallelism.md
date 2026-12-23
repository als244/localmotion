# Context parallelism

Context parallelism (CP) lets several GPUs train on one long document or a
pack of shorter documents. Enable it when choosing a **Build** layout. Submit
complete examples to `training.step` as usual. LocalMotion handles splitting
the rows and joining the results.

This feature is experimental. Use [packed text](../../data.md) with
`llama3`, `olmoe`, `qwen3`, `qwen3moe`, `qwen35`, `qwen35moe`, `qwen4moe`,
`inkling2_mini`, `glm53` or `glm53_flash`. Models with a frozen vision
encoder can also use [images and video](#images-and-video).

The [Qwen3.6 full fine-tuning example](../../../../examples/pipeline/qwen36_35b/settings.py)
uses `QWEN_VARIANT=cp8-1m` to train on one 1,048,576-row sequence across
eight workers. Each owns 131,072 rows. This systems test increases the
position capacity and keeps the original rotary frequencies. Context
parallelism alone does not extend a checkpoint's trained context length.

The [Qwen4 decoder example](../../../../examples/pipeline/qwen4/README.md#one-1m-sequence-with-context-parallelism)
uses the same batch geometry and the checkpoint's native position capacity.
It keeps the sparse indexers and file-backed Engram table frozen and trains
the other decoder parameters. Both examples accept a service node ID via
`--nodes` during Measure and Execute.

## Choose a layout

Start with a [data or expert parallel layout](parallelism.md) for the total
number of workers, then wrap it with `context_parallel(base, size=...)`.
The wrapper forms groups of consecutive ranks inside each replica. It keeps
the base layout's parameter names, storage, optimizer shards and expert groups.

This example compares two layouts for full fine-tuning of Qwen3.5-35B-A3B.
Both use eight workers and four-way CP. Each group handles one logical
microbatch of up to 131,072 decoder rows.

```python
from localmotion_client.parallelism import (
    context_parallel, data_parallel, expert_parallel,
)
from localmotion_client.text import text_build_candidates

dp = data_parallel(8)
ep = expert_parallel(8, experts=[
    "blocks.*.moe.experts.gate_up_weight",
    "blocks.*.moe.experts.down_weight",
])
cp4 = context_parallel(dp, size=4)
ep8_cp4 = context_parallel(ep, size=4)
assert cp4.group("context").groups == ((0, 1, 2, 3), (4, 5, 6, 7))

candidates = text_build_candidates(
    microbatch_tokens=[131072],
    max_sequence_length=131072,
    max_sequences_per_microbatch=8,
    parallelism=[cp4, ep8_cp4],
)
```

In the first layout, each worker computes with the full expert banks. In the
second, all eight workers share the experts. The two CP groups process
independent packs, even though the EP group spans both. For adapter training
use the [expert selectors for LoRA](moe-lora.md). For dense models, use the
data layout alone.

## Size the batch

**`microbatch_tokens` counts the entire pack for one CP group.**
`BuildCandidates.microbatch_sizes` uses the same unit for packed text.
`max_sequence_length` limits a single document, and
`max_sequences_per_microbatch` counts documents in the pack. Device and
host memory budgets still apply per worker.

Divide `microbatch_tokens` by the CP size to get the tokens each GPU
processes in one full microbatch. Each group takes a different pack.
For example, eight 131,072-token packs on eight GPUs give 1,048,576 tokens
per update. Every GPU processes 131,072 tokens per update in all four layouts.

| CP size | CP groups | Tokens/GPU per microbatch | Microbatches/GPU per update |
| ---: | ---: | ---: | ---: |
| 1 | 8 | 131,072 | 1 |
| 2 | 4 | 65,536 | 2 |
| 4 | 2 | 32,768 | 4 |
| 8 | 1 | 16,384 | 8 |

The [Qwen4 128K example](../../../../examples/pipeline/qwen4/README.md#eight-128k-sequences-per-update)
builds all four layouts and reuses their measurements to plan two GPU budgets.

**Build sets the pack size. [Plan chooses the traversal](../planning.md#memory-and-scheduling).**
For four-way CP above, each GPU processes four microbatches per update.
Plan compares three ways to schedule them, expressed as **passes × breadth**.
It can run 1 × 4, 2 × 2 or 4 × 1. Breadth is the number of microbatches a
stage handles in one pass. A wider pass lets a stage reuse its weights
across more microbatches and can keep more activations live. Each GPU still
processes 32,768 tokens per microbatch.

To keep the token count per GPU fixed as you change CP size, multiply the
desired tokens per GPU per microbatch by the CP size when setting
`microbatch_tokens`. For example, 131,072 tokens **per GPU** at four-way CP
requires a 524,288-token pack. Allow at least four documents per pack if
each has 131,072 tokens. Each GPU then processes one microbatch per update
and each document keeps its own attention boundaries.

Keep `global_batch` in units of the whole update. With the
[training client](../../client.md), pass the candidates when creating the run.
The following assumes a connected `service`, access to the checkpoint and
eight available GPUs. Adjust the per-worker budgets to your deployment.

```python
from localmotion_client import BatchConfig, Memory, Model, Objective, Optimizer

global_batch = BatchConfig(limits={
    "token_capacity": 1048576,
    "max_sequence_length": 131072,
    "max_sequences": 64,
})
training = service.create_training_client(
    model=Model.from_pretrained("Qwen/Qwen3.5-35B-A3B"),
    objective=Objective("cross_entropy"),
    optimizer=Optimizer("adamw"),
    build_candidates=candidates,
    global_batch=global_batch,
    memory=Memory(device_gib=75, spill_gib=112),
).result()
```

For the [separate phases](../../phases.md), pass the same `candidates` to
`build_training(..., build_candidates=candidates)`. Measure the layouts on
the target workers, then supply `global_batch` to `plan_training`. Plan can
compare CP sizes present in the measurements. Adding an unmeasured size
requires Build and Measure for that layout. A saved plan fixes the group
layout for its execution.

## Submit variable-length documents

Pass a list of token sequences in the original order. For next-token training,
a sequence with 131,073 token IDs contributes 131,072 model rows. Create the
batch once for the whole update. For example, `sequences` can contain eight
such documents or a mixture of shorter ones that fit the prepared packs.

```python
from localmotion_client.text import text_batch

batch = text_batch(sequences)
training.validate_batch(batch).result()
result = training.step(batch, optim={"lr": 1e-5}).result()
print(result.loss)
```

Document lengths determine attention boundaries, rotary positions and
recurrent resets. LocalMotion derives them from the submitted examples.
You do not supply an attention mask or split documents at GPU boundaries.
Individual lengths can be uneven. For example, a pack of 12 rows with two
documents of lengths 7 and 5 can span two ranks as follows.

| Rank | Rows in the pack | Document positions |
| --- | --- | --- |
| 0 | 0–5 | A positions 0–5 |
| 1 | 6–11 | A position 6, then B positions 0–4 |

The first row on rank 1 can use the earlier rows of A. The next row starts B
with its own history. Each document must fit one logical pack. When requesting
target log probabilities, the client receives them in the original example
order without padding.

**Loss masks select supervision.** By default, `text_batch` trains on every
next-token target. To train only on a reply, use `text_batch(sequences,
loss_masks=reply_masks)` with one boolean per original token. Prompt tokens
still provide context. With cross-entropy, every supervised target counts
once toward the global mean, even if a rank has no targets of its own.
A batch needs at least one supervised target. The optional MoE balance
objective combines routing statistics over the logical pack.

## Images and video

Choose `input_preset="image_text"` on Qwen3.5 dense or MoE, Qwen4,
Inkling-2-Mini or GLM-5.3-Flash. Use `"image_video_text"` for images and
short clips on Qwen and GLM-5.3-Flash. [Submit complete messages](../../data.md#ordered-messages-with-images-and-video)
or use [prepared RGB inputs](../../data.md#packed-images-and-text) as usual.

Pass your CP layout to `image_text_build_candidates`. For example, to
distribute one 32,768-row pack across two GPUs, use the following candidates
with an image-enabled workload and matching global batch limits.

```python
from localmotion_client import BatchConfig
from localmotion_client.parallelism import context_parallel, data_parallel
from localmotion_client.vision import image_text_build_candidates

candidates = image_text_build_candidates(
    parallelism=[context_parallel(data_parallel(2), size=2)],
    microbatch_tokens=[32768],
    max_sequence_length=32768,
    max_sequences_per_microbatch=8,
    visual_capacity=1024,
    max_images=8,
)
global_batch = BatchConfig(limits={
    "token_capacity": 32768, "max_sequence_length": 32768, "max_sequences": 8,
    "visual_capacity": 1024, "max_images": 8,
})
```

Count rows **after visual expansion and next-token shifting**. The 1,024
visual rows here are included in the 32,768 decoder rows. Each worker owns
16,384 consecutive decoder rows. If a 1,024-row image starts at row 15,872
(counting from zero), each worker processes 512 of its rows in the decoder.
Each projected row enters the decoder once. Document positions continue
across the cut, and the loss excludes visual placeholder targets.

Each worker runs the frozen encoder and projector on the complete grids for
its group. Include the whole vision workspace in each worker's budget.
Increasing CP size divides decoder rows but leaves the per-worker vision
work unchanged. For media-heavy packs, compare smaller visual capacities
or more independent groups. The tower remains frozen when the decoder is
fine-tuned.

## How the work is split

Each worker owns consecutive rows through projections, the residual stream
and the loss. For full attention, workers exchange projected queries, keys
and values so each computes a subset of query heads over **all** rows.
Each worker sees the same causal document lengths. This balances attention
across workers without reordering tokens. An inverse exchange restores the
original row layout. Backward combines gradient contributions for shared KV
heads.

For example, Qwen3.5-35B-A3B has 10 full-attention layers and 30 Gated
DeltaNet layers. At CP8 each rank handles two of the 16 query heads, with
four ranks sharing each of the two KV heads. In DeltaNet, each rank processes
two key heads and four value heads over the full pack. The causal convolution
and recurrence both preserve history across rank boundaries.

### Other sequence operators

| Operator | What crosses a rank boundary |
| --- | --- |
| Inkling local relative attention | When a window fits a shard, the fused path sends only the previous window of keys and values. A 1,024-token window includes the query token, leaving up to 1,023 earlier rows. Global attention and shards shorter than the required history use head exchange. |
| Qwen4 sparse attention | Each worker selects blocks for its own queries using index keys in document order. It gathers the KV heads and returns KV gradients to their owners. |
| Qwen4 Engram and Inkling convolutions | Workers use the preceding token IDs or feature rows needed by each filter. Document starts reset the history. |
| GLM-5.3 and GLM-5.3-Flash sparse attention | Workers share index keys and the latent KV bank. Selection uses global row indices and each worker computes only its local queries. GLM-5.3 shares selections across layers according to the model configuration. GLM-5.3-Flash pools keys across rank cuts. |
| GLM-5.3-Flash Kimi Delta Attention | For long shards with 128-wide heads, each worker computes all heads on local rows. Workers exchange the preceding convolution taps and compact recurrent state transitions. Short shards and other head widths use head exchange. |

In sparse layers the selected index tensor scales with local query count.
The gathered key bank still scales with the whole microbatch. Later query
rows in a long document can have more candidate keys to score, so equal
row counts need not yield equal work.

Changing the context group size can change the kernel and the order of
floating-point operations. In particular, long GLM-5.3-Flash shards exchange
recurrent states and can use a different Kimi Delta Attention kernel from
a single worker. Small changes in scores can change which blocks or experts
are selected. Compare per-token outputs and gradients as well as the mean
loss when validating a layout.

## Build and Measure

The built-in decoder recipes allow Build to [reuse a capture](../components.md#reusing-a-capture-across-ranks)
when ranks differ only in the values of their runtime inputs and ownership
of their local slices. Each rank keeps its own examples, including document
offsets and token history. Measure runs on the requested workers because
different parts of one sequence can take different amounts of time.

## Choosing a CP size

- Use `size=1` for the original layout. Larger sizes must divide both
  `ranks_per_replica` and the logical microbatch capacity. Leave input fields
  and output placement to the workload.
- For grouped-query attention, the CP size must divide the query head
  count. The KV head count must divide the CP size or be divisible by it.
  For DeltaNet and Kimi Delta Attention, the CP size must also divide each
  recurrent head count. GLM latent attention keeps all query heads local.
- CP adds communication and can replicate KV heads. Short documents may
  run faster with independent batches. Compare feasible layouts at fixed
  global batch and memory budgets. Keep each group on a fast interconnect
  when possible. See [rank placement](rank-placement.md).
- [Axis chunking](chunking.md) can reduce temporary memory within a task.
  It does not change how many workers share a document.

[Parallelism API](../../../reference/client/parallelism.rst) ·
[Batch and text helpers](../../../reference/client/data.rst)
