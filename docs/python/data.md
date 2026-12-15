# Data, batches and model inputs

Training code submits a global batch of examples. Model and objective schemas
declare which fields each example supplies. LocalMotion chooses an admitted
plan that fits, packs examples into microbatches and delivers inputs to each
worker. A data loader can serve both single-worker and distributed runs.

## Input schemas and batch limits

A model component declares its inputs with an `InputSchema`. Each `TensorField` names a field, its dtype, its shape for **one example** and how it batches. The objective declares its own fields, such as labels or weights. A `Capacity` names a quantity and its units and tells LocalMotion how to measure it. Use `count` for examples, `sum` for total length along a field axis, or `max` for the largest such length. A scheduled capacity includes padding when checking a physical layout. [Input schema reference](../reference/client/extensions.rst)

For example, an image classifier can declare fixed-shape grayscale images and count images per update. An objective for this model can declare a scalar class label. These are the records that the installed model and objective supply as their respective `inputs`.

```python
from localmotion_client.extensions import Capacity, InputSchema, TensorField

image_inputs = InputSchema(
    fields=[TensorField(("pixels",), "float32", (1, 2, 2))],
    capacities=[Capacity("max_examples", "examples", "count", scheduled=True)],
)
label_inputs = InputSchema(fields=[TensorField(("class_id",), "int64", minimum=0)])
```

The application sets the global limit using the capacity name from that schema. Build takes candidate microbatch sizes in the units of the installed batching preset. For fixed-shape stacked inputs these sizes count examples per input partition.

```python
from localmotion_client import BatchConfig, BuildCandidates, Datum

batch_limits = BatchConfig(limits={"max_examples": 64})
candidates = BuildCandidates(microbatch_sizes=[8, 16])
example = Datum(
    inputs={"pixels": [[[0.0, 1.0], [1.0, 0.0]]]},
    loss_inputs={"class_id": 1},
)
```

Pass `candidates` to `build_training`, supply `batch_limits` as `global_batch` to `plan_training`, and pass a list of examples to `training.step`. The standard stacked preset handles fixed-size independent tensors. For variable-length or grouped examples, the component can declare symbolic dimensions, grouping rules, physical buffers and an input adapter. The adapter maps packed fields into the tensors the model receives. [Runnable custom component](../../examples/extensions/custom_training) · [Writing extensions](advanced/writing-extensions.md) · [Input adapters](advanced/components.md#input-adapters)

## Prepare text for language models

Tokenize the corpus with the model’s tokenizer. The Qwen pretraining example prepares FineWeb-Edu into token files ahead of training. The chat example also applies the model’s chat template and stores a mask identifying supervised tokens. Build and Measure can use representative inputs before the training corpus is ready. [Prepare FineWeb-Edu](../examples/qwen-pretraining.md#prepare-fineweb-edu) · [Prepare UltraChat](../examples/client-training.md#prepare-ultrachat)

The text workload declares `token_capacity` for tokens across the global batch, `max_sequence_length` for one sequence, and `max_sequences` for the number of sequences. Build specifies token positions per microbatch and sets `max_sequence_length` and `max_sequences` per physical microbatch. Plan sets total tokens per update and can also cap total sequences. Packing preserves sequence boundaries.

- **`text_datum`** takes one tokenized sequence and creates one next-token example. Inputs use all but the last token and targets use all but the first. A supplied loss mask or weights follow the targets.
- **`text_batch`** takes tokenized sequences and optional masks. It weights each supervised target by the reciprocal of the number of supervised targets in the entire batch. This gives a global token mean with the supplied summed cross-entropy objective. For SFT, pass `loss_masks=assistant_masks` with one boolean mask per original sequence. For custom token weights, use `text_datum(tokens, weights=...)`. For gradient accumulation, form and normalize the whole update first, then submit slices.

```python
from localmotion_client.text import text_batch

batch = text_batch([[10, 20, 30], [40, 50]])
result = training.step(batch, optim={"lr": 1e-5}).result()
```

The example loaders yield lists of `Datum` records. `DocumentBatches(directory, training=training)` uses the corpus’s end-of-document token to preserve natural sequence lengths. Each document’s end token is a target. Batches respect the saved plan’s `token_capacity` and `max_sequences`. The loader checks each batch with `training.validate_batch`. When whole sequences cannot fit the prepared buffers, it carries the remaining sequences into the next update and normalizes the accepted batch.

Set `force_sequence_length=4096` for 4096 next-token positions per example. The loader reads 4097 tokens and advances by 4096, so adjacent windows share one boundary token. A window can include several documents with attention across their boundaries. The final incomplete window is discarded. The default `splice` policy can read a prepacked token stream without document metadata in this mode. [Qwen execution loop](../../examples/pipeline/qwen30b/execute.py)

Use `long_document_policy` for documents exceeding the workload’s `max_sequence_length`. The policy is applied before examples are formed.

| Policy | Result |
| --- | --- |
| `"splice"` (default) | Keep every document. With natural lengths, split long documents into adjacent pieces that share a boundary token. With fixed lengths, consume the full token stream in order. |
| `"truncate"` | Keep the first `max_sequence_length` next-token positions of an overlong document. |
| `"drop"` | Skip the entire overlong document. |

Truncating or dropping documents requires end-of-document tokens. When a fixed window bridges a discarded span, its loss mask excludes the artificial next-token transition at that join.

`TokenBatches` reads fixed contiguous windows when an application wants a fixed sequence count per update.

`ConversationBatches(directory, training=training)` takes its token and sequence limits from the run. It skips overlong conversations and conversations without supervised targets. If the packer cannot place the full batch, the loader carries a suffix of whole conversations into the next update. The loss averages over the supervised targets actually submitted. Offline tools can also group conversations by explicit limits. [Example loaders](../../examples/data/text.py) · [Text helper reference](../reference/client/data.rst)

For example, two four-token microbatches can each hold a three-token conversation. A following two-token conversation starts the next batch because each microbatch has only one position left. A direct call to `training.step(batch)` checks the entire batch you supplied and reports a packing error if it cannot find a placement.

## Packed images and text

For a checkpoint with a supported vision encoder, set `input_preset` to
`"image_text"` when creating the workload. This option freezes the BF16
vision encoder and projector. The decoder uses the usual trainable parameter
selection. Text remains the default and skips the tower entirely.

```python
from localmotion_client import (
    BatchConfig, LoRA, Model, Objective, Optimizer, TrainingSetup,
)
from localmotion_client.vision import image_text_batch, image_text_build_candidates

setup = TrainingSetup(
    model=Model.from_pretrained(
        checkpoint,
        config={"input_preset": "image_text"},
        lora=LoRA(rank=8, alpha=8),
    ),
    objective=Objective("cross_entropy"),
    optimizer=Optimizer("adamw"),
    operations={"step": ["metrics"]},
)
candidates = image_text_build_candidates(
    microbatch_tokens=[128],
    max_sequences_per_microbatch=3,
    max_sequence_length=128,
    visual_capacity=80,
    max_images=3,
)
global_batch = BatchConfig(limits={
    "token_capacity": 128, "max_sequence_length": 128, "max_sequences": 3,
    "visual_capacity": 80, "max_images": 3,
})
```

Build uses limits per microbatch on each input partition. Plan uses limits
for the whole update. `token_capacity` and `max_sequence_length` count decoder
rows **after** image expansion and next-token shifting. `visual_capacity`
counts projected image rows, which also consume decoder capacity.
`max_images` bounds the number of images. A document and all its images must
fit together. For example, one 256 × 256 Qwen image needs 64 visual rows.
A sequence of 9 IDs containing one placeholder expands to 72 IDs and occupies
71 decoder rows after shifting.

After creating `training` through the service or from a saved plan, supply
one token sequence and one ordered list of RGB images per document.
Apply the checkpoint's chat template and resizing rules first. Preserve any
image delimiters and keep **one** placeholder ID per image. The helper
expands each placeholder. Follow the last image with at least one text or
delimiter token. A text document takes an empty image list.

```python
batch = image_text_batch(
    training.get_config(),
    sequences=[image_prompt_ids, text_prompt_ids],
    images=[[rgb], []],
    loss_masks=[image_target_mask, text_target_mask],
)
result = training.step(batch, optim={"lr": 3e-4}).result()
print(result.loss)
```

Use CPU `uint8` arrays in height, width, RGB order. Qwen3.5 and Qwen4
require both dimensions to be multiples of 32. Inkling-2-Mini pads partial
40 × 40 tiles and preserves the valid extent. Pass masks aligned with the
original token IDs. The helper excludes image placeholders from the targets.
The cross-entropy mean covers supervised targets across the update, including
when workers receive different numbers of images. For accumulation, call
`image_text_batch` once for the entire update, then split the returned list
across `forward_backward` calls. Their contributions add directly. Keep the
default `grad_scale=1` on `optim_step`.

This first version runs the frozen tower inside each image-enabled
microbatch. Unused capacity forms a separate attention segment and still
costs compute, even in an all-text batch. Choose limits close to the workload.
The helper accepts prepared images. It does not fetch URLs or decode files.

## From a global batch to each worker

1. The client snapshots the submitted examples. Their model and loss fields must satisfy the declared shapes, dtypes, value bounds and global batch limits.
2. LocalMotion considers the admitted schedules in predicted-time order and picks one that fits the complete examples or required groups. `training.validate_batch(batch).result()` reports the capacities and chosen candidate before execution. For model-defined grouping, it checks values and limits locally and the service completes grouping and packing.
3. The selected schedule and input placement determine the microbatches each rank receives. In a single-worker run all inputs go to the same GPU. Standard DP8 splits examples across eight input partitions. The supplied EP8 declaration also gives each rank an input partition. Expert placement determines where routed activations travel during computation. Cooperating ranks in a custom input partition can share or shard fields as their placement specifies.
4. The objective determines the loss and its normalization. Packing preserves each example’s targets, masks and weights through routing and padding. The returned step record reports the update’s loss and any metrics declared by the objective.
