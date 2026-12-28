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

The text workload declares `token_capacity` for tokens across the global batch, `max_sequence_length` for one sequence, and `max_sequences` for the number of sequences. Build specifies token positions and sequence limits per logical microbatch. Plan sets total tokens per update and can also cap total sequences. Packing preserves sequence boundaries.

For many short records, pass `typical={"sequence_length": 256}` to `BatchConfig`. With separate Build and Measure calls, use `BuildCandidates.typical`. The preset reserves enough slots for the typical length when the sequence limits allow. For instance, 8,192 positions at 256 positions per sequence require 32 slots. Inspect `describe_training(...).result().summary()` for slot limits and estimated fill. Explicit microbatch sizes and slot counts take precedence.

With [context parallelism](advanced/build/context-parallelism.md), several
workers share one packed microbatch. Submit whole sequences. Their lengths
define attention boundaries. The optional `loss_masks` select supervised
tokens and leave attention context intact.

- **`text_datum`** takes one tokenized sequence and creates one next-token example. Inputs use all but the last token and targets use all but the first. A supplied loss mask or weights follow the targets.
- **`text_batch`** takes tokenized sequences and optional masks. It weights each supervised target by the reciprocal of the number of supervised targets in the entire batch. This gives a global token mean with the supplied summed cross-entropy objective. For SFT, pass `loss_masks=assistant_masks` with one boolean mask per original sequence. For custom token weights, use `text_datum(tokens, weights=...)`. For gradient accumulation, form and normalize the whole update first, then submit slices.

```python
from localmotion_client.text import text_batch

batch = text_batch([[10, 20, 30], [40, 50]])
result = training.step(batch, optim={"lr": 1e-5}).result()
```

Use `pack_text_batches` to stream token sequences from memory or a dataset. It checks the training plan and carries whole sequences into later updates when a buffer fills. Each batch has its own mean loss. To batch offline, supply `token_capacity` and optional sequence limits in place of `training`. Only a training client can check the physical buffers.

```python
from localmotion_client.text import pack_text_batches

for batch in pack_text_batches(sequences, loss_masks=assistant_masks, training=training):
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

With [context parallelism](advanced/build/context-parallelism.md#images-and-video),
pass the layout to `image_text_build_candidates(parallelism=[...], ...)`.
The limits above cover one whole pack per context group. Each worker encodes
the complete images and video frame pairs in that pack. Each decoder row,
including a visual row, belongs to one worker. An image can span a worker
boundary. Keep the same examples and loss masks when changing the group size.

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
require both dimensions to be multiples of 32. GLM-5.3-Flash requires
multiples of 28, including bottom and right padding. Inkling-2-Mini pads partial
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
For encoded files, use the message interface below.

## Ordered messages with images and video

Use `message_batch` to combine text, images and short video clips in the
order they appear in a conversation. Choose the input preset for your
model before Build.

| Preset | Workloads | Accepted user content |
| --- | --- | --- |
| `image_text` | Qwen3.5 dense and MoE, Qwen4, GLM-5.3-Flash, Inkling-2-Mini | Text and JPEG or PNG images |
| `image_video_text` | Qwen3.5 dense and MoE, Qwen4, GLM-5.3-Flash | Text, images and short MP4 clips |

**Microbatch size and sequence length both count decoder rows after
visual encoding and next-token shifting.** The [Qwen4 example](../examples/qwen4-multimodal.md)
shows how to fit text, images and video into an 8K update.

Both service-created and saved-plan training clients accept `message_batch`.
It reads attachments on the caller's machine. A laptop needs the client
package and the files. The service needs a local checkpoint with
`tokenizer.json` and `chat_template.jinja`, including the `tokenizer-compat`
subdirectory for Qwen4. Preparation pins their contents. Install the workloads
training dependencies on the service. GLM processing requires a Transformers
version with the GLM5-Next PIL image processor. For video, both FFmpeg and
FFprobe need a working decoder for the clip's codec. Verify it with a short
sample on the service host. No caller path, URL, tokenizer code or Python
object is sent to the workers.

Set `config={"input_preset": "image_video_text"}` before Build for the
following example. Increase **both** the microbatch and global batch limits
from the small image example above. A 256 × 256 Qwen still and a 320 × 192
clip sampled to four frames use `64 + 2 × 60 = 184` visual rows and three
`max_images` slots. For these files, try `visual_capacity=192` and
`microbatch_tokens=[512]`. Set `max_sequence_length` and `token_capacity`
to 512 to allow for the role markers, timestamps, text and answer.

```python
from localmotion_client.messages import Image, Video, message_batch

batch = message_batch([[
    {"role": "user", "content": [
        "Look at this photograph.", Image.from_file("flower.jpg"),
        "Now watch this clip.", Video.from_file("garden.mp4"),
        "Which flower appears in both?",
    ]},
    {"role": "assistant", "content": "A dahlia."},
]])
result = training.step(batch, optim={"lr": 3e-4}).result()
```

Use `Image(encoded_bytes)` or `Video(encoded_bytes)` for in-memory data.
Each conversation may start with a text system message, followed by
alternating user and assistant turns. Put attachments in user turns.
Parts keep their order. The service applies the pinned template after upload,
before packing. It renders a generation prompt and the completed conversation.
It requests disabled thinking where supported. GLM-5.3-Flash uses its native
reasoning prompt and closes the empty thinking span before the answer.
The **final assistant completion**, including the
model's generated response delimiters, supplies the targets. Earlier turns,
media positions and the generation prompt provide context. Use the same
format for scoring with `forward`. Supply an answer for all three operations.

`validate_batch` checks message structure locally and reports
`packing_checked=False`. The service decodes and validates the entire batch
before admitting it. Each request normalizes over all supervised targets
in that request. For other target masks or a mean spanning multiple
`forward_backward` calls, use the prepared API described above. In the
video preset, supply one `[2, H, W, 3]` frame pair per timestamp, interleaved
with `[H, W, 3]` stills. Each pair counts once toward `max_images`.

- Qwen places a timestamp before each video placeholder.
- GLM-5.3-Flash wraps the clip in video delimiters. Inside them, place each
  pair between image delimiters with one `<|image|>` placeholder, then append
  its timestamp, for example `0.0 seconds`. The decoder uses the same ID for
  stills and frame pairs. The prepared helper distinguishes them by array rank.
  A 336 × 196 frame pair contributes `12 × 7 = 84` decoder rows.

Use `message_batch` to let the service handle these differences.

### Media limits

- A request may carry up to 128 conversations, 16 MiB including inline
  metadata and 32 attachments. Limit each conversation to 128 parts and
  64 KiB of metadata, and all text to 256 KiB per request.
- The workload budgets 8,388,608 pixels across the batch, charging the larger
  of original and resized pixels for each attachment. It rejects animated
  images and oversize requests. Reserve room for an additional 768 MiB of
  processor workspace and the bounded upload in the service staging budget.
- Video accepts constant-rate H.264, HEVC or MPEG-4 Part 2 tracks up to
  16 seconds, 120 fps and 2,097,152 pixels per frame. Use upright frames.
  Qwen samples uniformly at two frames per second, taking at least four
  frames when available. GLM-5.3-Flash uses its two-frame-per-second
  sampling schedule and timestamps the first frame in each pair. Supply at
  least half a second of video for GLM. Both require at least two source
  frames and repeat the last sample to complete an odd pair.
  Audio tracks are ignored. Explicit `Audio` attachments require
  a workload with an audio encoder.
- Media processing uses the CPU once per submission. The usual packing,
  placement and worker input paths then handle the prepared tensors.
  For repeated examples, the prepared API avoids repeated decoding.

## From a global batch to each worker

1. The client snapshots the submitted examples. Their model and loss fields must satisfy the declared shapes, dtypes, value bounds and global batch limits.
2. LocalMotion considers the admitted schedules in predicted-time order and picks one that fits the complete examples or required groups. `training.validate_batch(batch).result()` reports the capacities and chosen candidate before execution. For model-defined grouping, it checks values and limits locally and the service completes grouping and packing.
3. The selected schedule and input placement determine the microbatches each rank receives. In a single-worker run all inputs go to the same GPU. Standard DP8 splits examples across eight input partitions. The supplied EP8 declaration also gives each rank an input partition. Expert placement determines where routed activations travel during computation. Cooperating ranks in a custom input partition can share or shard fields as their placement specifies.
4. The objective determines the loss and its normalization. Packing preserves each example’s targets, masks and weights through routing and padding. The returned step record reports the update’s loss and any metrics declared by the objective.
