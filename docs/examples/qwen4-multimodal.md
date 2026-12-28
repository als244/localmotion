---
orphan: true
---

# Train Qwen4 on images, video and text

Use the [client example](../../examples/client/qwen4_multimodal.py) to train
rank-32 LoRA adapters on Qwen4-35B-A3B. The vision encoder and projector
stay frozen. The client sends ordered messages, and the service prepares
the inputs and updates the decoder adapters.

## Count decoder rows

**Microbatch size and sequence length count decoder rows after visual
encoding.** Each image or video segment contributes a sequence of projected
features. These take up space alongside text, timestamps and chat markers.
Count the answer too, then subtract one row per conversation for next-token
shifting.

The example budgets 24 GiB of device memory and 112 GiB of host spill per
worker. Each update packs one microbatch with these limits.

| Setting | Limit | What counts |
| --- | ---: | --- |
| `microbatch_tokens` and `token_capacity` | 8,192 | Total decoder rows across the update |
| `max_sequence_length` | 8,192 | Decoder rows in any one conversation |
| `visual_capacity` | 7,168 | Projected visual rows **within** the 8,192 rows |
| `max_images` | 32 | One slot per still or pair of sampled frames |
| `max_sequences` | 32 | Whole conversations packed together |

For each Qwen4 still or frame pair, divide the resized height and width
by 32 and multiply the results. A 640 × 416 still occupies 260 visual rows.
A 320 × 192 clip sampled to four frames occupies two slots and 120 visual
rows. Together they occupy 380 decoder rows. The surrounding text and
template consume additional rows.

For a fuller batch, 26 such photos and one such clip use 28 slots and
6,880 visual rows. That leaves 1,312 decoder rows for everything else.
We ran both arrangements below with the same saved plan, reusing two
photos and a short clip to check the shapes. The text and answers differed.

| Batch | Visual rows | Other decoder rows | Total | Supervised targets |
| --- | ---: | ---: | ---: | ---: |
| 26 short conversations | 6,880 | 983 | 7,863 | 128 |
| One long conversation | 6,880 | 1,312 | 8,192 | 553 |

The supervised targets are a subset of the total. Group short conversations
or use longer examples to fill the microbatch. The frozen tower still
computes on unused visual capacity. Reduce `VISUAL_ROWS` in the script
when most of your data is text. Changing these limits requires preparing
new plans.

## Start the service

[Install the training environment](../install.md#gpu-training) on the GPU host.
Use a local checkpoint containing the vision weights, `tokenizer-compat/tokenizer.json`
and `tokenizer-compat/chat_template.jinja`. Install FFmpeg and FFprobe
on that host for MP4 inputs. Follow the [authentication instructions](../python/client.md#start-the-service)
and start the service with the parent directory of `Qwen4-35B-A3B`.

```python
from localmotion.server import Server

Server(service_root="runs/service", model_root="/models").serve()
```

The example sets `config={"input_preset": "image_video_text"}` before
Build. Text-only plans omit the tower. The same media-enabled plans can
accept image-only questions and text-only conversations.

## Prepare one batch on the client

Save this as `data/qwen4-media/batch-0001.json` and put the referenced
files beside it. Edit the questions and answers to fit your files. Each
JSON file holds one update. This short example illustrates the format.

```json
[
  {
    "content": [
      "Look at this photo.", {"image": "flower.jpg"},
      "Now watch the clip.", {"video": "garden.mp4"},
      "Which flower appears in both?"
    ],
    "answer": "A dahlia."
  },
  {
    "content": [{"image": "building.jpg"}, "What kind of building is shown?"],
    "answer": "A pagoda."
  }
]
```

The script reads the files on the client and sends their bytes in place.
It wraps each `content` list in a user message and each `answer` in the
final assistant message. The service applies the checkpoint's native
template before packing. **Only the final assistant completion contributes
to loss**, including its generated delimiters. The example averages over
all supervised targets in the update. The question, media and
earlier turns supply context.

Keep the batch within the [media limits](../python/data.md#media-limits),
including 32 attachments, 16 MiB encoded and 8,388,608 decoded pixels.
The service checks the expanded lengths when it receives the batch. If it
doesn't fit, split the batch into smaller files or reduce the media resolution.
For user-defined targets, use [prepared inputs](../python/data.md#packed-images-and-text).

## Run the update

From the repository root, with `LOCALMOTION_TOKEN` set on the client, run

```bash
python -m examples.client.qwen4_multimodal \
    --url http://127.0.0.1:8000 --data data/qwen4-media --steps 1
```

Use `--host training-host` for SSH in place of `--url`. The script reads
`batch-*.json` files in filename order. For a short learning check on one
batch, use `--repeat-first-batch --steps 4`. The script prints the loss for each update and
writes `plans.html`, `traces/runtime.html`, `plans.lm`, the training settings
and update records under `runs/client/qwen4_multimodal/`.

In your own training loop, pass the [ordered message batch](../python/data.md#ordered-messages-with-images-and-video)
directly to `training.step(batch, optim={"lr": 1e-5})`. The call is the same
for a newly created run and one opened from saved multimodal plans.
