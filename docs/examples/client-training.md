# Prepare data and run training examples

The [training client quickstart](../python/client-quickstart.md) and [demo collection](../../examples/demos/README.md) train on real text corpora using each model's own tokenizer. Prepare the tokenized files once on a machine with Hugging Face access, then keep them on the client—training itself needs only NumPy and `localmotion-client`.

## Prepare UltraChat

Shared by the `Qwen3.5-9B` (full-parameter) and `Qwen3.5-35B-A3B` (LoRA) fine-tuning examples. Run from the repository root in the server's training environment:

```bash
python -m tools.datasets.prepare_chat \
    --tokenizer Qwen/Qwen3.5-9B \
    --dataset HuggingFaceH4/ultrachat_200k \
    --files data/train_sft-00000-of-00003-a3ecf92756993583.parquet \
    --max-train-tokens 100000000 \
    --out data/ultrachat-qwen35
```

Pass a local checkpoint directory to `--tokenizer` if you already have the weights on disk. This renders conversations with the model's chat template, writes token files and assistant-only loss masks, and holds out the first million tokens for validation. Increase `--max-train-tokens` to include more of this shard.

If running the client on a separate machine, copy the directory over:

```bash
mkdir -p data
rsync -a training-host:/path/to/localmotion/data/ultrachat-qwen35 data/
```

How `ConversationBatches` behaves:
- Reads complete, variable-length conversations via memory maps (never splits or merges conversations; skips any above `max_sequence_length` or without assistant targets).
- Packs conversations up to `tokens_per_step` and `max_sequences`; each conversation keeps its own attention boundary.
- Averages cross-entropy loss across all assistant target tokens in the global batch (prompts and padding are excluded from the denominator).

## Fine-tune Inkling-2-Mini on text

Prepare FineWeb-Edu with the Inkling tokenizer (eight 8,192-token windows per 65,536-token update):

```bash
python -m tools.datasets.prepare_text \
    --tokenizer thinkingmachines/Inkling-2-Mini \
    --dataset HuggingFaceFW/fineweb-edu --files sample/10BT/000_00000.parquet \
    --val-tokens 0 --max-train-tokens 1200000 --out data/fineweb-inkling
```

With the service running and `LOCALMOTION_TOKEN` set, run the demo locally (`--url http://127.0.0.1:8000`) or remotely (`--host training-host`):

```bash
python -m examples.demos.inkling2_mini_lora --url http://127.0.0.1:8000
```

Pass `--checkpoint /absolute/server/path/to/Inkling-2-Mini` to load weights already on the server. The demo trains rank-32 LoRA within 30 GiB device / 160 GiB spill across 8K, 16K, and 32K microbatch candidates and downloads `plans.html` and `traces/runtime.html`. See [inkling2_mini_lora.py](../../examples/demos/inkling2_mini_lora.py).

## Prepare FineWeb-Edu for Qwen3.5

Prepare a token stream for the [32K](../../examples/demos/qwen35_35b_32k.py) and [128K](../../examples/demos/qwen35_35b_128k.py) Qwen3.5 LoRA demos.

```bash
python -m tools.datasets.prepare_text \
    --tokenizer Qwen/Qwen3.5-35B-A3B \
    --dataset HuggingFaceFW/fineweb-edu \
    --files 'sample/10BT/{:03d}_00000.parquet' \
    --max-train-tokens 100000000 \
    --out data/fineweb-qwen35
```

The first 5M tokens go to `val.bin` (`--val-tokens` overrides this).

## Eight-GPU data-parallel pretraining

### Run Qwen DP8 in separate allocations

Follow [Qwen3-30B-A3B pretraining on eight GPUs](qwen-pretraining.md) for the
FineWeb-Edu dataset, workload settings and all four phase scripts.

## Use your own token sequences

To submit token IDs directly without the corpus readers:

```python
from localmotion_client.text import text_batch

batch = text_batch(token_sequences)
result = training.step(batch, optim={"lr": 0.0003}).result()
```

- For SFT, pass `loss_masks=assistant_masks` (one boolean mask per original sequence). Only unmasked shifted targets enter the loss denominator; service padding is excluded.
- When splitting one update across multiple `forward_backward()` calls, build `text_batch(...)` once first, then slice the returned list so normalization stays global.
- For custom per-token weights, use `text_datum(tokens, weights=...)` or construct `Datum` records directly.

Next: [Training client](../python/client.md), [Models, optimizers and objectives](../python/catalog.md), or [Advanced usage](../python/advanced/README.md).
