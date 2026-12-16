# Prepare data and run training examples

The [client workflow](../python/client.md) and [demo collection](../../examples/client/README.md) train on real text corpora using each model's own tokenizer. Prepare the tokenized files once on a machine with Hugging Face access, then keep them on the client—training itself needs only NumPy and `localmotion-client`.

For images and video, follow [Train Qwen4 on images, video and text](qwen4-multimodal.md). The service renders messages for that example, so you can skip corpus tokenization.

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

The Qwen SFT demos read these files with `ConversationBatches`. For conversation limits, packing and loss masks, see [Prepare text for language models](../python/data.md#prepare-text-for-language-models).

## Fine-tune Inkling-2-Mini on text

Prepare FineWeb-Edu once with the Inkling tokenizer for both context lengths.

```bash
python -m tools.datasets.prepare_text \
    --tokenizer thinkingmachines/Inkling-2-Mini \
    --dataset HuggingFaceFW/fineweb-edu --files sample/10BT/000_00000.parquet \
    --val-tokens 0 --max-train-tokens 1200000 --out data/fineweb-inkling
```

All three examples train rank-32 LoRA adapters on the same 65,536 tokens per
update with 64 GiB of host spill. The two 8K examples differ only in their
device budget. Both let the planner choose 8K, 16K or 32K tokens per microbatch.

| Context | Sequences per update | Examples by device budget |
| --- | --- | --- |
| 8K | 8 × 8,192 | [8 GiB](../../examples/client/inkling2_mini_8gib.py) · [30 GiB](../../examples/client/inkling2_mini_lora.py) |
| 64K | 1 × 65,536 | [30 GiB](../../examples/client/inkling2_mini_64k.py) |

The 64K example keeps the sequence in one microbatch. The planner compares
replaying attention during backward (`cost-input`) with retaining the local
and global attention results in recomputed stages (`cost-attention`).
Run any example against a [training service](../python/client.md#start-the-service).

```bash
python -m examples.client.inkling2_mini_8gib --url http://127.0.0.1:8000
python -m examples.client.inkling2_mini_lora --url http://127.0.0.1:8000
python -m examples.client.inkling2_mini_64k --url http://127.0.0.1:8000
```

## Prepare FineWeb-Edu for Qwen3.5

Prepare a token stream for the [32K](../../examples/client/qwen35_35b_32k.py) and [128K](../../examples/client/qwen35_35b_128k.py) Qwen3.5 LoRA demos.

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

You can also submit token IDs and optional loss masks directly to the client.
[Text batches, masks and weights](../python/data.md#prepare-text-for-language-models)
