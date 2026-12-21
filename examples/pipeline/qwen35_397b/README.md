# Qwen3.5-397B-A17B full fine-tuning

Compare flat DP32 and four eight-GPU expert groups for the same 2M-token
update. Plan on CPU at two device budgets, then run each schedule on four
eight-GPU nodes. You can stop after Plan to compare predictions without
preparing a dataset or training the model.

## Workload

Load the BF16 checkpoint and train all text decoder parameters with token
cross-entropy. This includes routing projections, embeddings and the output head.
The model uses BF16 gradients, BF16 master weights and BF16 AdamW moments.
Stochastic rounding applies to the master and moment updates. Model parameters
that require FP32, such as DeltaNet's `A_log` and `dt_bias`, retain it.

An update has 256 sequences of 8,192 tokens, or 2,097,152 tokens in total.
Each of 32 ranks processes 65,536 tokens. Build compares these four shapes
with `cost-input` retention for each layout.

| Tokens per microbatch per rank | Sequences | Microbatches per update per rank |
| ---: | ---: | ---: |
| 8,192 | 1 | 8 |
| 16,384 | 2 | 4 |
| 32,768 | 4 | 2 |
| 65,536 | 8 | 1 |

Both layouts shard stored weights, gradients and optimizer state. With DP32,
all 32 ranks store a shard of each parameter. With expert parallelism, use
consecutive ranks for each eight-GPU node. Within a node each rank computes
with 64 of the 512 experts in each block. Only ranks with the same local
index across nodes shard that slice. For example, ranks 0, 8, 16 and 24
share the first slice. Non-expert parameters use the same 32-way storage
as DP32. See the [layout declarations](../_qwen_moe.py) and the
[workload settings](settings.py).

## Preparation

Run from the repository root with the engine and workloads installed. Set
`QWEN_CHECKPOINT` to the local directory containing the checkpoint configuration,
index and all shards. The preparation scripts use one output directory. Transfer
the indicated archives if the phases run on different hosts.

```bash
export QWEN_CHECKPOINT=/path/to/Qwen3.5-397B-A17B
export LOCALMOTION_OUTPUT="$PWD/runs/qwen35-397b"
python -m examples.pipeline.qwen35_397b.build
```

Build prints the parameter summary, compiles all ranks on device 0, and writes
`builds.lm`. Allocate only that device for Build and match its architecture to
the training GPUs. To inspect the workload separately on CPU, run

```python
from examples.pipeline.qwen35_397b.settings import workload
from localmotion import parameter_summary

print(parameter_summary(workload()))
```

For Measure, point `LOCALMOTION_URL` and `LOCALMOTION_TOKEN` at a service with
four eight-GPU nodes in a single pool. Replace the node IDs below with those
from `ServiceClient.list_hardware()`. Each node gets eight consecutive ranks
in device index order. Measure uses `builds.lm` and exports `measurements.lm`,
including communication costs.

```bash
python -m examples.pipeline.qwen35_397b.measure --nodes node-0 node-1 node-2 node-3
```

## Plan at 32 and 64 GiB

Use the same `measurements.lm` for both budgets. Plan compares the layouts,
microbatch sizes and traversal orders on CPU with 112 GiB of host memory per
rank. Each output directory gets an executable `plans.lm` and a `plans.html`
timeline. The example defaults to one planning worker to limit CPU memory
use. Set `--workers` to evaluate more candidates in parallel.

```bash
for gib in 32 64; do
    python -m examples.pipeline.qwen35_397b.plan --device-gib "$gib" \
        --output "$LOCALMOTION_OUTPUT/${gib}gib"
done
```

At 32 GiB, Plan selected four EP8 groups with four 16K microbatches per
GPU per update. At 64 GiB, it selected flat DP32 with two 32K microbatches
per GPU per update. The sequence length stays at 8K in both runs.

## Run both budgets

Prepare FineWeb-Edu on the client. The 2B and 397B checkpoints share the
same `tokenizer.json` and end-of-text ID. The example reads consecutive
8,192-token windows from `train.bin` with one-token-shifted targets. Thirteen
updates need at least 27,262,977 tokens.

```bash
export QWEN_DATA="$PWD/data/fineweb-qwen35"
python -m tools.datasets.prepare_text --tokenizer Qwen/Qwen3.5-2B \
    --dataset HuggingFaceFW/fineweb-edu \
    --revision 87f09149ef4734204d70ed1d046ddc9ca3f2b8f9 \
    --files sample/10BT/000_00000.parquet --val-tokens 2253860 \
    --max-train-tokens 100000000 --out "$QWEN_DATA"
```

Set `QWEN_CHECKPOINT` to the checkpoint directory visible to all workers.
Use the same node order as Measure and a fresh execution directory per run.
With `--profile`, enable Nsight Systems on the service and allow room for
one capture per node (ranks 0, 8, 16 and 24). Add `--profile-nodes node-1`
for every rank on that node, `--profile-ranks 0 9` for specific global
ranks or `--profile-ranks all` for all 32 workers.

```bash
for gib in 32 64; do
    dir="$LOCALMOTION_OUTPUT/${gib}gib"
    python -m examples.pipeline.qwen35_397b.execute \
        --nodes node-0 node-1 node-2 node-3 --plans "$dir/plans.lm" \
        --output "$dir/execution" --profile
done
```

Each run starts from the original weights and the same first batch. AdamW
uses a constant learning rate of `1e-5`. The client records each completed
update in `results.json`. After ten ordinary updates, update 11 produces the
rank-zero `runtime.html`, the other ranks' reports in `ranks/` and all raw
traces in `raw/`. Measured throughput per GPU is 65,536 divided by the
duration in seconds shown in Runtime. With `--profile`, updates 12 and 13
produce the captures in `nsys/`. This benchmark saves no trained weights.

## Predict performance across memory budgets

After Measure, run the [Memory example](../../advanced/memory_report.py) on CPU.
It calls `localmotion.write_memory_report` and writes `memory.html` beside the
measurements. The search compares all measured layouts at each budget.

```bash
python -m examples.advanced.memory_report "$LOCALMOTION_OUTPUT/measurements.lm" \
    --tokens-per-update 2097152 --spill-gib 112 \
    --device-gib 8 12 16 20 21 21.5 22 24 32 36 38 38.5 39 40 48 56 64 72 75 80
```

To compare global batches or save executable winners, see the
[offline sweep guide](../../../docs/python/advanced/offline-sweeps.md).
