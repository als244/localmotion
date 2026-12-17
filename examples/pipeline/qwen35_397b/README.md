# Qwen3.5-397B-A17B full fine-tuning

Compare flat DP32 and four eight-GPU expert groups for the same update. This
example stops at Plan. The estimates describe a complete training step, including
the optimizer. No training data or optimizer updates are needed to produce them.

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
as DP32. See [settings.py](settings.py) for the declarations.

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

Plan on CPU with 75 GiB of device memory and 112 GiB of spill per rank.
Then sweep device budgets on CPU with the same measurements, spill, and batch.
Each budget can select a different layout, microbatch size and traversal order.

```bash
python -m examples.pipeline.qwen35_397b.plan
```

`plans.lm` contains the selected plan. Open `plans.html` to compare the
candidates.

## Predict performance across memory budgets

After Measure, run the [Memory example](../../advanced/memory_report.py) on CPU.
It calls `localmotion.write_memory_report` and writes `memory.html` beside the
measurements. The search compares all measured layouts at each budget.

```bash
python -m examples.advanced.memory_report "$LOCALMOTION_OUTPUT/measurements.lm" \
    --tokens-per-update 2097152 --device-gib 48 56 64 72 75 80 --spill-gib 112
```

To compare global batches or save executable winners, see the
[offline sweep guide](../../../docs/python/advanced/offline-sweeps.md).
