# Qwen3.8-2.4T-A95B-FP8 LoRA

Fine-tune the text decoder on FineWeb-Edu using four nodes with eight H100s
each. One update processes 32 sequences of 32,768 tokens, or **1,048,576
tokens**. Each rank runs one 32K microbatch. Plan compares two layouts at
**75 GiB of GPU memory and 112 GiB of host memory per rank**.

## Workload

[settings.py](settings.py) loads the FP8 checkpoint and applies rank-32 LoRA
with alpha 32. The [default targets](../../../docs/python/advanced/build/moe-lora.md)
cover attention, DeltaNet projections, shared MLPs and routed experts.
The base weights, routers and output head stay frozen. The loss is next-token
cross-entropy. The loader keeps the routed experts' E4M3 weights and converts
the checkpoint's BF16 scales to FP32, one per 128 × 128 block. Adapters use
BF16 for computation and FP32 for gradients, master weights and both AdamW
moments.

| Parameter summary | Scalars |
| --- | ---: |
| Frozen decoder | 2,419,804,697,984 |
| Trainable adapters, 1,196 tensors | 9,693,626,368 |
| Total | 2,429,498,324,352 |

Both [layouts](../_qwen_moe.py) use `cost-input` retention and the same
microbatch. The layouts change where expert computation runs and which ranks
share a storage shard.

| Layout | Expert computation per rank | Storage of expert banks and expert-specific adapters |
| --- | --- | --- |
| DP32 | All 512 experts in a layer are available to the rank | Sharded across 32 ranks |
| 4 × EP8 | Each rank owns 64 experts per layer within its node | Sharded across the four ranks that own the same expert slice |

For example, ranks 0, 8, 16 and 24 store the first slice in EP8. The gate/up
B and down A factors follow their experts. The shared gate/up A and down B
factors use all 32 ranks for storage, as do the dense weights. Gradients and
optimizer state follow the corresponding adapter shards.

## Build on one H100

Run these commands from the repository root with the engine and workloads
installed. Point `QWEN_CHECKPOINT` at the complete local
[FP8 checkpoint](https://huggingface.co/Qwen/Qwen3.8-2.4T-A95B-FP8).

```bash
export QWEN_CHECKPOINT=/path/to/Qwen3.8-2.4T-A95B-FP8
export LOCALMOTION_OUTPUT="$PWD/runs/qwen38-2p4t-fp8-lora"
python -m examples.pipeline.qwen38_2p4t.build
```

[Build](build.py) prints the parameter summary and writes both layouts to
`builds.lm`. You can also inspect the summary on CPU.

```python
from examples.pipeline.qwen38_2p4t.settings import workload
from localmotion import parameter_summary

print(parameter_summary(workload()))
```

## Measure and plan

Set `LOCALMOTION_URL` and `LOCALMOTION_TOKEN` for a
[service](../../../docs/python/client.md#start-the-service) with all four nodes
in one pool. Replace the node IDs with those from `ServiceClient.list_hardware()`.
Pass the same order to Measure and Execute so each EP8 group stays on one
node. Allow additional host memory for staging, traces and file caching.
See the [service limits for this example](../../../docs/python/advanced/deployment.md#service-limits-for-the-distributed-pipeline-examples)
for Measure and optional profiling.

```bash
python -m examples.pipeline.qwen38_2p4t.measure --nodes node-0 node-1 node-2 node-3
python -m examples.pipeline.qwen38_2p4t.plan
```

[Measure](measure.py) reads `builds.lm` and records task and communication
measurements in `measurements.lm`. [Plan](plan.py) runs on CPU and writes
the selected executable schedule to `plans.lm` and its timeline to
`plans.html`. To run Plan on another machine, copy `measurements.lm` into its
output directory and set `LOCALMOTION_OUTPUT` there.

The default planner search can miss a feasible DP32 schedule when saved
layer inputs fill host memory. This example also tries keeping inputs on
the GPU to reduce transfer volume. Both [Plan](plan.py) and the
[Memory sweep](memory.py) use all four PressureFit residency strategies.
Run the sweep on CPU after Plan to check the winner at 75 GiB and compare
the layouts across GPU budgets with the same global batch and host budget.

```bash
python -m examples.pipeline.qwen38_2p4t.memory
```

Open `memory.html` and select **Compare builds** to see both layouts.

## Run the selected plan

Prepare consecutive FineWeb-Edu windows on the client using the same text
tokenization as the [397B example](../qwen35_397b/README.md#run-both-budgets).
Each sequence uses one-token-shifted targets and an independent attention
boundary. The 11-update benchmark needs at least 11,534,337 tokens. Allow
13,631,489 tokens when profiling two additional updates.

```bash
export QWEN_DATA="$PWD/data/fineweb-qwen35"
python -m tools.datasets.prepare_text --tokenizer Qwen/Qwen3.5-2B \
    --dataset HuggingFaceFW/fineweb-edu \
    --revision 87f09149ef4734204d70ed1d046ddc9ca3f2b8f9 \
    --files sample/10BT/000_00000.parquet --val-tokens 2253860 \
    --max-train-tokens 100000000 --out "$QWEN_DATA"
python -m examples.pipeline.qwen38_2p4t.execute --nodes node-0 node-1 node-2 node-3 \
    --plans "$LOCALMOTION_OUTPUT/plans.lm" --output "$LOCALMOTION_OUTPUT/execution"
```

For [Execute](execute.py), set `QWEN_CHECKPOINT` to the path visible to all
workers and use a fresh output directory. The [training loop](../_qwen_execute.py)
runs AdamW at a constant learning rate of `1e-5`. It records each update
in `results.json` and saves the configuration in `training-config.json`.
This benchmark does not export the trained adapters.

After ten ordinary updates, update 11 supplies the rank-zero `runtime.html`,
the other ranks' reports in `ranks/` and all 32 archives in `raw/`.
Divide 32,768 by the traced update duration in seconds to get tokens/s/GPU.

Add `--profile` to collect Nsight Systems reports for updates 12 and 13
in `nsys/`. These captures use the first rank on each node (0, 8, 16 and 24)
to limit profiler memory use. All 32 GPUs still train on every update.

| Execute options | Global ranks profiled |
| --- | --- |
| `--profile` | 0, 8, 16, 24 |
| `--profile --profile-nodes node-1` | 8–15 for the node order above |
| `--profile --profile-ranks 0 9 23` | 0, 9, 23 |
| `--profile --profile-ranks all` | 0–31 |

Each additional collector uses host RAM and scratch disk. Check the
[service limits](../../../docs/python/advanced/deployment.md#service-limits-for-the-distributed-pipeline-examples)
before profiling several ranks on the same node. The 112 GiB spill budget
per rank stays the same for all four choices.
