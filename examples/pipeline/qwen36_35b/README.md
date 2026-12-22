# Qwen3.6-35B-A3B full fine-tuning on eight H100s

Fine-tune all **34,660,610,688 text decoder parameters** on FineWeb-Edu.
Each GPU processes one independent 131,072-token sequence per update.
Together the eight GPUs process 1,048,576 next-token targets. The budget is
**40 GiB on the GPU and 112 GiB of host spill per rank**.

[The workload](settings.py) uses the Qwen3.6 BF16 checkpoint and the
Qwen3.5 MoE implementation. It optimizes next-token cross-entropy with
AdamW. Gradients, master parameters and both moments use BF16. Stochastic
rounding applies to parameter and moment updates. The model keeps
DeltaNet's small `A_log` and `dt_bias` tensors in FP32.

## Build on one H100

From the repository root, set the path to your local checkpoint and choose
a directory for the artifacts.

```bash
export QWEN_CHECKPOINT=/path/to/Qwen3.6-35B-A3B
export LOCALMOTION_OUTPUT="$PWD/runs/qwen36-35b-128k"
python -m examples.pipeline.qwen36_35b.build
```

[Build](build.py) prints the parameter summary and writes four candidates
to `builds.lm`. Both layouts process each 128K microbatch without projection
or MoE chunking.

| Layout | Routed experts per layer on each GPU | Retention choices |
| --- | ---: | --- |
| DP8 | 256 | `cost-input`, `cost-attention` |
| EP8 | 32 | `cost-input`, `cost-attention` |

Both policies let Plan retain intermediate tensors based on their cost.
For stages that replay forward work, `cost-input` keeps the stage inputs
and `cost-attention` also retains attention results.

## Measure and plan

Start a [LocalMotion service](../../../docs/python/client.md#start-the-service)
on one node with eight H100s. Set `LOCALMOTION_URL` and
`LOCALMOTION_TOKEN`. Use the node ID returned by
`ServiceClient.list_hardware()` in place of `node-0` for both phases that
use the service. For `--profile`, configure the
[distributed profiler limits](../../../docs/python/advanced/deployment.md#service-limits-for-the-distributed-pipeline-examples)
before starting the service.

```bash
python -m examples.pipeline.qwen36_35b.measure --nodes node-0
python -m examples.pipeline.qwen36_35b.plan --workers 4
```

[Measure](measure.py) writes `measurements.lm`. [Plan](plan.py) runs on CPU,
selects the fastest feasible candidate and writes `plans.lm` and
`plans.html`. To plan on another machine, copy `measurements.lm` into
the output directory there. You can reuse the same measurements at other
GPU budgets. This command saves a 75 GiB plan alongside the 40 GiB plan.

```bash
python -m examples.pipeline.qwen36_35b.plan --workers 4 --device-gib 75 \
    --output "$LOCALMOTION_OUTPUT/75gib"
```

To reproduce the **Memory Sweep**, use the 40 GiB plan as the reference.
Open `memory.html` and select **Compare builds** to see all four candidates.

```bash
python -m tools.planning.memory_reports "$LOCALMOTION_OUTPUT" \
    "$LOCALMOTION_OUTPUT/memory.html" --gpu H100 \
    --title 'Qwen3.6-35B-A3B full fine-tuning' --extra-gib 28 36 44 52 60 68 75 \
    --tokens-per-update 1048576 --spill-gib 112
```

## Execute

Use the same [FineWeb-Edu token stream](../qwen35_397b/README.md#run-both-budgets)
as the 397B example. The tokenizer vocabulary is shared with Qwen3.5.
Thirteen updates require at least 13,631,489 tokens, including the final
shifted target.

```bash
export QWEN_DATA="$PWD/data/fineweb-qwen35"
python -m tools.datasets.prepare_text --tokenizer Qwen/Qwen3.5-2B \
    --dataset HuggingFaceFW/fineweb-edu \
    --revision 87f09149ef4734204d70ed1d046ddc9ca3f2b8f9 \
    --files sample/10BT/000_00000.parquet --val-tokens 2253860 \
    --max-train-tokens 100000000 --out "$QWEN_DATA"
python -m examples.pipeline.qwen36_35b.execute --nodes node-0 \
    --plans "$LOCALMOTION_OUTPUT/plans.lm" --output "$LOCALMOTION_OUTPUT/execution" \
    --profile
```

For [Execute](execute.py), set `QWEN_CHECKPOINT` to the path visible to the
workers and use a fresh execution directory. The [training loop](../_qwen_execute.py)
uses a constant learning rate of `1e-5` and records every update in
`results.json`. Update 11 supplies the Runtime report after ten ordinary
updates. Per-GPU throughput is 131,072 divided by its duration in seconds.
Open `execution/runtime.html` for rank zero, `ranks/` for the other seven
reports and `raw/` for all eight trace archives. The optional `--profile`
flag captures updates 12 and 13 on rank 0 in `nsys/`. Add
`--profile-ranks 0 3` for specific global ranks or `--profile-ranks all`
to capture all eight as in the benchmark. This example does not write a
fine-tuned checkpoint.
