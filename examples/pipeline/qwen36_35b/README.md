# Qwen3.6-35B-A3B full fine-tuning on eight H100s

Fine-tune all **34,660,610,688 text decoder parameters** on FineWeb-Edu.
By default, each GPU processes one independent 131,072-token sequence per update.
Together the eight GPUs process 1,048,576 next-token targets. The two 128K runs
use **112 GiB of host spill per rank** with GPU budgets of **40 GiB**
(the default) and **75 GiB**. The [CP8 variant](#one-1m-sequence-with-context-parallelism)
uses the same token budget for a single continuous context.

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
export LOCALMOTION_OUTPUT="$PWD/runs/qwen36-35b-128k-h100"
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
the output directory there. Reuse those measurements to save a 75 GiB
plan in a sibling directory.

```bash
export QWEN_75="${LOCALMOTION_OUTPUT}-75gib"
python -m examples.pipeline.qwen36_35b.plan --workers 4 --device-gib 75 \
    --output "$QWEN_75"
```

To reproduce the **Memory Sweep**, use the 40 GiB plan as the reference.
Open `memory.html` and select **Compare builds** to see all four candidates.

```bash
python -m tools.planning.memory_reports "$LOCALMOTION_OUTPUT" \
    "$LOCALMOTION_OUTPUT/memory.html" --gpu H100 \
    --title 'Qwen3.6-35B-A3B full fine-tuning' --extra-gib 28 36 44 52 60 68 \
    --tokens-per-update 1048576 --spill-gib 112 --also-run 75 "${QWEN_75##*/}"
```

## Execute

Use the same [FineWeb-Edu token stream](../qwen35_397b/README.md#run-both-budgets)
as the 397B example. The tokenizer vocabulary is shared with Qwen3.5.
Both runs start from the same checkpoint and the beginning of the stream.
The longer run needs 55,574,529 tokens, including the final shifted target.

```bash
export QWEN_DATA="$PWD/data/fineweb-qwen35"
python -m tools.datasets.prepare_text --tokenizer Qwen/Qwen3.5-2B \
    --dataset HuggingFaceFW/fineweb-edu \
    --revision 87f09149ef4734204d70ed1d046ddc9ca3f2b8f9 \
    --files sample/10BT/000_00000.parquet --val-tokens 2253860 \
    --max-train-tokens 100000000 --out "$QWEN_DATA"
```

Set `QWEN_CHECKPOINT` to the path visible to the workers. Run [Execute](execute.py)
once per budget with a fresh execution directory. The links place each Runtime
report alongside its Plan so the Memory Sweep can open both.

```bash
python -m examples.pipeline.qwen36_35b.execute --nodes node-0 \
    --plans "$LOCALMOTION_OUTPUT/plans.lm" --output "$LOCALMOTION_OUTPUT/execution" \
    --ordinary-steps 50 --profile --profile-ranks all
ln -s execution/runtime.html "$LOCALMOTION_OUTPUT/runtime.html"

python -m examples.pipeline.qwen36_35b.execute --nodes node-0 \
    --plans "$QWEN_75/plans.lm" --output "$QWEN_75/execution" \
    --ordinary-steps 10 --profile --profile-ranks all
ln -s execution/runtime.html "$QWEN_75/runtime.html"
```

| GPU budget | Ordinary updates | Runtime update | Nsight updates | Tokens/s/GPU |
| --- | ---: | ---: | ---: | ---: |
| 40 GiB | 1–50 | 51 | 52–53 | 7,024 |
| 75 GiB | 1–10 | 11 | 12–13 | 7,312 |

The [training loop](../_qwen_execute.py) uses a constant learning rate of
`1e-5` and records each update in `execution/results.json`. Per-GPU throughput
is 131,072 divided by the rank 0 Runtime duration in seconds. The runs use
different trace positions, so the difference includes run-to-run variation.

Each `execution/` directory contains `runtime.html` for rank 0, `ranks/` for
the other seven reports, `raw/` for the trace archives and `nsys/` for
the optional profiles. Omit `--profile-ranks all` to profile only rank 0,
or omit both profiling flags to stop after the Runtime update. This example
does not write a fine-tuned checkpoint.

## One 1M sequence with context parallelism

Set `QWEN_VARIANT=cp8-1m` for every phase. The [settings](settings.py) use
`context_parallel(data_parallel(8), size=8)` with **75 GiB GPU** and
**112 GiB host** per worker. The sequence, logical microbatch and global
batch each have 1,048,576 decoder rows. Each worker owns 131,072 consecutive
rows. Full attention and DeltaNet see the complete sequence through head
exchange. This requires substantially more attention work than processing
eight independent sequences.

This variant is a **systems test**. It increases the rotary table capacity
from 262,144 to 1,048,576 positions and keeps the checkpoint's original RoPE
frequencies. It exercises positions beyond the native context. Throughput and
finite training loss do not establish model quality at that length.

Use the same checkpoint, service and data setup as above. Choose a fresh
output directory so the two variants have separate artifacts. Build uses
`cost-attention` and a single sharded parameter layout. The example below
runs two ordinary updates and collects Runtime on the third. Each update
consumes a contiguous window of the token stream as one attention sequence.

```bash
export QWEN_VARIANT=cp8-1m
export LOCALMOTION_OUTPUT="$PWD/runs/qwen36-35b-cp8-1m"
python -m examples.pipeline.qwen36_35b.build
python -m examples.pipeline.qwen36_35b.measure --nodes node-0
python -m examples.pipeline.qwen36_35b.plan
python -m examples.pipeline.qwen36_35b.execute --nodes node-0 --ordinary-steps 2
```

After Measure and Plan, generate a [memory sweep](../../../docs/python/advanced/offline-sweeps.md)
on CPU. It keeps the one-sequence batch and 112 GiB host budget fixed and
checks the 75 GiB prediction against the saved plan.

```bash
python -m tools.planning.memory_reports "$LOCALMOTION_OUTPUT" \
    "$LOCALMOTION_OUTPUT/memory.html" --gpu H100 \
    --title 'Qwen3.6-35B-A3B full fine-tuning · CP8 · 1M context' \
    --extra-gib 28 36 44 52 60 68 75 --tokens-per-update 1048576 --spill-gib 112
```

See [context parallelism](../../../docs/python/advanced/build/context-parallelism.md)
for packed sequences and combining CP with expert parallelism. Unset
`QWEN_VARIANT` and select the 128K output directory to return to the default.
