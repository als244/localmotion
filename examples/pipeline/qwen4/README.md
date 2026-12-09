# Qwen4-35B-A3B LoRA fine-tuning

Train rank-32 LoRA adapters with alpha 32 on FineWeb-Edu. Each optimizer
update uses one 65,536-token sequence on a single GPU. Adapters cover the
sparse attention and DeltaNet projections and the routed experts' gate/up
and down projections in all 40 blocks. The frozen Engram table stays in
the pinned host spill pool. [Workload settings](settings.py)

From the repository root, set `QWEN_CHECKPOINT` to the checkpoint directory
available to Build, data preparation and the training service. The default
is `models/Qwen4-35B-A3B`. Set `LOCALMOTION_TOKEN` for the service and
`LOCALMOTION_URL` if it runs somewhere other than `http://127.0.0.1:8000`.
Set `LOCALMOTION_OUTPUT` to a fresh run directory (default `runs/qwen4`).
[Start a service](../../../docs/python/client.md#start-the-service)

| Phase | Input | Result |
| --- | --- | --- |
| [Build](build.py) | Text decoder, rank-32 adapters and two chunking options | `builds.lm` |
| [Measure](measure.py) | Saved builds and the training GPU | `measurements.lm` |
| [Plan](plan.py) | Measurements, one 64K sequence, 24 GiB device and 160 GiB spill | `plans.lm`, `plans.html` |
| [Execute](execute.py) | Saved plan, checkpoint and tokenized documents | Per-update losses and times in `updates.jsonl`, plus `runtime.html` |

```bash
python -m examples.pipeline.qwen4.prepare_data
python -m examples.pipeline.qwen4.build
python -m examples.pipeline.qwen4.measure
python -m examples.pipeline.qwen4.plan
python -m examples.pipeline.qwen4.execute --profile
```

Data preparation reads the first shard of the FineWeb-Edu 10BT sample with
the checkpoint's `tokenizer-compat` tokenizer. It appends the text decoder's
document EOS, then writes up to four million tokens to `QWEN_DATA` (default
`data/fineweb-qwen4`). Execute takes consecutive fixed windows and
supervises every next token. [Data preparation](prepare_data.py) ·
[Pinned dataset](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/tree/87f09149ef4734204d70ed1d046ddc9ca3f2b8f9/sample/10BT)

By default Build compares two candidates. The first runs projections and routed experts
on all 65,536 tokens at once. The second runs both in chunks of 8,192 tokens.
To also measure 32,768-token expert chunks with 8,192-token projections, run
`python -m examples.pipeline.qwen4.build --moe-chunks 8192 32768` in the Build
phase. Sparse attention and DeltaNet see the full sequence in each build.
DeltaNet head grouping is off. All candidates retain attention inputs and add a stage
boundary before block 1's attention hyper-connection. [Chunking options](../../../docs/python/advanced/build/chunking.md)

Execute uses a constant learning rate of 0.00001 and AdamW with BF16
gradients, master parameters and moments, with stochastic rounding for
parameter and moment updates. Throughput divides the tokens in the 50
ordinary updates by their total worker execution time. The runtime report
covers update 51. With `--profile`, the service captures updates 52 and 53
in `nsys/rank-0.nsys-rep`. Pass `--export-weights PATH` to save the trained
adapters. [Profiler captures](../../../docs/python/advanced/service-client.md#runtime-tracing-and-profiler-captures)

For this two-update capture on Chicago, allow **8 GiB of free scratch disk**
per profiled worker and set the service's `creation.profiler.disk_bytes` to
`8 << 30`. Nsight Systems 2025.5.2 used 5.99 GiB of temporary storage to
produce a 375 MiB report. The runtime HTML and ordinary timings are available
with `execute` alone.

## RTX 5090 benchmark

| Projection chunk | MoE chunk | Largest measured task workspace | Plan at 24 GiB |
| ---: | ---: | ---: | --- |
| Full sequence | Full sequence | 18.36 GiB | Rejected. One task needed 4.76 GiB for its inputs and outputs with 4.15 GiB available. |
| 8,192 tokens | 8,192 tokens | 11.92 GiB | Selected. Predicted 20.65 s per update with 23.47 GiB on device and 157.18 GiB in host spill. |
| 8,192 tokens | 32,768 tokens | 17.43 GiB | Tested separately. The planner found no schedule within the 24 GiB device and 160 GiB spill budgets. |

The selected plan trained on 3,276,800 target tokens in 944.56 seconds over
50 ordinary updates, averaging **3,469 tokens/s** or 18.89 seconds per
update. The executable kept the 38.15 GiB Engram table in mapped host
memory throughout. [Plan](https://localmotion.readthedocs.io/en/latest/reports/qwen4-35b-a3b-64k/plans.html) ·
[Runtime](https://localmotion.readthedocs.io/en/latest/reports/qwen4-35b-a3b-64k/runtime.html)
