# Qwen3-30B-A3B pretraining

Train on FineWeb-Edu with 2M tokens per update in 512 sequences of 4096 tokens.
The [walkthrough](../../../docs/examples/qwen-pretraining.md) covers data preparation,
the workload, and each phase. The default builds four microbatch sizes for eight
data-parallel ranks. Plan defaults to 24 GiB of GPU memory and 96 GiB of host
memory per rank.

Run from the repository root. Measure and Execute connect to the training service
at `LOCALMOTION_URL` (default `http://127.0.0.1:8000`) using `LOCALMOTION_TOKEN`.
Set `QWEN_DATA` to the tokenized FineWeb-Edu directory. All phases use
`LOCALMOTION_OUTPUT` (default `runs/qwen30b`). [Service limits for these workloads](../../../docs/python/advanced/deployment.md#service-limits-for-the-distributed-pipeline-examples)

```bash
python -m examples.pipeline.qwen30b.build
python -m examples.pipeline.qwen30b.measure
python -m examples.pipeline.qwen30b.plan
python -m examples.pipeline.qwen30b.execute
```

Build writes `builds.lm`, Measure writes `measurements.lm`, and Plan writes
`plans.lm` and `plans.html`. Execute prints training losses and saves `runtime.html`.
Its default is ten updates with a warmup and cosine learning-rate schedule.

## Parameter summary

Build prints the workload before capturing its first candidate. To inspect it separately on CPU, run this from the repository root. [Parameter inspection](../../../docs/python/advanced/build/trainable-parameters.md#inspect-a-workload-on-cpu)

```python
from localmotion import parameter_summary
from examples.pipeline.qwen30b.settings import workload

print(parameter_summary(workload))
```

Excerpt from the benchmark workload.

```text
Model  localmotion/qwen3moe@1
Parameters  30,532,122,624 total | 30,532,122,624 trainable | 0 frozen
Model compute dtype  bfloat16
Optimizer  mlops/adamw@1
Optimizer precision  gradient_dtype=float32, master_dtype=float32, opt_state_dtype=float32
Optimizer rounding  opt_state_rounding=nearest, parameter_rounding=nearest
Optimizer settings  maximize=false
Optimizer defaults per update  beta1=0.9, beta2=0.999, eps=1e-08, lr=0.001, weight_decay=0.01

Trainable (531 tensors)
        Elements  Dtype     Shape              Name
          98,304  bfloat16  (2048,)            blocks.[0-47].attn_norm.weight
  …

Frozen (0 tensors)
```

## Eight GPUs

Use `--layout compare-8` on Build to compare [DP8 and EP8](layouts.py) with
8K, 16K, 32K and 64K tokens per microbatch. Plan can reuse the same
`measurements.lm` at each device budget. Spill stays at 96 GiB per rank.
The [shared memory sweep](https://localmotion.readthedocs.io/en/latest/reports/qwen3-30b-dp8-ep8-10gib/memory.html)
reuses one set of measurements for every GPU budget. The 20 and 24 GiB
Plans came from separate Measure jobs, so their predictions can differ.

| Plan option | Selected layout | Tokens per microbatch | Microbatches per rank | Reports |
| --- | --- | ---: | ---: | --- |
| `--device-gib 10` | EP8 | 16K | 16 | [Plan](https://localmotion.readthedocs.io/en/latest/reports/qwen3-30b-dp8-ep8-10gib/plans.html) · [Runtime](https://localmotion.readthedocs.io/en/latest/reports/qwen3-30b-dp8-ep8-10gib/runtime.html) |
| `--device-gib 20` | DP8 | 32K | 8 | [Plan](https://localmotion.readthedocs.io/en/latest/reports/qwen3-30b-dp8-ep8/plans.html) · [Runtime](https://localmotion.readthedocs.io/en/latest/reports/qwen3-30b-dp8-ep8/runtime.html) |
| `--device-gib 24` (default) | DP8 | 64K | 4 | [Plan](https://localmotion.readthedocs.io/en/latest/reports/qwen3-30b-dp8-ep8-24gib/plans.html) · [Runtime](https://localmotion.readthedocs.io/en/latest/reports/qwen3-30b-dp8-ep8-24gib/runtime.html) |

For example, after Measure with the default output directory, keep the 20 GiB
plans and runtime in a separate directory.

```bash
export LOCALMOTION_OUTPUT=runs/qwen30b-20gib
mkdir -p "$LOCALMOTION_OUTPUT"
cp runs/qwen30b/measurements.lm "$LOCALMOTION_OUTPUT/"
python -m examples.pipeline.qwen30b.plan --device-gib 20
python -m examples.pipeline.qwen30b.execute --steps 51 --lr 0.00001
```

## Sixteen GPUs

The sixteen-GPU benchmark compared sharding over 16 ranks with two eight-rank
replicas, using 64K-token microbatches. Use `--layout compare-16` on Build
and `--device-gib 20` on Plan to reproduce the published budget.
The published runtime used flat DP16. To select a particular schedule, pass
its name from `plans.html` to Execute with `--plan`.
[Layout settings](layouts.py) · [Plan](https://localmotion.readthedocs.io/en/latest/reports/qwen3-30b-dp16/plans.html) · [Runtime](https://localmotion.readthedocs.io/en/latest/reports/qwen3-30b-dp16/runtime.html) · [Memory](https://localmotion.readthedocs.io/en/latest/reports/qwen3-30b-dp16/memory.html) · [Multi-node deployment](../../../docs/python/advanced/deployment.md)

## Benchmark inputs and timing

All benchmarks used a fixed learning rate of 0.00001, 50 ordinary updates,
a runtime trace on update 51 and a backend capture on updates 52–53.
The 10 GiB and 16-GPU runs cycled through the same 12,238 contiguous
4,096-token windows of FineWeb-Edu, in order, at 512 windows per update.

Run Execute with `--steps 51 --lr 0.00001` to trace the same update.
The example reads the corpus once, so prepare at least 106,954,753 token
IDs for 51 complete updates. Use a separate
`LOCALMOTION_OUTPUT` directory for each layout and budget comparison.

## Predict performance across memory budgets

After Measure, run the [Memory example](../../advanced/memory_report.py) on CPU.
It calls `localmotion.write_memory_report` and writes `memory.html` beside the
measurements. Use the same command for the 16-GPU comparison with its own measurements directory.

```bash
python -m examples.advanced.memory_report "runs/qwen30b/measurements.lm" \
    --tokens-per-update 2097152 --device-gib 8 10 16 20 24 32 --spill-gib 96
```

To compare global batches or save executable winners, see the
[offline sweep guide](../../../docs/python/advanced/offline-sweeps.md).
