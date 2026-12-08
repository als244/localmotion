# Qwen3-30B-A3B pretraining

Train on FineWeb-Edu with 2M tokens per update in 512 sequences of 4096 tokens.
The [walkthrough](../../../docs/examples/qwen-pretraining.md) covers data preparation,
the workload, and each phase. The default builds four microbatch sizes for eight
data-parallel ranks.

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

## Eight GPUs

The eight-GPU benchmark compared DP8 and EP8 with 8K, 16K, 32K and 64K
microbatches. Use `--layout compare-8` on Build. The saved plan selected DP8.
[Layout settings](layouts.py) · [Plan](https://localmotion.readthedocs.io/en/latest/reports/qwen3-30b-dp8-ep8/plans.html) · [Runtime](https://localmotion.readthedocs.io/en/latest/reports/qwen3-30b-dp8-ep8/runtime.html)

## Sixteen GPUs

The sixteen-GPU benchmark compared sharding over 16 ranks with two eight-rank
replicas, using 64K-token microbatches. Use `--layout compare-16` on Build.
The published runtime used flat DP16. To select a particular schedule, pass
its name from `plans.html` to Execute with `--plan`.
[Layout settings](layouts.py) · [Plan](https://localmotion.readthedocs.io/en/latest/reports/qwen3-30b-dp16/plans.html) · [Runtime](https://localmotion.readthedocs.io/en/latest/reports/qwen3-30b-dp16/runtime.html) · [Multi-node deployment](../../../docs/python/advanced/deployment.md)

Both benchmarks used a fixed learning rate of 0.00001, 50 ordinary updates,
a runtime trace on update 51 and a backend capture on updates 52–53.
Run Execute with `--steps 51 --lr 0.00001` to reproduce the training through the
traced update. The example reads the corpus in fixed windows. Prepare at least
106,954,753 token IDs for 51 complete updates. Use a separate
`LOCALMOTION_OUTPUT` directory for each layout comparison.
