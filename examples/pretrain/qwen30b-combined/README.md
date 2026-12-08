# Qwen3-30B-A3B pretraining on eight H100s

Compare data parallelism (DP8) and expert parallelism (EP8) on the same
2M-token update. Build tries 8K, 16K, 32K and 64K microbatches in both
layouts. Plan chooses a schedule within 20 GiB of device memory and 96 GiB
of host spill per GPU.

## Run on Della

Run each command from this directory after the preceding phase finishes.
Set `QWEN_DATA` to a FineWeb-Edu directory containing `meta.json` and
`train.bin` tokenized for Qwen3-30B-A3B. Build and Plan run on the head node.
Measure and Execute each request one eight-H100 node.

| Phase | Source | Command |
| --- | --- | --- |
| Build | [build_programs.py](build_programs.py) | `bash della/01-build.sh` |
| Measure | [measure_programs.py](measure_programs.py) | `sbatch della/02-measure.sbatch` |
| Plan | [make_plans.py](make_plans.py) | `bash della/03-plan.sh` |
| Execute | [train.py](train.py) | `sbatch della/04-execute.sbatch` |

[settings.py](settings.py) defines the workload. The first three phases write
`builds.lm`, `measurements.lm`, `plans.lm` and `plans.html` to
`artifacts/preperation/`. For a report that also includes alternative
recomputation and traversal choices, run
`bash della/03-plan.sh --report-alternatives`. Its outputs go in
`artifacts/preperation/alternatives/`.

Execution loads the fastest saved plan that fits and trains on 512 sequences
of 4096 tokens per update. It writes loss and timing for 53 updates to
`artifacts/execution/results.json`. Update 51 produces the rank-0
`runtime.html`. Updates 52 and 53 share a profiler capture per rank under
`artifacts/execution/nsys/`, linked to storage.

The measured run selected DP8 with 64K-token microbatches. The plan report
includes the EP8 candidates for comparison.
[Plan report](https://localmotion.readthedocs.io/en/latest/reports/qwen3-30b-dp8-ep8/plans.html) ·
[Runtime report](https://localmotion.readthedocs.io/en/latest/reports/qwen3-30b-dp8-ep8/runtime.html)
