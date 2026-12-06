# Qwen3-30B-A3B on two eight-GPU nodes

Compare one 16-rank sharding group with two eight-rank replicas. Both use
65536 tokens per microbatch and 2097152 tokens per optimizer update. Each
GPU processes two microbatches of sixteen 4096-token sequences. Training uses
the same ordered token corpus, initialization seed and AdamW learning rate
of 0.00001 as the Della DP8 and EP8 runs.

Run these commands from this directory in an environment with LocalMotion and
the supplied workloads installed. The Slurm files target Della's H100 nodes.
`QWEN_DATA` selects a directory containing `meta.json` and `train.bin`.

| Phase | Command | Output under `artifacts/` |
| --- | --- | --- |
| Build on the head-node GPU | `bash della/01-build.sh` | `preperation/builds.lm` |
| Measure on two GPU nodes | `sbatch della/02-measure.sbatch` | `preperation/measurements.lm` |
| Plan on the head-node CPUs | `bash della/03-plan.sh` | `preperation/plans.lm` and `preperation/plans.html` |
| Execute flat DP16 | `sbatch della/04-execute.sbatch dp16` | `execution/dp16/` |
| Execute two replicas | `sbatch della/04-execute.sbatch two-replicas` | `execution/two-replicas/` |
| Compare losses | `python compare.py` | `execution/comparison.json` |

Wait for Measure before starting Plan. `save_alternatives=True` keeps both
layouts runnable in `plans.lm`. Each execution job selects the fastest saved
schedule for its layout and starts a fresh service on its first host. A daemon on
each host manages its eight GPUs. Automatic placement keeps each eight-rank
replica together. [Rank placement across nodes](https://localmotion.readthedocs.io/en/latest/python/advanced/build/rank-placement.html)

Each execution records 50 ordinary updates, a runtime trace on update 51 and
one Nsight capture covering updates 52 and 53. Each rank samples its own GPU.
The launch script prints the resolved Nsight destination before starting the
workers. By default, `artifacts/execution/<layout>/nsys/` links to
`~/storage/training/examples/pretrain/qwen30b-dp16/<layout>/nsys/`. You can
point it to another writable directory under `~/storage/`. Capture working
files use each compute node's temporary directory.

For a repeat run, set `QWEN_RUN_DIR` to a fresh artifact directory and link its
`preperation/` to the existing phase artifacts to reuse `plans.lm`.
`compare.py` checks update
numbers, token counts, optimizer settings and finite losses. It reports the
largest absolute difference in training loss, token cross-entropy and router
balance for every pair of runs. Its acceptance threshold is 0.001 for training
loss and token cross-entropy. The reference histories can be supplied with
`--dp8` and `--ep8`.
