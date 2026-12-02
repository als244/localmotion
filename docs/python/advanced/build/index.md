# Advanced Build

Build captures the workload for each candidate microbatch shape and rank
layout. Its stage boundaries, chunking and graph-pair policies determine which
executables Profile can measure and which schedules Plan can consider.

Choose trainable parameters on `Model`. Choose layouts and compilation options
with `BuildCandidates`. A single choice fixes a setting. Independent lists
compare combinations. Use explicit `BuildCase` records when choices belong
together.

```{toctree}
:maxdepth: 2

Parallelism and ownership <parallelism>
Stage partitioning <../../../examples/custom-partitioning>
Axis chunking <chunking>
Graph-pair policies and build cases <stage-policies>
Trainable parameters and LoRA <trainable-parameters>
```
