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
Graph-pair policies <stage-policies>
Trainable parameters and LoRA <trainable-parameters>
```

## Compare specific build cases

For a workload that batches rows, this compares 128 rows with default stage
boundaries against 256 rows in a single stage. Each case can also set its
own parallelism, chunking and graph-pair policy. Pass `candidates` as
`build_candidates` to `build_training`.

```python
from localmotion_client import BuildCandidates, BuildCase
from localmotion_client.preparation import BuildOptions, Policy

candidates = BuildCandidates(
    cases=[
        BuildCase(microbatch_size=128),
        BuildCase(
            microbatch_size=256,
            build=BuildOptions(
                partition=Policy("localmotion/partition@1", {"mode": "whole"})
            ),
        ),
    ],
)
```
