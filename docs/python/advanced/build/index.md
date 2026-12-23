# Advanced Build

Build captures the workload for each candidate microbatch shape and rank
layout. Its stage boundaries, chunking and graph-pair policies determine which
executables Measure can measure and which schedules Plan can consider.

Choose trainable parameters on `Model`. Choose layouts and compilation options
with `BuildCandidates`. A single choice fixes a setting. Independent lists
compare combinations. Use explicit `BuildCase` records when choices belong
together.

```{toctree}
:maxdepth: 2

Parallelism and ownership <parallelism>
Context parallelism <context-parallelism>
Rank placement across nodes <rank-placement>
Stage partitioning <../../../examples/custom-partitioning>
Axis chunking <chunking>
Graph-pair policies <stage-policies>
Trainable parameters and LoRA <trainable-parameters>
MoE LoRA and Tinker <moe-lora>
```

## Microbatch limits

`microbatch_sizes` uses the input preset’s unit, such as tokens or images per input partition. For packed text, set `microbatch_limits={"max_sequence_length": 4096, "max_sequences": 128}` to compile attention for sequences up to 4096 tokens and reserve 128 sequence slots in each microbatch. Use `BuildCandidates.typical` for preset-specific measurement hints, such as a representative text sequence length. Fixed-shape stacked inputs need only the candidate sizes. Plan chooses how many measured microbatches form an update. [Data, batches and model inputs](../../data.md)

With [context parallelism](context-parallelism.md), one input partition
spans several GPUs. Keep the token and sequence limits for the whole pack.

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
