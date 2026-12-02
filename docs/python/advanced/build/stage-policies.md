# Stage partitioning, chunking and graph-pair policies

These options change the programs Build produces. Supply alternatives
before profiling. CPU planning can then compare their measured costs.

| Build option | What changes |
| --- | --- |
| Stage partitioning | Boundaries in the captured graph where Plan can choose a forward/backward implementation and move its data. |
| Chunking | How a stage computes on parts of a tensor, including how their results are combined. A chunk is internal to a microbatch. |
| Graph-pair policy | Which values the saving and recomputing implementations retain for backward. Plan chooses between the available forms. |

## Stage partitioning

The automatic partitioner recognizes repeated blocks. A whole-graph build
provides a single stage. Try both on a small model by supplying both policies.

```python
from localmotion_client import BuildCandidates
from localmotion_client.preparation import Policy

candidates = BuildCandidates(
    microbatch_sizes=[128],
    partitioning=[
        Policy("localmotion/partition@1", {"mode": "auto"}),
        Policy("localmotion/partition@1", {"mode": "whole"}),
    ],
)
```

An installed custom policy can draw different contiguous stage boundaries
in the exported graph. LocalMotion derives inputs, outputs, aliases and
backward dependencies for those stages. [Custom partitioning example](../../../examples/custom-partitioning.md)

## Chunking and retention for long sequences

The packed-text helper can compare unchunked projections with 8192-token
projection chunks while keeping the same 32768-token microbatch. Attention
uses the original sequence boundaries. Expert computation has its own
`moe_chunks` setting.

```python
from localmotion_client.text import text_build_candidates

candidates = text_build_candidates(
    microbatch_tokens=[32768],
    projection_chunks=[0, 8192],
    retention=["cost-input", "cost-attention"],
)
```

In each retention name, the first part describes what the saving form
keeps and the second describes the recomputing form. `cost` delegates
retention to the cost-based partitioner, `attention` keeps attention
outputs, and `input` keeps the inputs required to rerun the work.
The helper also accepts `attention-input`. The CPU planner controls the
fraction of flexible stages that recompute and the number of final forward
invocations saved in each pass. [Advanced Plan](../planning.md)

## Compare specific combinations

Use `BuildCandidates(cases=[...])` when choices belong together. Here the
smaller shape uses the default policies and the larger shape specifies its
stage boundaries. Pass `candidates` as `build_candidates` to `build_training`.

```python
from localmotion_client import BuildCandidates, BuildCase
from localmotion_client.preparation import BuildOptions, Policy

candidates = BuildCandidates(cases=[
    BuildCase(microbatch_size=128),
    BuildCase(
        microbatch_size=256,
        build=BuildOptions(partition=Policy("localmotion/partition@1", {"mode": "auto"})),
    ),
])
```

Each case also accepts its own parallelism. The generic `chunking` and
`graph_pair_policies` axes accept registered policies for custom models.
[Engine build policies](../../../reference/engine/frontend.rst)
