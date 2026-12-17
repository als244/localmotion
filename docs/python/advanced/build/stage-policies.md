# Graph-pair policies

A graph pair consists of a stage’s forward graph and its matching backward
graph. Forward produces the stage output and keeps values that backward
will read. Backward can also regenerate intermediates from the stage inputs
and weights. Build can compile two pairs for one stage, called `save` and
`recompute`. Both compute the same gradients.

## Compare the packed-text policies

Qwen’s attention block illustrates the choice. Replaying its forward attention
kernel costs compute. Keeping the attention output and its softmax statistics
costs memory between forward and backward. The packed-text helper offers
three policies for this trade-off.

```python
from localmotion_client.text import text_build_candidates

candidates = text_build_candidates(
    microbatch_tokens=[131072],
    max_sequence_length=131072,
    max_sequences_per_microbatch=1,
    retention=["cost-input", "cost-attention", "attention-input"],
)
```

Each name describes the `save` form first and the `recompute` form second.
For one Qwen3-30B-A3B decoder block, the compiled graphs retain the
following intermediate tensors beyond the stage inputs. Each microbatch
holds one 131072-token sequence and uses full-size projections.

| Built-in policy | `save` retains | `recompute` retains | Attention replay in `recompute` |
| --- | --- | --- | --- |
| `cost-input` (default) | Values chosen by cost · 5.84 GiB | 0 extra bytes | Yes |
| `cost-attention` | Values chosen by cost · 5.84 GiB | Attention results · 1040 MiB | No |
| `attention-input` | Attention results · 1040 MiB | 0 extra bytes | Yes |

For this 128K-token sequence, the BF16 attention output has shape
`[131072, 32, 128]` and occupies **1 GiB**. The FP32 softmax log-sum-exp
adds **16 MiB**, one value per token and query head. Keeping this pair lets
backward skip one forward attention call per recomputed block and microbatch.
All three policies still run the attention backward kernel. Weights, stage
inputs and temporary kernel workspace are accounted for separately.

Run `python examples/advanced/qwen_build_policies.py retention` on a GPU to build all
three candidates into `retention/builds.lm`. The helper selects the registered
`localmotion/text_retention@1` policy.
[Runnable Qwen example](../../../../examples/advanced/qwen_build_policies.py)

## How the default works

Direct builders use `GraphPairPolicy()`. Its `save` form uses a cost-based
partition of the forward and backward graphs. Build estimates arithmetic work
and bytes moved. An operator at or below 16 FLOPs per byte can be replayed
when doing so saves more memory than keeping its inputs alive. A custom
operator without a FLOP formula is treated as expensive. In the `recompute`
form, backward normally replays from stage inputs. Discrete forward decisions
such as top-k routing are retained by default. Both forms preserve random
values needed by backward. For example, a recomputed dropout stage uses the
same mask for its forward and backward passes.

Measure times both forms on hardware. Plan selects a form for each
eligible stage and microbatch, then schedules when retained values reside
on the GPU or move to spill memory. To compare recompute fractions and tail
saves for already measured forms, reuse `measurements.lm` with `plan_training`.
[Advanced Plan](../planning.md#memory-and-scheduling)

## Ordered operations and routing

A selective recompute policy can save the expert IDs and routing weights
while replaying the expert computation. For example, the Quack expert
parallel forward can reconstruct dispatched rows and gate/up activations
from the saved routes. Its replay includes communication, which Measure
times as part of backward.

A provider can set `replayable_ordered_forward = True` on an ordered
operator overload when replay is safe with the same inputs and weights.
All participants must execute the same calls in the same order. Replay
must preserve the forward result and leave no persistent side effects.
For a selective cut, every ordered forward in the stage must opt in.
Otherwise Build keeps the ordered results needed by backward. The cost
and retain policies continue to save those results. Rebuild and remeasure
when changing this contract.

## Fused token heads

Both forms keep the gradients computed by the built-in MLOps chunked
token heads. This applies to the default and all three named policies,
including `input` recomputation. The head computes the requested gradients
while each chunk of logits is available. Backward consumes those gradients
without repeating the vocabulary projection. Other operations in the last
stage still follow the selected policy.

For example, a frozen head with 262,144 tokens and hidden width 2,048
returns a 1 GiB BF16 gradient for the hidden states. A trainable head also
returns the requested weight or adapter gradients. The training planner
pairs each microbatch’s final forward and backward, so the saved gradients
are consumed immediately. The full matrix of logits is never retained.

## Implement `cost-attention` for Qwen

To express the same choice for this Qwen workload with the public policy
API, give the two forms separate retention rules. The `save` form uses the
cost heuristic. The `recompute` form retains the result of Qwen’s packed
attention operator and lets backward regenerate the surrounding projections.

```python
from localmotion.pytorch import GraphPairPolicy, RetentionPolicy, RetentionRule

cost_attention = GraphPairPolicy(
    save=RetentionPolicy(default="cost"),
    recompute=RetentionPolicy(
        default="recompute",
        rules=(
            RetentionRule("mlops.flash_attention_builtin_aten_fwd.default", "retain"),
        ),
    ),
)
```

The rule matches the forward operator overload and covers both tensors it
returns. Pass `graph_pair_policy=cost_attention` to `build_forward_backward`
or `build_step`. To apply the rule to a subset of layers, supply a
`module_pattern` on the rule. For example, `"*blocks.47.mixer"` selects
the last Qwen attention module.

The installed preset also recognizes relative attention and selected-block
grouped-query attention. On Qwen4, both graph variants retain the selected
block starts and FP32 log-sum-exp. `cost-attention` also keeps the BF16
attention output in recomputed stages, so backward runs the sparse VJP
directly. When projection or expert chunking is enabled, it keeps
selected provider scratch values local to a chunk.
[Packed-text policy implementation](../../../../packages/workloads/src/localmotion_workloads/policies/text/__init__.py)

For `build_training`, a custom package can register its policy factory with
kind `"graph_pair_policy"` and pass the registered name in
`BuildCandidates.graph_pair_policies`.
[Policy registration](../../../examples/custom-partitioning.md#compare-partitions-in-a-training-run) ·
[Frontend API](../../../reference/engine/frontend.rst)
