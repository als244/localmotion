# Developer tools

Run these modules from the repository root. They are outside the installed packages.

| Task | Tool |
| --- | --- |
| Collect GPU measurements and compare planner behavior | [Planning](planning/README.md) |
| Measure an existing executable Plan | [Plan measurement](measure_plan/README.md) |
| Inspect a compiled stage with Nsight | [Stage traces](stage_traces/README.md) |
| Analyze planner decisions and render traces | [PressureFit traces](pressurefit_trace/README.md) |
| Prepare tokenized training data | [Dataset tools](datasets/README.md) |

`check_naming.py` checks source conventions; `sanitizers/` supports instrumented builds.
[Qualification](../qualification/README.md) owns correctness and regression gates.
For training, use the [client demos](../examples/client/README.md). For hypothetical
memory or bandwidth changes, use [offline sweeps](../docs/python/advanced/offline-sweeps.md).

## Benchmark FLOPs

Run `python -m tools.benchmark_flops` from the repository root with the workload
package installed. It checks the token rates in [Benchmarked workloads](../docs/benchmarks.md)
against the checked-in Runtime reports and prints a CSV with one line per measured
update. Use `--write` to refresh the TFLOP/s/GPU cells. No checkpoint or GPU is needed.

The [calculator](benchmark_flops.py) reports **useful model TFLOP/s per GPU**.
It divides the FLOPs for the whole update by the Runtime duration in seconds,
the GPU count and $10^{12}$. It uses the unrounded duration. Changing the
device budget changes how long an update takes, even when the work is identical.

### Work per update

A multiply-add counts as two operations, including for low-precision weights.
For a linear map with $M$ active weights applied to $T$ rows, count $2TM$
for each required product. These are the forward output, input gradient
and weight gradient. A trainable projection usually has three products.
A frozen projection on the gradient path has two. A frozen prefix has one.
The vocabulary projection follows the same rules, including when the loss
kernel computes its gradients during forward.

* **LoRA** counts the two low-rank maps separately from the frozen base.
  The first adapter on frozen inputs needs no input gradient. Routed experts
  count the selected experts per token, plus the router and shared experts.
  With shared outer factors, gate/up A and down B run once per token and
  gate/up B and down A run once per selected route.
* **Full Finetune** for Qwen4 trains the decoder including the routers and
  Engram projections. The frozen Engram table needs no input gradient.
  The discrete sparse indexers contribute only forward work.
* **Global batch** counts every sequence independently. CP8 divides one
  sequence across eight devices. Count its causal pairs before splitting
  the work across GPUs, including pairs that span two shards. Fixed-length runs
  use the global token count divided by the sequence length. The two 8K
  UltraChat recipes trace update 2 with 64 conversations totaling 65,201
  decoder tokens. The calculator stores their lengths after next-token
  shifting. To reproduce them, read the second batch from
  [ConversationBatches](../examples/data/text.py) with an 8,192-token
  limit per conversation and a 65,536-token, 64-conversation batch limit.
  Recheck those lengths if the data or packing changes.

For example, the **Qwen3.5-35B-A3B LoRA** 8K / 64K update uses eight
routed experts and one shared expert per token. Its ten causal attention
layers each see 38,725,221 query–key pairs across the 64 conversations.
A single 65,536-token sequence would have 2,147,516,416 pairs per layer.
The packed update costs 12.704 GFLOPs per token, or 828.321 TFLOPs in total.
Dividing by the [75 GiB H100 trace](https://localmotion.readthedocs.io/en/latest/reports/qwen35-35b-lora-h100-75gib/runtime.html)
duration of 4.093 seconds gives 202.4 TFLOP/s.

### Attention

For $H$ query heads of width $d$, QK and the probability–value product
together cost $4Hd$ FLOPs per visible pair in forward. Their four gradient
products add $8Hd$ where backward runs. Grouped-query attention uses the
query head count for these products and the smaller KV head count for
the key and value projections.

| Mechanism | Count for a sequence of length $n$ |
| --- | --- |
| Causal | $n(n+1)/2$ pairs, including the diagonal. Sum separately over documents. |
| Sliding window | Sum $\min(t,W)$ over one-based query positions $t$. Inkling uses a 1,024-token window including self. Its 12 middle layers run three times, giving 40 local and eight global layer visits. |
| Pooled sparse | For pool size $p$ and token budget $B$, score $\lfloor t/p\rfloor$ complete pools and attend to $\min(B,p\lfloor t/p\rfloor)+(t\bmod p)$ tokens. Qwen4 and GLM-5.3-Flash use $p=4$ and $B=2048$. Count index projections and scores in forward only. GLM uses width 512 for both latent attention products. |
| DeltaNet and Kimi Delta Attention | Per token and value head, count three state contractions of $2d_kd_v$ FLOPs each for prediction, rank-one update and readout. Count their derivatives where needed. This counts the logical recurrence independently of kernel tiling. |

The estimate includes projection layers for gates and residual mixing, and
causal depthwise convolution products. It excludes lookups, scalar operations
such as normalization and softmax, sorting, padding, recomputation, optimizer
work and communication. These still contribute to elapsed time. The resulting
rate describes model work and can differ from hardware instruction counters.
