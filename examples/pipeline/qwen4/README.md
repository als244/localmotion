# Qwen4-35B-A3B fine-tuning

Train Qwen4 on FineWeb-Edu using one sequence per optimizer update. Choose a
variant with `QWEN_VARIANT`. All variants keep the frozen Engram table in the
checkpoint files and queue one batch ahead to overlap row reads with training.
Stage the checkpoint on the worker's local SSD and keep it available during training.
LocalMotion opens the files in place, so a path on shared storage sends row
reads to that filesystem.
[Workload settings](settings.py) · [Engram placement and host override](../../../packages/workloads/src/localmotion_workloads/models/families/qwen/qwen4moe/README.md#engram-placement-and-training)

| Variant | Sequence and global batch | Device / spill budget | Trainable weights |
| --- | ---: | ---: | --- |
| `lora-64k` (default) | 65,536 tokens | 24 / 112 GiB | Rank-32 LoRA, alpha 32, on attention, DeltaNet, routed experts and shared MLPs in all 40 blocks |
| `lora-200k` | 204,800 tokens | 75 / 200 GiB | Same rank-32 adapters in all 40 blocks |
| `lora-256k` | 262,144 tokens | 75 / 256 GiB | Same rank-32 adapters in all 40 blocks |
| `last-two-64k` | 65,536 tokens | 24 / 112 GiB | 39 tensors in decoder blocks 38 and 39, with MoE routers and sparse indexers frozen |
| `last-two-128k` | 131,072 tokens | 24 / 112 GiB | 39 tensors in decoder blocks 38 and 39, with MoE routers and sparse indexers frozen |

From the repository root, set `QWEN_CHECKPOINT` to the checkpoint directory
available to Build, data preparation and the training service. The default
is `models/Qwen4-35B-A3B`. Set `LOCALMOTION_TOKEN` for the service and
`LOCALMOTION_URL` if it runs somewhere other than `http://127.0.0.1:8000`.
The default variant writes to `runs/qwen4`. The others write to
`runs/qwen4-${QWEN_VARIANT}`. Set `LOCALMOTION_OUTPUT` to override the directory.
[Start a service](../../../docs/python/client.md#start-the-service)

| Phase | Input | Result |
| --- | --- | --- |
| [Build](build.py) | Text decoder, trainable selection and chunking options | Parameter summary and `builds.lm` |
| [Measure](measure.py) | Saved builds and the training GPU | `measurements.lm` |
| [Plan](plan.py) | Measurements, one sequence and the variant's device and spill budgets | `plans.lm`, `plans.html` |
| [Execute](execute.py) | Saved plan, checkpoint and tokenized documents | Per-update losses and times in `updates.jsonl`, plus `runtime.html` |

```bash
python -m examples.pipeline.qwen4.prepare_data
python -m examples.pipeline.qwen4.build
python -m examples.pipeline.qwen4.measure
python -m examples.pipeline.qwen4.plan
python -m examples.pipeline.qwen4.execute --profile
```

Data preparation reads the first shard of the FineWeb-Edu 10BT sample with
the checkpoint's `tokenizer-compat` tokenizer. It appends the text decoder's
document EOS, then writes up to 14 million tokens to `QWEN_DATA` (default
`data/fineweb-qwen4`). Execute takes consecutive fixed windows and
supervises every next token. [Data preparation](prepare_data.py) ·
[Pinned dataset](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/tree/87f09149ef4734204d70ed1d046ddc9ca3f2b8f9/sample/10BT)

To plan with different memory limits, pass them in GiB, for example
`python -m examples.pipeline.qwen4.plan --device-gib 22 --spill-gib 120`.
The same measurements can be used for each budget on that GPU.
The host spill budget caps the pinned pool. Allow additional host memory
for the service, staging buffers and the operating system's file cache.

The BF16 checkpoint stores 38.15 GiB of Engram weights. The planner budgets two
pinned buffers for rows and their indices. Together they take 528 MiB at 64K,
1,056 MiB at 128K and 2,112 MiB at 256K per worker. Measure times the GPU
gather with a populated cache. Execute also reads missing rows from the
checkpoint. Early updates can take longer while the OS file cache warms up.

All five benchmark runs use both pinned buffers. The main benchmark table
shows the throughput from each runtime trace for update 51. The 50 ordinary
updates are timed separately and include file reads.

A LoRA backward task can repeat the Engram lookup even when the stage
uses `save`. The Recompute percentage counts confirmed forward replay during
backward. Mixed and unclassified kernels appear separately in the timing details.
The [Recompute guide](../../../docs/python/advanced/occupancy.md#how-to-read-recompute)
explains how to read the timeline. The last-two-block variants run the frozen
prefix only once.

At 256K, the BF16 model requests 16 rows per token, or 4,194,304 rows per
lookup. The worker predicts row IDs from the next batch's tokens and document
boundaries, deduplicates them and fills the inactive buffer. The GPU can
read the active buffer directly throughout forward and recomputation.
Only the first lookup needs to wait if the next buffer is still filling.
The rows are 256 bytes each. Physical SSD traffic depends on which
file pages are already in memory.

## FP8 checkpoint

Set `QWEN_CHECKPOINT` before Build to run a variant with the
FP8 checkpoint. Use a separate output directory for each checkpoint and
variant. The variants use the same decoder, adapter targets, batch sizes,
and optimizer settings.

```bash
export QWEN_CHECKPOINT=/models/Qwen4-35B-A3B-FP8
export QWEN_VARIANT=last-two-64k
export LOCALMOTION_OUTPUT=runs/qwen4-fp8-last-two-64k
```

The frozen routed experts keep their E4M3 data and block scales. Their native
FP8 projections compute an activation scale for every 128 features of each row.
In the last-two-block variants, the trainable banks in blocks 38 and 39 use BF16
compute weights by default. The 19.07 GiB frozen Engram table stays in FP8
on disk and in the row cache. [Checkpoint formats and precision options](../../../packages/workloads/src/localmotion_workloads/models/families/qwen/qwen4moe/README.md#checkpoint-precision)

## Parameter summary

Build prints the workload before capturing its first candidate. To inspect it separately on CPU, run this from the repository root. [Parameter inspection](../../../docs/python/advanced/build/trainable-parameters.md#inspect-a-workload-on-cpu)

```python
from localmotion import parameter_summary
from examples.pipeline.qwen4.settings import workload

print(parameter_summary(workload()))
```

Excerpt from the benchmark workload with `QWEN_VARIANT=lora-64k`.

```text
Model  localmotion/qwen4moe@1
Parameters  56,071,517,312 total | 553,451,520 trainable | 55,518,065,792 frozen
Model compute dtype  bfloat16
LoRA  rank=32, alpha=32, routed_experts=shared_outer, shared_experts=True, split_projections=True
Optimizer  mlops/adamw@1
Optimizer precision  gradient_dtype=bfloat16, master_dtype=bfloat16, opt_state_dtype=bfloat16
Optimizer rounding  opt_state_rounding=stochastic, parameter_rounding=stochastic
Optimizer settings  maximize=false
Optimizer defaults per update  beta1=0.9, beta2=0.999, eps=1e-08, lr=0.001, weight_decay=0.01

Trainable (520 tensors)
     Elements  Dtype     Shape            Name
    5,242,880  bfloat16  (1, 64, 2048)    blocks.[0-39].moe.experts.lora_gate_up_a
  …

Frozen (872 tensors)
        Elements  Dtype     Shape              Name
         327,680  bfloat16  (8192,)            blocks.[0-39].attn_hyper_connection.hc_norm.weight
  …
```

All variants use the chunked language-model output head. For this
checkpoint's 248,320-token vocabulary, the fused cross-entropy operator
processes 512 token positions at a time. Each BF16 logits block occupies
242.5 MiB at every sequence length. This chunk size is independent of the
projection, MoE and DeltaNet head-group settings. The head computes the
hidden-state gradient in forward and saves it for backward. At 256K, that
BF16 gradient occupies 1 GiB. The last stage can still replay the projection
that feeds stream mixing.

## Projection and MoE chunk sizes

Every variant builds four candidates by default. Build compares full
projections and 8,192-token projection chunks, each with 32,768-token
routed-expert chunks and two [retention policies](../../../docs/python/advanced/build/stage-policies.md),
`cost-input` and `cost-attention`. Plan chooses a form per stage and selects
the fastest predicted schedule that fits both budgets.

| Policy | Save form | Recompute form |
| --- | --- | --- |
| `cost-input` | Choose what to keep by cost | Recompute from inputs |
| `cost-attention` | Choose what to keep by cost | Keep attention outputs |

Both policies keep the sparse block selections, log-sum-exp values and
fused head gradients needed for backward. The optional `attention-input`
policy keeps attention outputs in the save form and recomputes from inputs
in the recompute form.

The projection and expert settings are independent. For BF16 softmax
routing, both base and LoRA experts process the requested number of token
rows per chunk in forward and backward. Counts and router probability
sums add across chunks before the balancing loss is computed.

To change the search, pass the desired values to Build before Measure.
A zero leaves that part of the computation unchunked. For example, this
command adds unchunked experts and 8,192-token expert chunks.

```bash
python -m examples.pipeline.qwen4.build --moe-chunks 0 8192 32768
```

To build a single candidate, pass one value for each option. For example,
`--projection-chunks 8192 --moe-chunks 0 --retention cost-input` chunks
the projections and keeps the routed experts at full length. Sparse
attention and DeltaNet see the full sequence in each build. DeltaNet
head grouping is off.
[Chunking options](../../../docs/python/advanced/build/chunking.md)

The tables show predicted seconds per update. **Bold** marks the selected
plan. A dash means the saved plans have no schedule for that combination.
Workspace is the largest measured task workspace, shown as a range when
policies differ.

## 64K LoRA

All candidates add a stage boundary before block 1's attention hyper-connection.

Execute uses a constant learning rate of 0.00001 and AdamW with BF16
gradients, master parameters and moments, with stochastic rounding for
parameter and moment updates. With `--profile`, the service captures updates 52 and 53
in `nsys/rank-0.nsys-rep`. Pass `--export-weights PATH` to save the trained
adapters. [Profiler captures](../../../docs/python/advanced/service-client.md#runtime-tracing-and-profiler-captures)

### RTX 5090 benchmark

| Projection | MoE | Task workspace | `cost-input` | `cost-attention` |
| ---: | ---: | ---: | ---: | ---: |
| Full | 32K | 12.59 GiB | **13.789 s** | — |
| 8K | 32K | 12.64 GiB | 13.991 s | — |

The selected `cost-input` plan predicted 13.79 seconds per update, including
0.07 seconds between compute tasks (0.54%) and 3.59 seconds of confirmed forward replay (26.04%).
The plan used up to 23.68 GiB on device and 108.68 GiB in host spill.

Fifty ordinary updates processed 3,276,800 target tokens in 699.57 seconds,
averaging 4,684 tokens/s or 13.99 seconds per update.
Update 51 ran at **4,704 tokens/s** in the runtime trace (13.93 seconds), including
0.13 seconds outside compute tasks (0.91%) and 3.67 seconds of confirmed forward replay (26.35%).
[Plan](https://localmotion.readthedocs.io/en/latest/reports/qwen4-35b-a3b-64k/plans.html) · [Runtime](https://localmotion.readthedocs.io/en/latest/reports/qwen4-35b-a3b-64k/runtime.html)

## 200K LoRA

Train rank-32 adapters (alpha 32) on one H100 with the BF16 checkpoint.
Each AdamW update processes one 204,800-token sequence. This variant uses
the same stage boundaries and Build options as 64K LoRA.
Plan defaults to 75 GiB on device and 200 GiB of host spill.

```bash
export QWEN_VARIANT=lora-200k
python -m examples.pipeline.qwen4.build
python -m examples.pipeline.qwen4.measure
python -m examples.pipeline.qwen4.plan
python -m examples.pipeline.qwen4.execute --profile
```

The 50 ordinary updates, one traced update and two profiler updates require
10,854,401 token IDs.

## 256K LoRA

Train the same rank-32 adapters on one H100 with a single 262,144-token
sequence per update. Plan defaults to 75 GiB on device and 256 GiB of host
spill.

The full run with `--profile` needs 13,893,633 token IDs. If your corpus
was prepared with the earlier 11-million-token limit, set `QWEN_DATA` to
a fresh directory and run `python -m examples.pipeline.qwen4.prepare_data`.

```bash
export QWEN_VARIANT=lora-256k
python -m examples.pipeline.qwen4.build
python -m examples.pipeline.qwen4.measure
python -m examples.pipeline.qwen4.plan
python -m examples.pipeline.qwen4.execute --profile
```

| Projection | MoE | Task workspace | `cost-input` | `cost-attention` |
| ---: | ---: | ---: | ---: | ---: |
| Full | 32K | 47.44 GiB | 30.847 s | **29.095 s** |
| 8K | 32K | 47.44 GiB | 33.519 s | 30.977 s |

The selected `cost-attention` plan predicted 29.10 seconds per update, including
0.74 seconds between compute tasks (2.56%) and 5.13 seconds of confirmed forward replay (17.64%).
The plan used up to 74.08 GiB on device and 246.15 GiB in host spill.

Fifty ordinary updates processed 13,107,200 target tokens in 1,358.17 seconds,
averaging 9,651 tokens/s or 27.16 seconds per update.
Update 51 ran at **9,472 tokens/s** in the runtime trace (27.68 seconds), including
0.86 seconds outside compute tasks (3.12%) and 5.23 seconds of confirmed forward replay (18.91%).
[Plan](https://localmotion.readthedocs.io/en/latest/reports/qwen4-35b-a3b-256k-h100/plans.html) · [Runtime](https://localmotion.readthedocs.io/en/latest/reports/qwen4-35b-a3b-256k-h100/runtime.html)

## 64K last two blocks

Set the variant for all four phases. One 65,536-token sequence supplies the
global batch. The prepared corpus can be reused across variants.

```bash
export QWEN_VARIANT=last-two-64k
python -m examples.pipeline.qwen4.build
python -m examples.pipeline.qwen4.measure
python -m examples.pipeline.qwen4.plan
python -m examples.pipeline.qwen4.execute
```

AdamW updates 20 parameter tensors in block 38 (850,643,136 scalars) and 19
in block 39 (844,188,160 scalars). Both blocks train their routed experts,
shared experts (including their gates), and hyper-connections. All 40 MoE
router projections stay frozen. Block 38 also trains its DeltaNet mixer, and block 39
trains its attention projections and query/key norms. The three weights in
block 39's separate indexer choose integer top-k block IDs. Cross-entropy
has no gradient through that choice. The workload explicitly freezes all 30
indexer tensors across the decoder, along with the prefix, Engram, final norm
and language-model head.

Build prints the following counts. Model compute uses BF16. AdamW accumulates
gradients and stores its master weights and moments in FP32.

```text
Parameters  55,518,065,792 total | 1,694,831,296 trainable | 53,823,234,496 frozen
```

Both last-two-block variants use the same parameters, optimizer and 0.00001
learning rate. Stage boundaries separate the mixers and hyper-connections
and split the trainable blocks around their large attention and expert
computations. Sparse attention and DeltaNet operate on the full sequence
with head grouping off.

### RTX 5090 benchmark

| Projection | MoE | Task workspace | `cost-input` | `cost-attention` |
| ---: | ---: | ---: | ---: | ---: |
| Full | 32K | 7.91 GiB | **5.307 s** | 5.375 s |
| 8K | 32K | 9.45 GiB | 5.570 s | 5.558 s |

The selected `cost-input` plan predicted 5.31 seconds per update, including
0.47 seconds between compute tasks (8.88%) and 0.15 seconds of confirmed forward replay (2.87%).
The plan used up to 23.99 GiB on device and 88.47 GiB in host spill.

Fifty ordinary updates processed 3,276,800 target tokens in 271.92 seconds,
averaging 12,051 tokens/s or 5.44 seconds per update.
Update 51 ran at **12,164 tokens/s** in the runtime trace (5.39 seconds), including
0.48 seconds outside compute tasks (8.85%) and 0.15 seconds of confirmed forward replay (2.86%).
[Plan](https://localmotion.readthedocs.io/en/latest/reports/qwen4-35b-a3b-last-two-64k/plans.html) · [Runtime](https://localmotion.readthedocs.io/en/latest/reports/qwen4-35b-a3b-last-two-64k/runtime.html)

## 128K last two blocks

Set `QWEN_VARIANT=last-two-128k` and run Build, Measure, Plan and Execute as
above. The global batch is one 131,072-token sequence. Fifty ordinary updates
and one traced update require 6,684,673 token IDs. The prepared
corpus also covers the two optional profiler updates.

### RTX 5090 benchmark

| Projection | MoE | Task workspace | `cost-input` | `cost-attention` |
| ---: | ---: | ---: | ---: | ---: |
| Full | 32K | 15.10 GiB | **10.693 s** | 10.751 s |
| 8K | 32K | 15.10 GiB | 11.014 s | 11.113 s |

The selected `cost-input` plan predicted 10.69 seconds per update, including
0.99 seconds between compute tasks (9.30%) and 0.22 seconds of confirmed forward replay (2.04%).
The plan used up to 23.97 GiB on device and 104.79 GiB in host spill.

Fifty ordinary updates processed 6,553,600 target tokens in 544.18 seconds,
averaging 12,043 tokens/s or 10.88 seconds per update.
Update 51 ran at **12,197 tokens/s** in the runtime trace (10.75 seconds), including
0.98 seconds outside compute tasks (9.10%) and 0.22 seconds of confirmed forward replay (2.02%).
[Plan](https://localmotion.readthedocs.io/en/latest/reports/qwen4-35b-a3b-last-two-128k/plans.html) · [Runtime](https://localmotion.readthedocs.io/en/latest/reports/qwen4-35b-a3b-last-two-128k/runtime.html)

### H100 benchmark

This run used one H100 with a 24 GiB device budget and a 112 GiB host
spill budget. Build compared the same four candidates as on the RTX 5090.

| Projection | MoE | Task workspace | `cost-input` | `cost-attention` |
| ---: | ---: | ---: | ---: | ---: |
| Full | 32K | 15.11 GiB | **5.640 s** | 6.876 s |
| 8K | 32K | 15.11 GiB | 5.881 s | 6.296 s |

The selected `cost-input` plan predicted 5.64 seconds per update, including
0.85 seconds between compute tasks (15.05%) and 0.14 seconds of confirmed forward replay (2.51%).
The plan used up to 23.91 GiB on device and 110.79 GiB in host spill.

Fifty ordinary updates processed 6,553,600 target tokens in 280.30 seconds,
averaging 23,381 tokens/s or 5.61 seconds per update.
Update 51 ran at **24,045 tokens/s** in the runtime trace (5.45 seconds), including
0.93 seconds outside compute tasks (17.08%) and 0.12 seconds of confirmed forward replay (2.21%).
[Plan](https://localmotion.readthedocs.io/en/latest/reports/qwen4-35b-a3b-last-two-128k-h100/plans.html) · [Runtime](https://localmotion.readthedocs.io/en/latest/reports/qwen4-35b-a3b-last-two-128k-h100/runtime.html)

## Predict performance across memory budgets

After Measure, run the [Memory example](../../advanced/memory_report.py) on CPU.
It calls `localmotion.write_memory_report` and writes `memory.html` beside the
measurements. The command uses the default 64K LoRA variant. For another variant, change the directory, update size and budgets together.

```bash
python -m examples.advanced.memory_report "runs/qwen4/measurements.lm" \
    --tokens-per-update 65536 --device-gib 20 22 24 28 32 --spill-gib 112
```

To compare global batches or save executable winners, see the
[offline sweep guide](../../../docs/python/advanced/offline-sweeps.md).
