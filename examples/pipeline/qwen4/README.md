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
projection, MoE and DeltaNet head-group settings.

## Projection and MoE chunk sizes

For 64K LoRA and both last-two-block variants, Build compares all six
combinations of projection chunks (full sequence or 8,192 tokens) and MoE
chunks (full sequence, 8,192 or 32,768 tokens). A zero leaves that part of
the computation unchunked. To reproduce the full comparison explicitly, run

```bash
python -m examples.pipeline.qwen4.build --projection-chunks 0 8192 --moe-chunks 0 8192 32768
```

To build a single candidate, pass one value for each option. For example,
`--projection-chunks 8192 --moe-chunks 0` chunks the projections and
keeps the routed experts at full length. Sparse attention and DeltaNet see
the full sequence in each build. DeltaNet head grouping is off.
[Chunking options](../../../docs/python/advanced/build/chunking.md)

## 64K LoRA

All candidates retain attention inputs and add a stage boundary before
block 1's attention hyper-connection.

Execute uses a constant learning rate of 0.00001 and AdamW with BF16
gradients, master parameters and moments, with stochastic rounding for
parameter and moment updates. With `--profile`, the service captures updates 52 and 53
in `nsys/rank-0.nsys-rep`. Pass `--export-weights PATH` to save the trained
adapters. [Profiler captures](../../../docs/python/advanced/service-client.md#runtime-tracing-and-profiler-captures)

### RTX 5090 benchmark

| Projection chunk | MoE chunk | Largest measured task workspace | Plan at 24 GiB |
| ---: | ---: | ---: | --- |
| Full sequence | Full sequence | 15.33 GiB | The planner found no schedule within the device and spill budgets. |
| Full sequence | 8,192 tokens | 11.87 GiB | Predicted 14.54 s per update. |
| Full sequence | 32,768 tokens | 12.59 GiB | Selected. Predicted 14.34 s per update. |
| 8,192 tokens | Full sequence | 15.65 GiB | Predicted 17.03 s per update. |
| 8,192 tokens | 8,192 tokens | 11.87 GiB | Predicted 14.78 s per update. |
| 8,192 tokens | 32,768 tokens | 12.64 GiB | Predicted 14.57 s per update. |

The selected plan predicted 14.34 seconds per update, including
0.25 seconds between compute tasks (1.72%) and 3.96 seconds of confirmed forward replay (27.59%).
The plan used up to 23.68 GiB on device and 111.68 GiB in host spill.

Fifty ordinary updates processed 3,276,800 target tokens in 726.18 seconds,
averaging 4,512 tokens/s or 14.52 seconds per update.
Update 51 ran at **4,441 tokens/s** in the runtime trace (14.76 seconds), including
0.30 seconds outside compute tasks (2.06%) and 4.03 seconds of confirmed forward replay (27.34%).
[Plan](https://localmotion.readthedocs.io/en/latest/reports/qwen4-35b-a3b-64k/plans.html) · [Runtime](https://localmotion.readthedocs.io/en/latest/reports/qwen4-35b-a3b-64k/runtime.html)

## 200K LoRA

Train rank-32 adapters (alpha 32) on one H100 with the BF16 checkpoint.
Each AdamW update processes one 204,800-token sequence. The variant uses
8,192-token projection chunks, 32,768-token routed-expert chunks, and the
same stage boundaries and attention-input retention as 64K LoRA.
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
sequence per update. Build uses 8,192-token projection chunks and
32,768-token routed-expert chunks. Plan defaults to 75 GiB on device
and 256 GiB of host spill.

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

| Projection chunk | MoE chunk | Largest measured task workspace | Plan at 75 GiB |
| ---: | ---: | ---: | --- |
| 8,192 tokens | 32,768 tokens | 47.44 GiB | Selected. Predicted 30.94 s per update. |

The selected plan predicted 30.94 seconds per update, including
0.73 seconds between compute tasks (2.37%) and 5.98 seconds of confirmed forward replay (19.32%).
The plan used up to 74.99 GiB on device and 246.15 GiB in host spill.

Fifty ordinary updates processed 13,107,200 target tokens in 1,456.55 seconds,
averaging 8,999 tokens/s or 29.13 seconds per update.
Update 51 ran at **9,095 tokens/s** in the runtime trace (28.82 seconds), including
0.85 seconds outside compute tasks (2.96%) and 6.14 seconds of confirmed forward replay (21.29%).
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

| Projection chunk | MoE chunk | Largest measured task workspace | Plan at 24 GiB |
| ---: | ---: | ---: | --- |
| Full sequence | Full sequence | 9.05 GiB | Selected. Predicted 5.93 s per update. |
| Full sequence | 8,192 tokens | 8.63 GiB | Predicted 5.94 s per update. |
| Full sequence | 32,768 tokens | 8.63 GiB | Predicted 5.94 s per update. |
| 8,192 tokens | Full sequence | 8.63 GiB | Predicted 6.08 s per update. |
| 8,192 tokens | 8,192 tokens | 8.63 GiB | Predicted 6.08 s per update. |
| 8,192 tokens | 32,768 tokens | 8.63 GiB | Predicted 6.08 s per update. |

The selected plan predicted 5.93 seconds per update, including
0.50 seconds between compute tasks (8.50%) and 0.81 seconds of confirmed forward replay (13.63%).
The plan used up to 23.60 GiB on device and 88.47 GiB in host spill.

Fifty ordinary updates processed 3,276,800 target tokens in 303.61 seconds,
averaging 10,793 tokens/s or 6.07 seconds per update.
Update 51 ran at **10,881 tokens/s** in the runtime trace (6.02 seconds), including
0.51 seconds outside compute tasks (8.47%) and 0.82 seconds of confirmed forward replay (13.68%).
[Plan](https://localmotion.readthedocs.io/en/latest/reports/qwen4-35b-a3b-last-two-64k/plans.html) · [Runtime](https://localmotion.readthedocs.io/en/latest/reports/qwen4-35b-a3b-last-two-64k/runtime.html)

## 128K last two blocks

Set `QWEN_VARIANT=last-two-128k` and run Build, Measure, Plan and Execute as
above. The global batch is one 131,072-token sequence. Fifty ordinary updates
and one traced update require 6,684,673 token IDs. The prepared
corpus also covers the two optional profiler updates.

### RTX 5090 benchmark

| Projection chunk | MoE chunk | Largest measured task workspace | Plan at 24 GiB |
| ---: | ---: | ---: | --- |
| Full sequence | Full sequence | 18.10 GiB | Selected. Predicted 12.14 s per update. |
| Full sequence | 8,192 tokens | 15.10 GiB | Predicted 12.43 s per update. |
| Full sequence | 32,768 tokens | 15.10 GiB | Predicted 12.43 s per update. |
| 8,192 tokens | Full sequence | 15.10 GiB | Predicted 12.20 s per update. |
| 8,192 tokens | 8,192 tokens | 15.10 GiB | Predicted 12.20 s per update. |
| 8,192 tokens | 32,768 tokens | 15.10 GiB | Predicted 12.20 s per update. |

The selected plan predicted 12.14 seconds per update, including
1.41 seconds between compute tasks (11.65%) and 1.53 seconds of confirmed forward replay (12.60%).
The plan used up to 23.80 GiB on device and 104.25 GiB in host spill.

Fifty ordinary updates processed 6,553,600 target tokens in 622.55 seconds,
averaging 10,527 tokens/s or 12.45 seconds per update.
Update 51 ran at **10,631 tokens/s** in the runtime trace (12.33 seconds), including
1.45 seconds outside compute tasks (11.78%) and 1.56 seconds of confirmed forward replay (12.62%).
[Plan](https://localmotion.readthedocs.io/en/latest/reports/qwen4-35b-a3b-last-two-128k/plans.html) · [Runtime](https://localmotion.readthedocs.io/en/latest/reports/qwen4-35b-a3b-last-two-128k/runtime.html)

### H100 benchmark

This run used one H100 with a 24 GiB device budget and a 112 GiB host
spill budget. Build compared the same six chunk combinations as on the RTX 5090.

| Projection chunk | MoE chunk | Largest measured task workspace | Plan at 24 GiB |
| ---: | ---: | ---: | --- |
| Full sequence | Full sequence | 18.11 GiB | The planner found no schedule within the device and spill budgets. |
| Full sequence | 8,192 tokens | 15.11 GiB | Selected. Predicted 6.12 s per update. |
| Full sequence | 32,768 tokens | 15.11 GiB | Predicted 6.12 s per update. |
| 8,192 tokens | Full sequence | 15.11 GiB | Predicted 6.13 s per update. |
| 8,192 tokens | 8,192 tokens | 15.11 GiB | Predicted 6.13 s per update. |
| 8,192 tokens | 32,768 tokens | 15.11 GiB | Predicted 6.13 s per update. |

The selected plan predicted 6.12 seconds per update, including
0.94 seconds between compute tasks (15.37%) and 0.58 seconds of confirmed forward replay (9.43%).
The plan used up to 23.49 GiB on device and 106.25 GiB in host spill.

Fifty ordinary updates processed 6,553,600 target tokens in 304.30 seconds,
averaging 21,537 tokens/s or 6.09 seconds per update.
Update 51 ran at **22,241 tokens/s** in the runtime trace (5.89 seconds), including
0.97 seconds outside compute tasks (16.46%) and 0.59 seconds of confirmed forward replay (9.95%).
[Plan](https://localmotion.readthedocs.io/en/latest/reports/qwen4-35b-a3b-last-two-128k-h100/plans.html) · [Runtime](https://localmotion.readthedocs.io/en/latest/reports/qwen4-35b-a3b-last-two-128k-h100/runtime.html)
