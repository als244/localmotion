# Qwen4-35B-A3B fine-tuning

Train Qwen4 on FineWeb-Edu using one sequence per optimizer update. Choose a
variant with `QWEN_VARIANT`. All variants keep the frozen Engram table in the
checkpoint files and use about 64 MiB of pinned spill per worker to cache rows.
Place the checkpoint on a local SSD and keep it available during training.
[Workload settings](settings.py) · [Engram placement and host override](../../../packages/workloads/src/localmotion_workloads/models/families/qwen/qwen4moe/README.md#engram-placement-and-training)

| Variant | Sequence and global batch | Device / spill budget | Trainable weights |
| --- | ---: | ---: | --- |
| `lora-64k` (default) | 65,536 tokens | 24 / 160 GiB | Rank-32 LoRA, alpha 32, on attention, DeltaNet, routed experts and shared MLPs in all 40 blocks |
| `lora-200k` | 204,800 tokens | 75 / 256 GiB | Same rank-32 adapters in all 40 blocks |
| `last-two-64k` | 65,536 tokens | 24 / 160 GiB | 39 tensors in decoder blocks 38 and 39, with MoE routers and sparse indexers frozen |
| `last-two-128k` | 131,072 tokens | 24 / 160 GiB | 39 tensors in decoder blocks 38 and 39, with MoE routers and sparse indexers frozen |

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
document EOS, then writes up to eleven million tokens to `QWEN_DATA` (default
`data/fineweb-qwen4`). Execute takes consecutive fixed windows and
supervises every next token. [Data preparation](prepare_data.py) ·
[Pinned dataset](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/tree/87f09149ef4734204d70ed1d046ddc9ca3f2b8f9/sample/10BT)

To plan with different memory limits, pass them in GiB, for example
`python -m examples.pipeline.qwen4.plan --device-gib 22 --spill-gib 120`.
The same measurements can be used for each budget on that GPU.

The BF16 checkpoint stores 38.15 GiB of Engram weights. The pinned row
cache saves about 38.09 GiB of spill compared with keeping the full table
in host memory. Measure times the GPU gather with a populated cache.
Execute also reads missing rows from the checkpoint. Early updates can
take longer while the OS file cache warms up. The 50-update averages
include those reads. The main benchmark table uses the trace for update 51.

The reports count recomputation of entire stages. Even when that count is
zero, a compiled LoRA backward task can repeat the Engram lookup internally.
The last-two-block variants run the frozen prefix only once.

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

## 64K LoRA

At 64K, Build compares two LoRA candidates by default. The first runs projections and routed experts
on all 65,536 tokens at once. The second runs both in chunks of 8,192 tokens.
To also measure 32,768-token expert chunks with 8,192-token projections, run
`python -m examples.pipeline.qwen4.build --moe-chunks 8192 32768` in the Build
phase. Sparse attention and DeltaNet see the full sequence in each build.
DeltaNet head grouping is off. All candidates retain attention inputs and add a stage
boundary before block 1's attention hyper-connection. [Chunking options](../../../docs/python/advanced/build/chunking.md)

Execute uses a constant learning rate of 0.00001 and AdamW with BF16
gradients, master parameters and moments, with stochastic rounding for
parameter and moment updates. With `--profile`, the service captures updates 52 and 53
in `nsys/rank-0.nsys-rep`. Pass `--export-weights PATH` to save the trained
adapters. [Profiler captures](../../../docs/python/advanced/service-client.md#runtime-tracing-and-profiler-captures)

### RTX 5090 benchmark

Build included the optional 32,768-token expert chunk.

| Projection chunk | MoE chunk | Largest measured task workspace | Plan at 24 GiB |
| ---: | ---: | ---: | --- |
| Full sequence | Full sequence | 15.33 GiB | The planner found no schedule within the 24 GiB device and 160 GiB spill budgets. |
| 8,192 tokens | 8,192 tokens | 11.87 GiB | Selected. Predicted 16.62 s per update. |
| 8,192 tokens | 32,768 tokens | 16.86 GiB | Predicted 20.72 s per update. |

The selected plan predicted 16.62 seconds per update, including
0.08 seconds between compute tasks (0.50%) and zero stage recomputation.
It peaked at 23.70 GiB on device and 111.72 GiB in host spill.

Fifty ordinary updates processed 3,276,800 target tokens in 879.91 seconds,
averaging 3,724 tokens/s or 17.60 seconds per update.
Update 51 ran at **3,812 tokens/s** in the runtime trace (17.19 seconds), including
0.10 seconds outside compute tasks (0.59%) and zero stage recomputation.
[Plan](https://localmotion.readthedocs.io/en/latest/reports/qwen4-35b-a3b-64k/plans.html) · [Runtime](https://localmotion.readthedocs.io/en/latest/reports/qwen4-35b-a3b-64k/runtime.html)

## 200K LoRA

Train rank-32 adapters (alpha 32) on one H100 with the BF16 checkpoint.
Each AdamW update processes one 204,800-token sequence. The variant uses
8,192-token projection chunks, 32,768-token routed-expert chunks, and the
same stage boundaries and attention-input retention as 64K LoRA.
Plan defaults to 75 GiB on device and 256 GiB of host spill.

```bash
export QWEN_VARIANT=lora-200k
python -m examples.pipeline.qwen4.build
python -m examples.pipeline.qwen4.measure
python -m examples.pipeline.qwen4.plan
python -m examples.pipeline.qwen4.execute --profile
```

The 50 ordinary updates, one traced update and two profiler updates require
10,854,401 token IDs. If your existing corpus was prepared with the older
seven-million-token limit, set `QWEN_DATA` to a fresh directory and run
`python -m examples.pipeline.qwen4.prepare_data` before Execute.

The selected plan predicted 31.87 seconds per update with zero stage recomputation.
It peaked at 73.93 GiB on device and 194.44 GiB in host spill.

Fifty ordinary updates processed 10,240,000 target tokens in 1,627.44 seconds,
averaging 6,292 tokens/s or 32.55 seconds per update.
Update 51 ran at **6,389 tokens/s** in the runtime trace (32.05 seconds).
[Plan](https://localmotion.readthedocs.io/en/latest/reports/qwen4-35b-a3b-200k-h100/plans.html) · [Runtime](https://localmotion.readthedocs.io/en/latest/reports/qwen4-35b-a3b-200k-h100/runtime.html)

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

Build included the optional 32,768-token expert chunk.

| Projection chunk | MoE chunk | Largest measured task workspace | Plan at 24 GiB |
| ---: | ---: | ---: | --- |
| Full sequence | Full sequence | 9.05 GiB | Selected. Predicted 5.98 s per update. |
| 8,192 tokens | 8,192 tokens | 8.63 GiB | Predicted 6.71 s per update. |
| 8,192 tokens | 32,768 tokens | 8.63 GiB | Predicted 6.71 s per update. |
| 1,024 tokens | 1,024 tokens | 8.63 GiB | Predicted 6.74 s per update. |

The selected plan predicted 5.98 seconds per update, including
0.53 seconds between compute tasks (8.88%) and zero stage recomputation.
It peaked at 23.85 GiB on device and 89.27 GiB in host spill.

Fifty ordinary updates processed 3,276,800 target tokens in 312.47 seconds,
averaging 10,487 tokens/s or 6.25 seconds per update.
Update 51 ran at **10,541 tokens/s** in the runtime trace (6.22 seconds), including
0.49 seconds outside compute tasks (7.84%) and zero stage recomputation.
[Plan](https://localmotion.readthedocs.io/en/latest/reports/qwen4-35b-a3b-last-two-64k/plans.html) · [Runtime](https://localmotion.readthedocs.io/en/latest/reports/qwen4-35b-a3b-last-two-64k/runtime.html)

## 128K last two blocks

Set `QWEN_VARIANT=last-two-128k` and run Build, Measure, Plan and Execute as
above. The global batch is one 131,072-token sequence. Fifty ordinary updates
and one traced update require 6,684,673 token IDs. The prepared
corpus also covers the two optional profiler updates.

### RTX 5090 benchmark

Build included the optional 32,768-token expert chunk.

| Projection chunk | MoE chunk | Largest measured task workspace | Plan at 24 GiB |
| ---: | ---: | ---: | --- |
| 8,192 tokens | 8,192 tokens | 15.10 GiB | Predicted 13.85 s per update. |
| 8,192 tokens | 32,768 tokens | 15.10 GiB | Selected. Predicted 13.85 s per update. |
| 1,024 tokens | 1,024 tokens | 15.10 GiB | Predicted 14.00 s per update. |

The selected plan predicted 13.85 seconds per update, including
1.16 seconds between compute tasks (8.36%) and zero stage recomputation.
The 8,192- and 32,768-token expert chunks had the same predicted step time. Execute used the 32,768-token expert chunk.
It peaked at 23.31 GiB on device and 105.28 GiB in host spill.

Fifty ordinary updates processed 6,553,600 target tokens in 734.67 seconds,
averaging 8,920 tokens/s or 14.69 seconds per update.
Update 51 ran at **9,217 tokens/s** in the runtime trace (14.22 seconds), including
1.15 seconds outside compute tasks (8.11%) and zero stage recomputation.
[Plan](https://localmotion.readthedocs.io/en/latest/reports/qwen4-35b-a3b-last-two-128k/plans.html) · [Runtime](https://localmotion.readthedocs.io/en/latest/reports/qwen4-35b-a3b-last-two-128k/runtime.html)

### H100 benchmark

Use `QWEN_VARIANT=last-two-128k` and pass `--moe-chunks 8192 32768` to Build.
This run used one H100 with a 24 GiB device budget and a 160 GiB host spill budget.

| Projection chunk | MoE chunk | Largest measured task workspace | Plan at 24 GiB |
| ---: | ---: | ---: | --- |
| 8,192 tokens | 8,192 tokens | 15.11 GiB | Predicted 7.60 s per update. |
| 8,192 tokens | 32,768 tokens | 15.11 GiB | Selected. Predicted 7.60 s per update. |
| 1,024 tokens | 1,024 tokens | 15.11 GiB | Predicted 13.01 s per update. |

The selected plan predicted 7.60 seconds per update, including
0.73 seconds between compute tasks (9.55%) and zero stage recomputation.
The 8,192- and 32,768-token expert chunks had the same predicted step time. Execute used the 32,768-token expert chunk.
It peaked at 23.79 GiB on device and 97.28 GiB in host spill.

Fifty ordinary updates processed 6,553,600 target tokens in 387.05 seconds,
averaging 16,932 tokens/s or 7.74 seconds per update.
Update 51 ran at **17,030 tokens/s** in the runtime trace (7.70 seconds), including
0.74 seconds outside compute tasks (9.61%) and zero stage recomputation.
[Plan](https://localmotion.readthedocs.io/en/latest/reports/qwen4-35b-a3b-last-two-128k-h100/plans.html) · [Runtime](https://localmotion.readthedocs.io/en/latest/reports/qwen4-35b-a3b-last-two-128k-h100/runtime.html)
