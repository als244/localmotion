# Qwen4-35B-A3B fine-tuning

Train Qwen4 on FineWeb-Edu using one sequence per optimizer update. Choose a
variant with `QWEN_VARIANT`. Each keeps the frozen Engram table in pinned host
memory. [Workload settings](settings.py)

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
compute weights by default. The frozen Engram table occupies 19.07 GiB of
mapped host memory. [Checkpoint formats and precision options](../../../packages/workloads/src/localmotion_workloads/models/families/qwen/qwen4moe/README.md#checkpoint-precision)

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
parameter and moment updates. Execute prints the average rate across 50
ordinary updates. The benchmark table uses the throughput in the runtime
report for update 51. With `--profile`, the service captures updates 52 and 53
in `nsys/rank-0.nsys-rep`. Pass `--export-weights PATH` to save the trained
adapters. [Profiler captures](../../../docs/python/advanced/service-client.md#runtime-tracing-and-profiler-captures)

### RTX 5090 benchmark

Build included the optional 32,768-token expert chunk.

| Projection chunk | MoE chunk | Largest measured task workspace | Plan at 24 GiB |
| ---: | ---: | ---: | --- |
| Full sequence | Full sequence | 19.01 GiB | One task needed 4.76 GiB for inputs and outputs with 4.42 GiB available. |
| 8,192 tokens | 8,192 tokens | 11.92 GiB | Selected. Predicted 17.35 s per update. |
| 8,192 tokens | 32,768 tokens | 17.43 GiB | The planner found no schedule within the 24 GiB device and 160 GiB spill budgets. |

The selected plan predicted 17.35 seconds per update, including
0.10 seconds between compute tasks (0.59%) and zero stage recomputation.
It peaked at 23.97 GiB on device and 156.18 GiB in host spill.
The 38.15 GiB Engram table stayed in mapped host memory.

Fifty ordinary updates processed 3,276,800 target tokens in 881.81 seconds,
averaging 3,716 tokens/s or 17.64 seconds per update.
Update 51 ran at **3,722 tokens/s** in the runtime trace (17.61 seconds), including
0.10 seconds outside compute tasks (0.57%) and zero stage recomputation.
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

The 45-stage plan predicted 32.22 seconds per update with zero stage
recomputation. Its execution pool peaked at 72.17 GiB and its host spill
pool at 236.76 GiB, including the 38.15 GiB frozen Engram table. Update 51
processed 204,800 tokens in 31.31 seconds, or **6,541 tokens/s**.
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
| Full sequence | Full sequence | 9.05 GiB | Selected. Predicted 5.94 s per update. |
| 8,192 tokens | 8,192 tokens | 8.63 GiB | Predicted 6.66 s per update. |
| 8,192 tokens | 32,768 tokens | 8.63 GiB | Predicted 6.66 s per update. |
| 1,024 tokens | 1,024 tokens | 8.63 GiB | Predicted 6.67 s per update. |

The selected plan predicted 5.94 seconds per update, including
0.50 seconds between compute tasks (8.46%) and zero stage recomputation.
It peaked at 23.57 GiB on device and 127.10 GiB in host spill.
The 38.15 GiB Engram table stayed in mapped host memory.

Fifty ordinary updates processed 3,276,800 target tokens in 308.35 seconds,
averaging 10,627 tokens/s or 6.17 seconds per update.
Update 51 ran at **10,836 tokens/s** in the runtime trace (6.05 seconds), including
0.50 seconds outside compute tasks (8.20%) and zero stage recomputation.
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
| 8,192 tokens | 8,192 tokens | 15.10 GiB | Predicted 13.81 s per update. |
| 8,192 tokens | 32,768 tokens | 15.10 GiB | Selected. Predicted 13.81 s per update. |
| 1,024 tokens | 1,024 tokens | 15.10 GiB | Predicted 13.92 s per update. |

The selected plan predicted 13.81 seconds per update, including
1.14 seconds between compute tasks (8.28%) and zero stage recomputation.
The 8,192- and 32,768-token expert chunks had the same predicted step time. Execute used the 32,768-token expert chunk.
It peaked at 23.31 GiB on device and 143.37 GiB in host spill.
The 38.15 GiB Engram table stayed in mapped host memory.

Fifty ordinary updates processed 6,553,600 target tokens in 700.63 seconds,
averaging 9,354 tokens/s or 14.01 seconds per update.
Update 51 ran at **9,396 tokens/s** in the runtime trace (13.95 seconds), including
1.15 seconds outside compute tasks (8.22%) and zero stage recomputation.
[Plan](https://localmotion.readthedocs.io/en/latest/reports/qwen4-35b-a3b-last-two-128k/plans.html) · [Runtime](https://localmotion.readthedocs.io/en/latest/reports/qwen4-35b-a3b-last-two-128k/runtime.html)

### H100 benchmark

Use `QWEN_VARIANT=last-two-128k` and pass `--moe-chunks 8192 32768` to Build.
This run used one H100 with a 24 GiB device budget and a 160 GiB host spill budget.

| Projection chunk | MoE chunk | Largest measured task workspace | Plan at 24 GiB |
| ---: | ---: | ---: | --- |
| 8,192 tokens | 8,192 tokens | 15.11 GiB | Predicted 7.60 s per update. |
| 8,192 tokens | 32,768 tokens | 15.11 GiB | Selected. Predicted 7.60 s per update. |
| 1,024 tokens | 1,024 tokens | 15.11 GiB | Predicted 13.17 s per update. |

The selected plan predicted 7.60 seconds per update, including
0.73 seconds between compute tasks (9.55%) and zero stage recomputation.
The 8,192- and 32,768-token expert chunks had the same predicted step time. Execute used the 32,768-token expert chunk.
It peaked at 23.79 GiB on device and 135.37 GiB in host spill.
The 38.15 GiB Engram table stayed in mapped host memory.

Fifty ordinary updates processed 6,553,600 target tokens in 371.02 seconds,
averaging 17,664 tokens/s or 7.42 seconds per update.
Update 51 ran at **17,824 tokens/s** in the runtime trace (7.35 seconds), including
0.74 seconds outside compute tasks (10.06%) and zero stage recomputation.
[Plan](https://localmotion.readthedocs.io/en/latest/reports/qwen4-35b-a3b-last-two-128k-h100/plans.html) · [Runtime](https://localmotion.readthedocs.io/en/latest/reports/qwen4-35b-a3b-last-two-128k-h100/runtime.html)
