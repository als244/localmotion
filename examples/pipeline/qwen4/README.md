# Qwen4-35B-A3B fine-tuning

Train the text decoder on FineWeb-Edu using one sequence per optimizer update
and a 24 GiB GPU budget. Choose a variant with `QWEN_VARIANT`. All three keep the
frozen Engram table in pinned host memory. [Workload settings](settings.py)

| Variant | Sequence and global batch | Trainable weights |
| --- | ---: | --- |
| `lora-64k` (default) | 65,536 tokens | Rank-32 LoRA, alpha 32, on the attention, DeltaNet and routed expert projections in all 40 blocks |
| `last-two-64k` | 65,536 tokens | 39 tensors in decoder blocks 38 and 39, with MoE routers and sparse indexers frozen |
| `last-two-128k` | 131,072 tokens | 39 tensors in decoder blocks 38 and 39, with MoE routers and sparse indexers frozen |

From the repository root, set `QWEN_CHECKPOINT` to the checkpoint directory
available to Build, data preparation and the training service. The default
is `models/Qwen4-35B-A3B`. Set `LOCALMOTION_TOKEN` for the service and
`LOCALMOTION_URL` if it runs somewhere other than `http://127.0.0.1:8000`.
The output directories are `runs/qwen4`, `runs/qwen4-last-two-64k` and
`runs/qwen4-last-two-128k`, respectively. Set `LOCALMOTION_OUTPUT` to override one.
[Start a service](../../../docs/python/client.md#start-the-service)

| Phase | Input | Result |
| --- | --- | --- |
| [Build](build.py) | Text decoder, trainable selection and chunking options | Parameter summary and `builds.lm` |
| [Measure](measure.py) | Saved builds and the training GPU | `measurements.lm` |
| [Plan](plan.py) | Measurements, one sequence, 24 GiB device and 160 GiB spill | `plans.lm`, `plans.html` |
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
document EOS, then writes up to seven million tokens to `QWEN_DATA` (default
`data/fineweb-qwen4`). Execute takes consecutive fixed windows and
supervises every next token. [Data preparation](prepare_data.py) ·
[Pinned dataset](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/tree/87f09149ef4734204d70ed1d046ddc9ca3f2b8f9/sample/10BT)

To plan with different memory limits, pass them in GiB, for example
`python -m examples.pipeline.qwen4.plan --device-gib 22 --spill-gib 120`.
The same measurements can be used for each budget on that GPU.

## FP8 checkpoint

Set `QWEN_CHECKPOINT` before Build to run any of the three variants with the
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
Parameters  57,390,101,632 total | 1,872,035,840 trainable | 55,518,065,792 frozen
Model compute dtype  bfloat16
LoRA  rank=32, alpha=32
Optimizer  mlops/adamw@1
Optimizer precision  gradient_dtype=bfloat16, master_dtype=bfloat16, opt_state_dtype=bfloat16
Optimizer rounding  opt_state_rounding=stochastic, parameter_rounding=stochastic
Optimizer settings  maximize=false
Optimizer defaults per update  beta1=0.9, beta2=0.999, eps=1e-08, lr=0.001, weight_decay=0.01

Trainable (360 tensors)
     Elements  Dtype     Shape            Name
  671,088,640  bfloat16  (256, 32, 2048)  blocks.[0-39].moe.experts.lora_gate_up_a
  …

Frozen (872 tensors)
        Elements  Dtype     Shape              Name
  20,480,458,752  bfloat16  (160003584, 128)   blocks.1.ple.ple_embedding.ngram_embedding.weight
  …
```

All three variants use the chunked language-model output head. For this
checkpoint's 248,320-token vocabulary, the fused cross-entropy operator
processes 512 token positions at a time. Each BF16 logits block occupies
242.5 MiB at either sequence length. This chunk size is independent of the
projection, MoE and DeltaNet head-group settings.

## 64K LoRA

For LoRA, Build compares two candidates by default. The first runs projections and routed experts
on all 65,536 tokens at once. The second runs both in chunks of 8,192 tokens.
To also measure 32,768-token expert chunks with 8,192-token projections, run
`python -m examples.pipeline.qwen4.build --moe-chunks 8192 32768` in the Build
phase. Sparse attention and DeltaNet see the full sequence in each build.
DeltaNet head grouping is off. All candidates retain attention inputs and add a stage
boundary before block 1's attention hyper-connection. [Chunking options](../../../docs/python/advanced/build/chunking.md)

Execute uses a constant learning rate of 0.00001 and AdamW with BF16
gradients, master parameters and moments, with stochastic rounding for
parameter and moment updates. Throughput divides the tokens in the 50
ordinary updates by their total worker execution time. The runtime report
covers update 51. With `--profile`, the service captures updates 52 and 53
in `nsys/rank-0.nsys-rep`. Pass `--export-weights PATH` to save the trained
adapters. [Profiler captures](../../../docs/python/advanced/service-client.md#runtime-tracing-and-profiler-captures)

### RTX 5090 benchmark

Build included the optional 32,768-token expert chunk.

| Projection chunk | MoE chunk | Largest measured task workspace | Plan at 24 GiB |
| ---: | ---: | ---: | --- |
| Full sequence | Full sequence | 18.36 GiB | One task needed 4.76 GiB for inputs and outputs with 4.42 GiB available. |
| 8,192 tokens | 8,192 tokens | 11.92 GiB | Selected. Predicted 19.92 s per update. |
| 8,192 tokens | 32,768 tokens | 17.43 GiB | The planner found no schedule within the 24 GiB device and 160 GiB spill budgets. |

The selected plan predicted 19.92 seconds per update, including
0.10 seconds between compute tasks (0.53%) and zero stage recomputation.
It peaked at 23.00 GiB on device and 152.68 GiB in host spill.
The 38.15 GiB Engram table stayed in mapped host memory.

Fifty ordinary updates processed 3,276,800 target tokens in 929.79 seconds,
averaging **3,524 tokens/s** or 18.60 seconds per update.
The runtime trace for update 51 recorded 18.58 seconds, including
0.09 seconds outside compute tasks (0.51%) and zero stage recomputation.
[Plan](https://localmotion.readthedocs.io/en/latest/reports/qwen4-35b-a3b-64k/plans.html) · [Runtime](https://localmotion.readthedocs.io/en/latest/reports/qwen4-35b-a3b-64k/runtime.html)

## 64K last two blocks

Set the variant for all four phases. One 65,536-token sequence supplies the
global batch. The prepared corpus can be reused across all three variants.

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
| Full sequence | Full sequence | 9.05 GiB | Selected. Predicted 6.15 s per update. |
| 8,192 tokens | 8,192 tokens | 8.63 GiB | Predicted 6.78 s per update. |
| 8,192 tokens | 32,768 tokens | 8.63 GiB | Predicted 6.78 s per update. |
| 1,024 tokens | 1,024 tokens | 8.63 GiB | Predicted 6.86 s per update. |

The selected plan predicted 6.15 seconds per update, including
0.44 seconds between compute tasks (7.12%) and zero stage recomputation.
It peaked at 23.57 GiB on device and 127.10 GiB in host spill.
The 38.15 GiB Engram table stayed in mapped host memory.

Fifty ordinary updates processed 3,276,800 target tokens in 305.45 seconds,
averaging **10,728 tokens/s** or 6.11 seconds per update.
The runtime trace for update 51 recorded 6.10 seconds, including
0.50 seconds outside compute tasks (8.16%) and zero stage recomputation.
[Plan](https://localmotion.readthedocs.io/en/latest/reports/qwen4-35b-a3b-last-two-64k/plans.html) · [Runtime](https://localmotion.readthedocs.io/en/latest/reports/qwen4-35b-a3b-last-two-64k/runtime.html)

## 128K last two blocks

Set `QWEN_VARIANT=last-two-128k` and run Build, Measure, Plan and Execute as
above. The global batch is one 131,072-token sequence. Fifty ordinary updates
and one traced update require 6,684,673 token IDs. The seven-million-token
corpus also covers the two optional profiler updates.

### RTX 5090 benchmark

Build included the optional 32,768-token expert chunk.

| Projection chunk | MoE chunk | Largest measured task workspace | Plan at 24 GiB |
| ---: | ---: | ---: | --- |
| 8,192 tokens | 8,192 tokens | 15.10 GiB | Predicted 14.69 s per update. |
| 8,192 tokens | 32,768 tokens | 15.10 GiB | Selected. Predicted 14.69 s per update. |
| 1,024 tokens | 1,024 tokens | 15.10 GiB | Predicted 14.81 s per update. |

The selected plan predicted 14.69 seconds per update, including
1.16 seconds between compute tasks (7.89%) and zero stage recomputation. The 8,192- and 32,768-token expert chunks had the same predicted step time. Execute used the 32,768-token expert chunk.
It peaked at 23.31 GiB on device and 143.37 GiB in host spill.
The 38.15 GiB Engram table stayed in mapped host memory.

Fifty ordinary updates processed 6,553,600 target tokens in 704.29 seconds,
averaging **9,305 tokens/s** or 14.09 seconds per update.
The runtime trace for update 51 recorded 14.06 seconds, including
1.15 seconds outside compute tasks (8.15%) and zero stage recomputation.
[Plan](https://localmotion.readthedocs.io/en/latest/reports/qwen4-35b-a3b-last-two-128k/plans.html) · [Runtime](https://localmotion.readthedocs.io/en/latest/reports/qwen4-35b-a3b-last-two-128k/runtime.html)

### H100 benchmark

Use `QWEN_VARIANT=last-two-128k` and pass `--moe-chunks 8192 32768` to Build.
This run used one H100 with a 24 GiB device budget and a 160 GiB host spill budget.

| Projection chunk | MoE chunk | Largest measured task workspace | Plan at 24 GiB |
| ---: | ---: | ---: | --- |
| 8,192 tokens | 8,192 tokens | 15.11 GiB | Predicted 9.38 s per update. |
| 8,192 tokens | 32,768 tokens | 15.11 GiB | Selected. Predicted 9.38 s per update. |
| 1,024 tokens | 1,024 tokens | 15.11 GiB | Predicted 13.77 s per update. |

The selected plan predicted 9.38 seconds per update, including
1.95 seconds between compute tasks (20.82%) and zero stage recomputation. The 8,192- and 32,768-token expert chunks had the same predicted step time. Execute used the 32,768-token expert chunk.
It peaked at 23.79 GiB on device and 135.37 GiB in host spill.
The 38.15 GiB Engram table stayed in mapped host memory.

Fifty ordinary updates processed 6,553,600 target tokens in 435.71 seconds,
averaging **15,041 tokens/s** or 8.71 seconds per update.
The runtime trace for update 51 recorded 8.67 seconds, including
1.97 seconds outside compute tasks (22.77%) and zero stage recomputation.
[Plan](https://localmotion.readthedocs.io/en/latest/reports/qwen4-35b-a3b-last-two-128k-h100/plans.html) · [Runtime](https://localmotion.readthedocs.io/en/latest/reports/qwen4-35b-a3b-last-two-128k-h100/runtime.html)
