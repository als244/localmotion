# Qwen4-35B-A3B fine-tuning

Train the text decoder on FineWeb-Edu using one sequence per optimizer update
and a 24 GiB GPU budget. Choose a variant with `QWEN_VARIANT`. All three keep the
frozen Engram table in pinned host memory. [Workload settings](settings.py)

| Variant | Sequence and global batch | Trainable weights |
| --- | ---: | --- |
| `lora-64k` (default) | 65,536 tokens | Rank-32 LoRA, alpha 32, on the attention, DeltaNet and routed expert projections in all 40 blocks |
| `last-two-64k` | 65,536 tokens | 41 tensors in decoder blocks 38 and 39, with all sparse indexers frozen |
| `last-two-128k` | 131,072 tokens | 41 tensors in decoder blocks 38 and 39, with all sparse indexers frozen |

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

The frozen routed experts keep their E4M3 data and block scales. In the
last-two-block variants the trainable banks in blocks 38 and 39 use BF16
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

| Projection chunk | MoE chunk | Largest measured task workspace | Plan at 24 GiB |
| ---: | ---: | ---: | --- |
| Full sequence | Full sequence | 18.36 GiB | Rejected. One task needed 4.76 GiB for its inputs and outputs with 4.15 GiB available. |
| 8,192 tokens | 8,192 tokens | 11.92 GiB | Selected. Predicted 20.65 s per update with 23.47 GiB on device and 157.18 GiB in host spill. |
| 8,192 tokens | 32,768 tokens | 17.43 GiB | Tested separately. The planner found no schedule within the 24 GiB device and 160 GiB spill budgets. |

The selected plan trained on 3,276,800 target tokens in 944.56 seconds over
50 ordinary updates, averaging **3,469 tokens/s** or 18.89 seconds per
update. The executable kept the 38.15 GiB Engram table in mapped host
memory throughout. [Plan](https://localmotion.readthedocs.io/en/latest/reports/qwen4-35b-a3b-64k/plans.html) ·
[Runtime](https://localmotion.readthedocs.io/en/latest/reports/qwen4-35b-a3b-64k/runtime.html)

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

AdamW updates 21 parameter tensors in block 38 (851,167,424 scalars) and 20
in block 39 (844,712,448 scalars). Both blocks train their experts and
hyper-connections. Block 38 also trains its DeltaNet mixer, and block 39
trains its attention projections and query/key norms. The three weights in
block 39's separate indexer choose integer top-k block IDs. Cross-entropy
has no gradient through that choice. The workload explicitly freezes all 30
indexer tensors across the decoder, along with the prefix, Engram, final norm
and language-model head.

Build prints the following counts. Model compute uses BF16. AdamW accumulates
gradients and stores its master weights and moments in FP32.

```text
Parameters  55,518,065,792 total | 1,695,879,872 trainable | 53,822,185,920 frozen
```

Both last-two-block variants use the same parameters, optimizer and 0.00001
learning rate. Stage boundaries separate the mixers and hyper-connections
and split the trainable blocks around their large attention and expert
computations. Sparse attention and DeltaNet operate on the full sequence
with head grouping off.

### RTX 5090 benchmark

All three builds fit the 24 GiB device budget at 64K. The planner predicted
6.93 seconds per update for full-sequence projections and experts, 7.56 seconds
for 8,192-token chunks and 7.61 seconds for 1,024-token chunks. It selected
full-sequence execution, with 0.49 seconds between compute tasks (7.01%),
zero stage recomputation, and planned peaks of 23.45 GiB on device and
126.11 GiB in host spill.

The 50 ordinary updates processed 3,276,800 target tokens in 342.32 seconds,
averaging **9,572 tokens/s** or 6.85 seconds per update. In the runtime trace
for update 51, the worker spent 0.48 of 6.79 seconds outside compute tasks
(7.13%) and zero time on stage recomputation. [Plan](https://localmotion.readthedocs.io/en/latest/reports/qwen4-35b-a3b-last-two-64k/plans.html) · [Runtime](https://localmotion.readthedocs.io/en/latest/reports/qwen4-35b-a3b-last-two-64k/runtime.html)

## 128K last two blocks

Set `QWEN_VARIANT=last-two-128k` and run Build, Measure, Plan and Execute as
above. The global batch is one 131,072-token sequence. Fifty ordinary updates
and one traced update require 6,684,673 token IDs. The seven-million-token
corpus also covers the two optional profiler updates.

### RTX 5090 benchmark

The planner predicted 18.83 seconds per update with 8,192-token projection
and expert chunks and 18.92 seconds with 1,024-token chunks. It selected
8,192-token chunks and saved every backward stage. It predicted 1.89 seconds
between compute tasks (10.05%) and peaks of 23.46 GiB on device and 143.38 GiB
in host spill. The 38.15 GiB Engram table stayed in mapped host memory.

The 50 ordinary updates processed 6,553,600 target tokens in 911.61 seconds,
averaging **7,189 tokens/s** or 18.23 seconds per update. In the runtime
trace for update 51, the worker spent 1.86 of 18.16 seconds outside compute
tasks (10.22%) and zero time on stage recomputation. [Plan](https://localmotion.readthedocs.io/en/latest/reports/qwen4-35b-a3b-last-two-128k/plans.html) · [Runtime](https://localmotion.readthedocs.io/en/latest/reports/qwen4-35b-a3b-last-two-128k/runtime.html)
