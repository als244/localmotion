# GLM-5.3-Flash LoRA fine-tuning

Fine-tune rank-32 LoRA adapters on LongCite with eight GPUs. Each update
uses eight 32K-token conversations, one per rank, for 256K tokens total.
Only the assistant answer and its EOS contribute to cross-entropy. The frozen
base uses the checkpoint's native block-FP8 expert weights.

[Build](build.py) prepares two layouts for the same update. With DP8, each rank
runs the routed experts for its own tokens. EP8 splits the expert banks and their
per-expert LoRA factors (`lora_gate_up_b` and `lora_down_a`) across the
eight ranks. The shared outer factors stay replicated. Both layouts use
the same model settings. Measure profiles both layouts, then Plan selects
the fastest feasible schedule at 50 GiB device and 96 GiB spill per GPU.

Both layouts fit. Plan selected DP8 at 10.90 seconds per update, compared
with 12.34 seconds for EP8. With 96 GiB of host memory per rank, the lowest
device budgets that produced a plan in the sweep were 34 GiB for DP8 and
39.75 GiB for EP8. The [memory report](https://localmotion.readthedocs.io/en/latest/reports/glm53-flash-lora-dp8/memory.html)
shows the fastest feasible layout at each budget.

When a stage uses recomputation, EP8 keeps the selected expert IDs and
routing weights. It repeats the expert dispatch during backward to regenerate
the routed inputs and gate/up activations.

From the repository root, set `GLM_CHECKPOINT` to the absolute pretrained checkpoint
directory accessible on the service and workers. Its default is
`models/GLM-5.3-Flash`. Prepare the corpus on a machine with the tokenizer
and access to the dataset.

```bash
python -m examples.pipeline.glm53_flash.prepare_data
```

The loader selects 424 distinct conversations, keeps the question, answer and
cited passages, and trims an uncited document suffix to reach exactly 32768
next-token positions. `GLM_SFT_DATA` selects the corpus directory (default
`data/longcite-glm53-flash-32k-424`). [Data preparation](prepare_data.py) · [Pinned LongCite dataset](https://huggingface.co/datasets/zai-org/LongCite-45k/tree/b776b01faf6e132a3d9cc373de1b46cd6630d772)

## Parameter summary

Build prints the workload before capturing its first candidate. To inspect it separately on CPU, run this from the repository root. [Parameter inspection](../../../docs/python/advanced/build/trainable-parameters.md#inspect-a-workload-on-cpu)

```python
from localmotion import parameter_summary
from examples.pipeline.glm53_flash.settings import workload

print(parameter_summary(workload()))
```

Excerpt from the benchmark workload.

```text
Model  localmotion/glm53_flash@1
Parameters  315,815,427,070 total | 2,488,467,456 trainable | 313,326,959,614 frozen
Model compute dtype  bfloat16
LoRA  rank=32, alpha=32, routed_experts=shared_outer, shared_experts=True, split_projections=True
Optimizer  mlops/adamw@1
Optimizer precision  gradient_dtype=float32, master_dtype=float32, opt_state_dtype=float32
Optimizer rounding  opt_state_rounding=nearest, parameter_rounding=nearest
Optimizer settings  maximize=false
Optimizer defaults per update  beta1=0.9, beta2=0.999, eps=1e-08, lr=0.001, weight_decay=0.01

Trainable (776 tensors)
       Elements  Dtype     Shape            Name
      4,456,448  bfloat16  (32, 4096)       layers.[0-2,4-6,8-10,12-14,16-18,20-22,24-26,28-30,32-34,36-38,40-42,44].self_attn.q_proj.lora_a
  …

Frozen (1,399 tensors)
         Elements  Dtype                                      Shape              Name
      634,388,480  bfloat16                                   (154880, 4096)     embed_tokens.weight
  …
```

| Phase | Input | Result |
| --- | --- | --- |
| [Build](build.py) | Pretrained model, LoRA, DP8 and EP8, one 32K sequence per rank | `builds.lm` |
| [Measure](measure.py) | Compiled candidates and eight training GPUs | `measurements.lm` |
| [Plan](plan.py) | Measurements, 256K global batch, 50 GiB device and 96 GiB spill per rank | `plans.lm`, `plans.html` |
| [Execute](execute.py) | Saved plans, checkpoint and conversations | Training losses, `runtime.html`, `nsys/` and `lora-weights/` |

Set `LOCALMOTION_TOKEN` and connect to your service using `LOCALMOTION_URL`
(default `http://127.0.0.1:8000`). All phases use `LOCALMOTION_OUTPUT`
(default `runs/glm53-flash`). [Service setup](../../../docs/python/client.md#start-the-service) [Service limits for these workloads](../../../docs/python/advanced/deployment.md#service-limits-for-the-distributed-pipeline-examples)

```bash
python -m examples.pipeline.glm53_flash.build
python -m examples.pipeline.glm53_flash.measure
python -m examples.pipeline.glm53_flash.plan
python -m examples.pipeline.glm53_flash.execute
```

Plan can run on a CPU host with only `measurements.lm` and the software
installation. At Execute, leave `GLM_CHECKPOINT` unset to use the path saved
at Build, or set it to the [same checkpoint at a different location](../../../docs/python/advanced/saved-plans.md#plan-on-a-machine-without-the-checkpoint).

If the client cannot access the model directory, set `GLM_TOKENIZER` to a
local copy of the model's tokenizer files. It defaults to `GLM_CHECKPOINT`.
Data preparation uses the full tokenizer. During Execute the client only reads
`tokenizer.json` and `chat_template.jinja` to check their hashes against the
prepared corpus. The service and workers load the weights.

Execute trains for 53 updates at a learning rate of 0.00001. Rank 0's runtime
report covers update 51. The backend profiler captures updates 52 and 53 on
rank 0. Add `--profile-ranks 0 3` to Execute to select specific global ranks or
`--profile-ranks all` for all eight GPUs. The adapter export records the pretrained base required to use the
trained weights. [Retrieving profiler captures](../../../docs/python/advanced/service-client.md#runtime-tracing-and-profiler-captures)

## Predict performance across memory budgets

After Measure, run the [Memory example](../../advanced/memory_report.py) on CPU.
It calls `localmotion.write_memory_report` and writes `memory.html` beside the
measurements. The same search compares all measured layouts at each budget.

```bash
python -m examples.advanced.memory_report "runs/glm53-flash/measurements.lm" \
    --tokens-per-update 262144 --device-gib 32 40 50 60 70 80 --spill-gib 96
```

To compare global batches or save executable winners, see the
[offline sweep guide](../../../docs/python/advanced/offline-sweeps.md).
