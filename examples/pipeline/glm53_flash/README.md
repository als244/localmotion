# GLM-5.3-Flash LoRA fine-tuning

Fine-tune rank-32 LoRA adapters on LongCite with eight data-parallel ranks. Each
update uses eight 32K-token conversations, one per rank, for 256K tokens total.
Only the assistant answer and its EOS contribute to cross-entropy. The frozen
base uses the checkpoint's native block-FP8 expert weights.

From the repository root, set `GLM_CHECKPOINT` to the pretrained checkpoint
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

| Phase | Input | Result |
| --- | --- | --- |
| [Build](build.py) | Pretrained model, LoRA, one 32K sequence per rank | `builds.lm` |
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

Execute trains for 53 updates at a learning rate of 0.00001. Rank 0's runtime
report covers update 51. The backend profiler captures updates 52 and 53 on all
eight GPUs. The adapter export records the pretrained base required to use the
trained weights. [Retrieving profiler captures](../../../docs/python/advanced/service-client.md#runtime-tracing-and-profiler-captures)
