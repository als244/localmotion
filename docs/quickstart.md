# Quickstart

Pretrain the 24-layer Qwen3.5-0.8B text decoder from scratch on one NVIDIA GPU.
Run five updates and compare the predicted training time with a trace from
your GPU.

## Run the example

Complete the [GPU installation](install.md#gpu-training). With the environment
active, run this command from the repository root.

```bash
python -m examples.quickstart
```

The [script](../examples/quickstart.py) fetches the Qwen3.5 tokenizer and reads
a small sample of FineWeb-Edu from Hugging Face. It initializes the model from
seed 0, so there are no pretrained weights to download. The script starts a
local training service and closes it when training finishes.

The default budgets are **8 GiB of GPU memory** and **24 GiB of host RAM**
for offloaded data. Allow additional memory for compilation, the service and
the training worker. To train with a larger GPU budget and save the results
separately, run the example with these options.

```bash
python -m examples.quickstart --device-gib 12 --steps 3 --output runs/quickstart-12
```

## What to look for

LocalMotion builds and measures microbatches of 4,096 and 8,192 tokens. Each
update trains on the same total of **16,384 tokens** either way. The planner
can therefore compare four smaller microbatches with two larger ones.
Building and measuring can take several minutes before the first loss appears.

In the terminal, compare **Planned** with **Time** for each update. The first
update can take longer as kernels warm up. **Tokens/s** uses the worker's
execution time and excludes queueing and uploads.

After the default run, open these files in `runs/quickstart/` in a browser.

| Report | What to inspect |
| --- | --- |
| `memory.html` | Select **Compare builds** to see which microbatch size wins at each GPU budget. These are predictions from the same measurements. |
| `plans.html` | Inspect the selected schedule and see when it moves data between host and GPU. |
| `runtime.html` | Switch between **Measured runtime** and **Predicted Plan** for the final update. |

The trace times work on the GPU. The terminal times the worker from input
staging through the final synchronization, so the two durations can differ.

Each update uses fresh text, with an end-of-sequence token between documents.
The model predicts the next token at all 2,048 positions in each of eight
windows. Training uses cross-entropy loss, BF16 compute and AdamW with FP32
gradients, master weights and moments.

## Try more budgets without training again

Use the saved `measurements.lm` to make another chart on CPU. Run this Python
snippet from the repository root after the default example.

```python
from localmotion import write_memory_report

report = write_memory_report(
    "runs/quickstart/measurements.lm",
    "runs/quickstart/more-budgets.html",
    device_gib=[7, 8, 9, 10],
)
print(report.seconds)
```

The example also saves the executable schedule in `plans.lm`. Running the
quickstart again starts fresh and replaces the reports and archives on
success. Use `--output` to keep runs separate.

See [offline sweeps](python/advanced/offline-sweeps.md) to export plans at
other budgets, or [Build, measure, plan, execute](python/build-measure-plan-execute.md)
to run each phase separately.
