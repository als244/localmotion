# Training client recipes

Short, self-contained client scripts showing explicit model, optimizer, batch, and memory settings. Run from the repository root with the service running and `LOCALMOTION_TOKEN` set.

1. [Start the service](../../docs/python/client.md#start-the-service) on your GPU host.
2. Prepare a [Qwen4 media batch](../../docs/examples/qwen4-multimodal.md) or a [tokenized text dataset](../../docs/examples/client-training.md).
3. Run locally (`--url http://127.0.0.1:8000`) or from a separate client over SSH (`--host training-host`):

```bash
python -m examples.client.qwen35_35b_lora --url http://127.0.0.1:8000
# Or from a remote client:
python -m examples.client.qwen35_35b_lora --host training-host
```

| File | Workload | Dataset | GPU / spill per worker |
| --- | --- | --- | --- |
| [inkling2_mini_8gib.py](inkling2_mini_8gib.py) | LoRA (rank 32), 64K tokens/step (8× 8K), 8K/16K/32K microbatch candidates | `data/fineweb-inkling` | 8 / 64 GiB |
| [inkling2_mini_lora.py](inkling2_mini_lora.py) | LoRA (rank 32), 64K tokens/step (8× 8K), 8K/16K/32K microbatch candidates | `data/fineweb-inkling` | 30 / 64 GiB |
| [inkling2_mini_64k.py](inkling2_mini_64k.py) | LoRA (rank 32), one 64K sequence per step, `cost-input` and `cost-attention` retention | `data/fineweb-inkling` | 30 / 64 GiB |
| [inkling2_mini_heterogeneous_dp2.py](inkling2_mini_heterogeneous_dp2.py) | 2-node heterogeneous replicated DP2 LoRA (rank 32), 128K tokens/step (16× 8K), 3:1 `input_share` | `data/fineweb-inkling` | 28 / 96 & 20 / 80 GiB |
| [qwen4_multimodal.py](qwen4_multimodal.py) | LoRA (rank 32), one 8K microbatch, up to 8K per conversation after image and video encoding | [Local media and batch JSON](../../docs/examples/qwen4-multimodal.md) | 24 / 112 GiB |
| [qwen35_9b_full_14gib.py](qwen35_9b_full_14gib.py) | Full finetune, 64K tokens/step, conversations up to 8K | `data/ultrachat-qwen35` | 14 / 128 GiB |
| [qwen35_9b_full.py](qwen35_9b_full.py) | Full finetune, 64K tokens/step, conversations up to 8K | `data/ultrachat-qwen35` | 24 / 128 GiB |
| [qwen35_35b_lora.py](qwen35_35b_lora.py) | LoRA, 64K tokens/step, conversations up to 8K | `data/ultrachat-qwen35` | 12 / 128 GiB |
| [qwen3_30b_dp8.py](qwen3_30b_dp8.py) | 8-GPU DP pretraining; 2M tokens/step, 4K sequences | `data/fineweb-qwen3` | 24 / 96 GiB |
| [qwen35_35b_32k.py](qwen35_35b_32k.py) | LoRA; one 32K sequence, 8K computation chunks | `data/fineweb-qwen35` | 12 / 128 GiB |
| [qwen35_35b_128k.py](qwen35_35b_128k.py) | LoRA; one 128K sequence, 8K computation chunks | `data/fineweb-qwen35` | 28 / 128 GiB |
| [qwen36_27b_64k.py](qwen36_27b_64k.py) | Text-only LoRA, one 64K sequence, 8K projection chunks, `cost-input` and `cost-attention` retention | `data/fineweb-qwen35` | 30 / 128 GiB |

Common flags: `--steps` (default 4), `--data`, `--output`, `--port`, and `--repeat-first-batch` (for a quick learning sanity check). Long-context chunking is covered in the [long-context guide](../../docs/python/advanced/long-context.md).

### RTX 5090 benchmarks

The 8K Qwen3.5-35B-A3B LoRA runs use a 64K global batch and 128 GiB of
host memory. Use `--steps 2` to trace the second update at each GPU budget.

```bash
for budget in 6 8 12 24; do
    python -m examples.client.qwen35_35b_lora --host training-host --steps 2 \
        --device-gib "$budget" --output "runs/35b-lora-5090-$budget"
done
```

### Single-H100 benchmarks

The Qwen3.5 examples below use 128 GiB of host memory per worker. Pass
`--device-gib` to change the GPU budget. Each invocation traces its final
update, so use `--steps 2` to reproduce the benchmark's second update.

```bash
for budget in 12 24 75; do
    python -m examples.client.qwen35_9b_full --host training-host --steps 2 \
        --device-gib "$budget" --output "runs/9b-full-$budget"
done
for budget in 6 8 12 75; do
    python -m examples.client.qwen35_35b_lora --host training-host --steps 2 \
        --device-gib "$budget" --output "runs/35b-lora-$budget"
done
for budget in 28 75; do
    python -m examples.client.qwen35_35b_128k --host training-host --steps 2 \
        --device-gib "$budget" --output "runs/35b-128k-$budget"
done
```

The 128K example uses 8K chunks for projections and experts at both budgets.

### Saved artifacts

Each demo saves the following files in its output directory.

- `plans.html` — predicted timeline and memory breakdown (offline).
- `traces/runtime.html` — traced final step vs. prediction (offline).
- `plans.lm` — reusable plans with their training configuration.
- `training-config.json` — a readable copy of the settings.
- `results.json` and `run.json` — command records and session/run IDs for reattaching.

## Multi-node & heterogeneous training

[inkling2_mini_heterogeneous_dp2.py](inkling2_mini_heterogeneous_dp2.py) trains Inkling-2-Mini LoRA across two machines with different GPUs, using replicated data parallelism (`Parallelism.dp(num_replicas=2, compute_weights="replicated", ...)` so frozen base weights stream locally over PCIe and each worker chooses its own activation schedule), per-worker `Memory` budgets, and a 3:1 `input_share` split (`96K` + `32K` = `128K` tokens/step), downloading per-worker `traces/runtime.html` and `traces/runtime-rank1.html` plus the `plans.html` report:

1. Start the coordinating service with `Server(..., allocation=Allocation.controller(), ...)` and TLS + per-node tokens.
2. Start one `NodeDaemon(...)` on each compute node with its `worker_address` (and `NCCL_SOCKET_IFNAME` / `GLOO_SOCKET_IFNAME` if using a dedicated link). See [multi-node deployment](../../docs/python/advanced/deployment.md#multi-node-deployment-with-node-daemons).
3. Run the demo, naming the two nodes fastest-first (or omit `--nodes` to select by GPU capacity):

```bash
python -m examples.client.inkling2_mini_heterogeneous_dp2 \
    --url https://service-host:8443 --nodes fast-node slow-node
```

## Reuse saved Plans

Replay the Qwen3.5 UltraChat demo using its `plans.lm` and the same tokenized conversations. The plans contain the training configuration.

```bash
python -m examples.client.saved_plan \
    --url http://127.0.0.1:8000 --prepared runs/client/qwen35_35b_lora
```

[saved_plan.py](saved_plan.py) uses the weight initialization recorded in the plans. To continue trained weights and optimizer state, restore a [training checkpoint](../../docs/python/client.md#save-and-resume).

## Explore hypothetical budgets offline

To compare device budgets or global batches on CPU, run the
[Memory example](../advanced/memory_report.py) with your exported measurements.
For a fixed update already specified in the archive, omit `--tokens-per-update`.

```bash
python -m examples.advanced.memory_report measurements.lm \
    --tokens-per-update 1048576 2097152 --device-gib 12 16 24 --spill-gib 96
```

With exported server measurements (see [offline planning](../../docs/python/advanced/offline-sweeps.md)) and the [CPU planner](../../docs/install.md#cpu-planner-and-service), compare budgets and transfer speeds on a laptop:

```bash
python -m examples.advanced.offline_sweep measurements.lm
```

[offline_sweep.py](../advanced/offline_sweep.py) compares three memory budgets under measured and custom transfer rates. It writes `plans.lm` and a self-contained `plans.html` with the timings, timelines and memory for each case.
