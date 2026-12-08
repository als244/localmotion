# GLM-5.3-Flash LoRA post-training on eight GPUs

Fine-tune the pretrained GLM-5.3-Flash text model on eight H100s with flat data parallelism. Each update contains eight independent 32,768-token sequences, one per rank, for 262,144 next-token positions. Cross-entropy averages over assistant responses and their EOS tokens. The model uses the checkpoint’s native block-FP8 frozen expert weights, rank-32 LoRA with alpha 32, and AdamW with learning rate 1e-5.

| Phase | Run on | Input | Output |
| --- | --- | --- | --- |
| [Build](build_programs.py) | Head-node GPU | Pretrained model, LoRA targets, per-rank input shape | `builds.lm` |
| [Measure](measure_programs.py) | One node with eight H100s | `builds.lm` | `measurements.lm` |
| [Plan](make_plans.py) | Head-node CPU, eight workers | `measurements.lm`, 256K global batch, 77 GiB device and 96 GiB spill per rank | `plans.lm`, `plans.html` |
| [Execute](train.py) | One node with eight H100s | `plans.lm`, pretrained checkpoint, prepared conversations | Losses, trained adapter weights, runtime and profiler reports |

Build uses the default `cost-input` retention policy. Each rank processes one 32,768-token sequence with projection and MoE chunking disabled.

## Run

Start in this directory with LocalMotion and its catalog workloads installed. The Slurm scripts target Della's PLI cluster. The checkpoint defaults to `~/storage/models/GLM-5.3-Flash`. Set `GLM_CHECKPOINT` to use another local copy. [Installation guide](../../../docs/install.md)

Prepare the training data once. The script selects 32 distinct long-context questions and answers, keeps the full question, answer and cited passages, and shortens only an uncited document suffix. Each record contains 32,769 original token IDs, which form 32,768 inputs and next-token targets. The prepared corpus lives under `~/storage/training/data/longcite-glm53-flash-32k`. Set `GLM_SFT_DATA` to choose another directory. [LongCite-45k training data](https://huggingface.co/datasets/zai-org/LongCite-45k/tree/b776b01faf6e132a3d9cc373de1b46cd6630d772)

```bash
python prepare_data.py
```

Run the phases in order from a head-node tmux session. The Slurm jobs start a LocalMotion service inside their own allocation.

```bash
bash della/01-build.sh
sbatch --wait della/02-measure.sbatch
bash della/03-plan.sh
sbatch --wait della/04-execute.sbatch
```

## Artifacts

On Della, `artifacts/` links to `~/storage/training/examples/posttrain/glm53-flash-lora-dp8/artifacts/`. The phase archives and plan report are under `artifacts/preperation/`. Execution writes the following files under `artifacts/`.

- `execution/results.json` holds losses, metrics, and timings for all four updates. `execution/training-config.json` records the setup.
- `execution/runtime.html` shows rank 0 on update 2. Other ranks’ HTML reports are under `execution/ranks/`, and raw traces are under `execution/raw/`.
- `execution/nsys/` holds one Nsight Systems capture per rank spanning updates 3 and 4, with capture metadata.
- `execution/lora-weights/` is a LocalMotion weight export after update 4. Its manifest identifies the pretrained base needed to use the trained weights.
