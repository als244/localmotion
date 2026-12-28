# Models, optimizers and objectives

Use `Model`, `Optimizer` and `Objective` to select components installed on the
training server. Built-in components and [extensions](#extensions) use the same API.

## Supported models and checkpoints

Use `Model.from_pretrained("/models/checkpoint")` to load a checkpoint on the
server. LocalMotion reads the architecture from the checkpoint metadata.
For training from scratch, see [model architectures and presets](#model-architectures).

| Family | Architecture | Text checkpoints and guides |
| --- | --- | --- |
| Qwen4 | `qwen4moe` | [35B-A3B (BF16 and FP8 guide)](../../packages/workloads/src/localmotion_workloads/models/families/qwen/qwen4moe/README.md) |
| Qwen3.8 | `qwen35` | [27B](https://huggingface.co/Qwen/Qwen3.8-27B) |
| Qwen3.8 MoE | `qwen35moe` | [2.4T-A95B](https://huggingface.co/Qwen/Qwen3.8-2.4T-A95B) · [2.4T-A95B-FP8](https://huggingface.co/Qwen/Qwen3.8-2.4T-A95B-FP8) · [FP8 LoRA example](../../examples/pipeline/qwen38_2p4t/README.md) |
| Qwen3.6 | `qwen35` | [27B](https://huggingface.co/Qwen/Qwen3.6-27B) |
| Qwen3.6 MoE | `qwen35moe` | [35B-A3B](https://huggingface.co/Qwen/Qwen3.6-35B-A3B) |
| Qwen3.5 | `qwen35` | [0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B) · [2B](https://huggingface.co/Qwen/Qwen3.5-2B) · [4B](https://huggingface.co/Qwen/Qwen3.5-4B) · [9B](https://huggingface.co/Qwen/Qwen3.5-9B) · [27B](https://huggingface.co/Qwen/Qwen3.5-27B) |
| Qwen3.5 MoE | `qwen35moe` | [35B-A3B](https://huggingface.co/Qwen/Qwen3.5-35B-A3B) · [122B-A10B](https://huggingface.co/Qwen/Qwen3.5-122B-A10B) · [397B-A17B](https://huggingface.co/Qwen/Qwen3.5-397B-A17B) |
| Qwen3 | `qwen3` | [0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) · [1.7B](https://huggingface.co/Qwen/Qwen3-1.7B) · [4B](https://huggingface.co/Qwen/Qwen3-4B) · [8B](https://huggingface.co/Qwen/Qwen3-8B) · [14B](https://huggingface.co/Qwen/Qwen3-14B) · [32B](https://huggingface.co/Qwen/Qwen3-32B) |
| Qwen3 MoE | `qwen3moe` | [30B-A3B](https://huggingface.co/Qwen/Qwen3-30B-A3B) · [235B-A22B](https://huggingface.co/Qwen/Qwen3-235B-A22B) |
| GLM | `glm53` | [GLM-5.3](https://huggingface.co/zai-org/GLM-5.3) |
| GLM | `glm53_flash` | [GLM-5.3-Flash](https://huggingface.co/zai-org/GLM-5.3-Flash) |
| Inkling | `inkling2_mini` | [Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) |
| Llama 3.2 | `llama3` | [1B](https://huggingface.co/meta-llama/Llama-3.2-1B) · [3B](https://huggingface.co/meta-llama/Llama-3.2-3B) |
| Llama 3.1 | `llama3` | [8B](https://huggingface.co/meta-llama/Llama-3.1-8B) · [70B](https://huggingface.co/meta-llama/Llama-3.1-70B) · [405B](https://huggingface.co/meta-llama/Llama-3.1-405B) |
| OLMoE | `olmoe` | [OLMoE-1B-7B-0125](https://huggingface.co/allenai/OLMoE-1B-7B-0125) |

## Model architectures

These architectures are supplied by `localmotion-workloads`:

| Name | Architecture | Common presets |
| --- | --- | --- |
| `inkling2_mini` | Fixed-loop Inkling-2-Mini text decoder with block attention residuals and mixed NVFP4/MXFP8 experts. | `tiny`, `published` |
| `glm53` | GLM-5.3 text decoder with sparse attention. | `tiny`, `published` |
| `glm53_flash` | GLM-5.3-Flash hybrid decoder with an optional frozen vision encoder. | `tiny`, `published` |
| `qwen35` | Dense hybrid-attention text decoder shared by Qwen3.5, Qwen3.6 and Qwen3.8. | `tiny`, `0.8b`, `2b`, `4b`, `9b`, `27b` |
| `qwen4moe` | Qwen4 text decoder with indexed attention, hyper-connections and a per-layer n-gram table. | `tiny`, `35b-a3b` |
| `qwen35moe` | Hybrid-attention mixture-of-experts text decoder shared by Qwen3.5-MoE, Qwen3.6-MoE and Qwen3.8-2.4T-A95B. [Load the BF16 or FP8 Qwen3.8 checkpoint](../../packages/workloads/src/localmotion_workloads/models/families/qwen/qwen35moe/README.md#checkpoint) | `tiny`, `35b-a3b`, `122b-a10b`, `397b-a17b`, `2.4t-a95b` |
| `qwen3` | Qwen3 dense text decoder. | `tiny`, `0.6b`, `1.7b`, `4b`, `8b`, `14b`, `32b` |
| `qwen3moe` | Qwen3 mixture-of-experts text decoder. | `tiny`, `30b-a3b`, `235b-a22b` |
| `olmoe` | OLMoE mixture-of-experts decoder. | `tiny`, `7b-a1b` |
| `llama3` | Llama decoder with grouped-query attention. | `tiny`, `1b`, `3b`, `8b`, `70b`, `405b` |
| `regression` | Small feed-forward model used in the [split-update example](advanced/training-workflow.md). | — |

[Packed images and text](data.md#packed-images-and-text) are opt-in for
Qwen3.5 dense and MoE, Qwen4-35B-A3B, GLM-5.3-Flash and Inkling-2-Mini. Set
`config={"input_preset": "image_text"}` on a compatible pretrained model.
For Qwen and GLM-5.3-Flash, `"image_video_text"` also accepts short video clips. See
[ordered messages](data.md#ordered-messages-with-images-and-video) for the
file formats, supervision rules and limits. Both presets add a frozen
vision encoder and projector to the decoder workload.
The default preset accepts text and omits the vision parameters.

[Context parallelism](advanced/build/context-parallelism.md) supports
packed text on Llama 3, OLMoE, Qwen3, Qwen3.5, Qwen4, Inkling-2-Mini,
GLM-5.3 and GLM-5.3-Flash, including the Qwen MoE variants. Both
[vision presets](advanced/build/context-parallelism.md#images-and-video)
also support context parallelism on compatible checkpoints. Enable it at Build.
[Run a Qwen4 multimodal update](../examples/qwen4-multimodal.md).

For Inkling LoRA, set `config={"architecture": {"expert_storage": "bf16"}}`
to load the routed weights as BF16. To keep the stored checkpoint compressed
and use BF16 grouped GEMMs, choose `expert_storage="packed"` and
`expert_compute="bf16"`. See [Inkling expert precision](../../packages/workloads/src/localmotion_workloads/models/families/inkling2_mini/README.md#checkpoint-and-expert-precision)
for details.

For a text model, choose a preset and override architecture settings as needed:

```python
from localmotion_client import Model, Weights

model = Model(
    "llama3",
    config={"preset": "tiny", "architecture": {"vocab_size": 32000}},
    initialize=Weights.random(seed=0),
)
```

The text models default to the small `tiny` preset. Initial weights are a separate
choice: use `Weights.random(seed=...)` to train from scratch, or
`Model.from_pretrained("/models/checkpoint")` for a supported checkpoint on the
server. The seed alone decides random weights: a model starts from the same
values whatever its parallelism, its number of workers or which worker owns
which parameters. Configuration, precision and initialization details are in the
[component reference](advanced/components.md#supplied-components).

Local checkpoint loads check file metadata and tensor headers. To pin and verify
the contents of every weight shard, pass `verify_checksums=True` to
`Model.from_pretrained`. [Checkpoint verification](advanced/components.md#pretrained-model-resolution)

## Optimizers

| Name | Update rule | Per-update controls |
| --- | --- | --- |
| `adamw` | AdamW, supplied by the engine's MLOps integration. | `lr`, `beta1`, `beta2`, `eps`, `weight_decay` |

Choose `Optimizer("adamw")` during setup. Set the learning rate when applying an
update:

```python
training.step(batch, optim={"lr": 0.0003}).result()
# Or, after accumulating gradients with forward_backward:
training.optim_step(optim={"lr": 0.0003}).result()
```

Optimizer precision controls gradients, moments and optional master weights;
see the [client setup example](client.md#create-a-training-run). Optional
`defaults` supply omitted controls. A per-call value never changes those defaults.

## Objectives

| Name | Use |
| --- | --- |
| `cross_entropy` | Weighted next-token cross entropy for pretraining or supervised fine-tuning. |
| `clipped_policy` | Clipped policy objective using caller-supplied old logprobs and advantages. |
| `moe_balance` | Router load-balancing loss for a model exposing router statistics. |
| `weighted_squared_error` | Weighted squared error for the supplied regression model. |

Combine compatible objectives explicitly. For example, Qwen MoE and OLMoE can use
cross entropy with a secondary router-balancing loss:

```python
from localmotion_client import Objective

objective = Objective.sum(
    {
        "tokens": Objective("cross_entropy"),
        "balance": Objective("moe_balance"),
    },
    weights={"balance": 0.01},
)
```

Padding is excluded from balancing by default. Balancing statistics are computed
per logical microbatch across its context group. Changing which documents
share a pack can change that term. Token losses
are weighted sums; choose input weights or `grad_scale` for your normalization.
By default, MoE balancing shares the primary token weights, so `text_batch()`
normalizes both terms over the global supervised-token count. Advanced callers
can select an independent `weight_field` in the balancing objective.
See the [objective recipes](advanced/objectives.md) and
[objective settings and inputs](advanced/components.md#text-objectives).

## LoRA and trainable parameters

Choose adapter target modules and trainable parameters on the model before
Build. By default, `LoRA(rank=32)` shares outer factors across routed experts
within each layer, adapts shared MLPs and splits supported packed projections.
[MoE LoRA and Tinker](advanced/build/moe-lora.md) compares family targets and
explains how to select other layouts. For adapter-only training, a trainable output head, or both together, see
[Trainable parameters and LoRA](advanced/build/trainable-parameters.md).

## Extensions

An extension package adds components to the catalog. Install it on the server
and enable it, then select `Model("my_model")`, `Optimizer("my_optimizer")` or
`Objective("my_objective")`. Your client needs no model or optimizer
implementation installed. [Writing extensions](advanced/writing-extensions.md)
builds one step by step, and the [component hooks](advanced/components.md) give
the full contracts.

To run a custom PyTorch model with the engine API, see [LocalMotion Pipeline](phases.md).

### Qwen4 text training

Qwen4 freezes the Engram table by default. Both BF16 and FP8 checkpoints use [file-backed storage](advanced/build/trainable-parameters.md#file-backed-frozen-embeddings) with pinned row buffers for microbatch and queued batch prefetching. Default LoRA covers attention, DeltaNet, routed experts and shared MLPs. Training the table itself selects [pinned host storage](advanced/build/trainable-parameters.md#pinned-host-parameters) automatically. A single-rank worker supports dense and row-sparse gradients for the table.

For long documents, `text_build_candidates` can chunk token-local projections and routed experts independently. DeltaNet and indexed attention keep the complete document history. [Configure long-context chunks and checkpoint boundaries](advanced/build/chunking.md)

Each single-GPU example uses one sequence per update and prints the parameter summary before Build. LoRA trains rank-32 adapters in all 40 blocks. The last-two-block examples freeze all MoE router projections and sparse indexers and train both final shared-expert gates.

| Training | Tokens per update | Device budget | Host spill budget |
| --- | ---: | ---: | ---: |
| [64K LoRA](../../examples/pipeline/qwen4/README.md#64k-lora) | 65,536 | 24 GiB | 112 GiB |
| [200K LoRA](../../examples/pipeline/qwen4/README.md#200k-lora) | 204,800 | 75 GiB | 200 GiB |
| [256K LoRA](../../examples/pipeline/qwen4/README.md#256k-lora) | 262,144 | 75 GiB | 256 GiB |
| [64K last two blocks](../../examples/pipeline/qwen4/README.md#64k-last-two-blocks) | 65,536 | 24 GiB | 112 GiB |
| [128K last two blocks](../../examples/pipeline/qwen4/README.md#128k-last-two-blocks) | 131,072 | 24 GiB | 112 GiB |
