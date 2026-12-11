# Model architectures

For training, start with the [built-in catalog](../../../../docs/python/catalog.md)
and [client workflow](../../../../docs/python/client.md). This page describes the
model implementations and their shapes. All families use the same public
registration and training APIs.

## Architecture index

| Family | Architecture | Implementations |
| --- | --- | --- |
| [Llama 3](models/families/llama3/README.md) | GQA and dense SwiGLU | `pytorch`, `mlops` |
| [Qwen 3](models/families/qwen/qwen3/README.md) | GQA with Q/K norms and dense SwiGLU | `pytorch`, `mlops` |
| [Qwen 3.5](models/families/qwen/qwen35/README.md) | Gated DeltaNet and gated GQA, dense MLPs | `pytorch`, `mlops` |
| [OLMoE](models/families/olmoe/README.md) | GQA and routed SwiGLU experts | `pytorch`, `mlops`, `mlops_ep` |
| [Qwen 3 MoE](models/families/qwen/qwen3moe/README.md) | GQA and routed experts | `mlops`, `mlops_ep` |
| [Qwen4 MoE](models/families/qwen/qwen4moe/README.md) | Text decoder with gated DeltaNet, indexed attention, hyper-connections and a mapped n-gram table | `mlops`, `mlops_ep` |
| [Qwen 3.5 MoE](models/families/qwen/qwen35moe/README.md) | Hybrid attention, routed and gated shared experts | `mlops`, `mlops_ep` |
| [GLM-5.3](models/families/glm/glm53/README.md) | Positional sparse MLA and routed/shared experts | `mlops`, `mlops_ep` |
| [GLM-5.3-Flash](models/families/glm/glm53_flash/README.md) | KDA and NoPE sparse MLA, mHC streams and routed/shared experts | `mlops`, `mlops_ep` |
| [Inkling 2 Mini](models/families/inkling2_mini/README.md) | Fixed-loop text MoE with block attention residuals and native mixed-precision experts | `mlops` |

A family owns its configuration, computation, checkpoint mapping, LoRA targets
and registration. Related architectures share code under [Qwen](models/families/qwen) and [GLM](models/families/glm). Cross-family layers live in [decoder](models/decoder) and [MoE](models/moe). The
[contributor guide](../../../../docs/development/workloads.md) describes this
structure and the steps for adding a family. The
[regression model](models/families/regression) is a small non-text example.

## Preset dimensions and parameter counts

Each family's `config.py` holds `PRESETS`, its named shapes by size, and the
[catalog](models/catalog) names every one `<family>-<size>`: a `numerical`
shape is the small exact-scale one the numerical gate runs, `tiny` a smoke-test
shape, and a published size is that checkpoint's text decoder (every Qwen 3.5
size without its multi-token prediction layer). For checkpoint-derived shapes, the reader uses that checkpoint's configuration.

Counts below include embeddings and the output head, count shared Parameter
objects once, and exclude buffers and optimizer state. They describe the whole
unsharded model. Inkling's selection-only router bias participates in the forward
pass and stays frozen under full training.
They are **total parameters**, not the subset used by one routed token.

| Catalog name | Layers | Model width | Q / KV heads | Head width | MLP or expert width | Experts / top-k | Vocabulary | Total parameters |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `llama3-numerical` | 12 | 2,048 | 16 / 4 | 128 | 7,168 | — | 128,256 | 1,179,699,200 |
| `llama3-tiny` | 2 | 128 | 4 / 2 | 32 | 256 | — | 512 | 426,624 |
| `llama3-1b` | 16 | 2,048 | 32 / 8 | 64 | 8,192 | — | 128,256 | 1,235,814,400 |
| `llama3-3b` | 28 | 3,072 | 24 / 8 | 128 | 8,192 | — | 128,256 | 3,212,749,824 |
| `llama3-8b` | 32 | 4,096 | 32 / 8 | 128 | 14,336 | — | 128,256 | 8,030,261,248 |
| `llama3-70b` | 80 | 8,192 | 64 / 8 | 128 | 28,672 | — | 128,256 | 70,553,706,496 |
| `llama3-405b` | 126 | 16,384 | 128 / 8 | 128 | 53,248 | — | 128,256 | 405,853,388,800 |
| `qwen3-tiny` | 2 | 128 | 4 / 2 | 64 | 256 | — | 512 | 525,184 |
| `qwen3-0.6b` | 28 | 1,024 | 16 / 8 | 128 | 3,072 | — | 151,936 | 596,049,920 |
| `qwen3-1.7b` | 28 | 2,048 | 16 / 8 | 128 | 6,144 | — | 151,936 | 1,720,574,976 |
| `qwen3-4b` | 36 | 2,560 | 32 / 8 | 128 | 9,728 | — | 151,936 | 4,022,468,096 |
| `qwen3-8b` | 36 | 4,096 | 32 / 8 | 128 | 12,288 | — | 151,936 | 8,190,735,360 |
| `qwen3-14b` | 40 | 5,120 | 40 / 8 | 128 | 17,408 | — | 151,936 | 14,768,307,200 |
| `qwen3-32b` | 64 | 5,120 | 64 / 8 | 128 | 25,600 | — | 151,936 | 32,762,123,264 |
| `qwen35-numerical` | 8 | 1,536 | 12 / 4 | 128 | 4,608 | — | 248,320 | 1,006,955,408 |
| `qwen35-tiny` | 2 | 128 | 4 / 2 | 32 | 256 | — | 512 | 461,544 |
| `qwen35-0.8b` | 24 | 1,024 | 8 / 2 | 256 | 3,584 | — | 248,320 | 752,393,024 |
| `qwen35-2b` | 24 | 2,048 | 8 / 2 | 256 | 6,144 | — | 248,320 | 1,881,825,088 |
| `qwen35-4b` | 32 | 2,560 | 16 / 4 | 256 | 9,216 | — | 248,320 | 4,205,751,296 |
| `qwen35-9b` | 32 | 4,096 | 16 / 4 | 256 | 12,288 | — | 248,320 | 8,953,803,264 |
| `qwen35-27b` | 64 | 5,120 | 24 / 4 | 256 | 17,408 | — | 248,320 | 26,895,998,464 |
| `olmoe-numerical` | 16 | 1,024 | 8 / 8 | 128 | 1,024 | 16 / 4 | 50,304 | 975,766,528 |
| `olmoe-tiny` | 2 | 128 | 4 / 2 | 32 | 128 | 8 / 2 | 512 | 1,018,880 |
| `olmoe-7b-a1b` | 16 | 2,048 | 16 / 16 | 128 | 1,024 | 64 / 8 | 50,304 | 6,919,161,856 |
| `qwen3moe-tiny` | 2 | 128 | 4 / 2 | 32 | 128 | 8 / 2 | 1,024 | 1,149,696 |
| `qwen3moe-30b-a3b` | 48 | 2,048 | 32 / 4 | 128 | 768 | 128 / 8 | 151,936 | 30,532,122,624 |
| `qwen3moe-235b-a22b` | 94 | 4,096 | 64 / 4 | 128 | 1,536 | 128 / 8 | 151,936 | 235,093,634,560 |
| `qwen4moe-tiny` | 2 | 128 | 4 / 2 | 32 | 128 routed + 128 shared | 8 / 2 | 256 | 1,209,928 |
| `qwen4moe-35b-a3b` | 40 | 2,048 | 16 / 2 | 256 | 512 routed + 512 shared | 256 / 8 | 248,320 | 55,518,065,792 |
| `qwen35moe-tiny` | 2 | 128 | 4 / 2 | 32 | 128 routed + 128 shared | 8 / 2 | 1,024 | 1,283,048 |
| `qwen35moe-35b-a3b` | 40 | 2,048 | 16 / 2 | 256 | 512 routed + 512 shared | 256 / 8 | 248,320 | 34,660,610,688 |
| `qwen35moe-122b-a10b` | 48 | 3,072 | 32 / 2 | 256 | 1,024 routed + 1,024 shared | 256 / 8 | 248,320 | 122,111,526,912 |
| `qwen35moe-397b-a17b` | 60 | 4,096 | 32 / 2 | 256 | 1,024 routed + 1,024 shared | 512 / 10 | 248,320 | 396,346,350,336 |
| `qwen35moe-2.4t-a95b` | 92 | 8,192 | 64 / 4 | 256 | 2,048 routed + 2,048 shared | 512 / 10 | 248,320 | 2,419,804,697,984 |
| `inkling2-mini-tiny` | 4 | 32 | 4 / 2 | 8 | 32 | 4 / 2 | 89 | 86,016 |
| `inkling2-mini` | 24 | 2,304 | 24 / 8 | 128 | 1,152 | 128 / 8 | 200,058 | 26,068,159,488 |

The Inkling rows count physical layers. Three passes over the middle core give
8 visits in the tiny shape and 48 in the published shape. The two vocabularies
in the table count output classes. Their input embeddings have 96 and 201,024
rows respectively.

Dense Qwen 3 uses full attention in every block. Query projection width is
the number of query heads times head width and can exceed model width.
Published Qwen 3.5 decoders use full attention every fourth layer and
DeltaNet in the other three. Their DeltaNet keys and values have width 128.
The dense 0.8B and 2B models use 16 key / 16 value heads, the dense 4B, 9B
and MoE 35B use 16 / 32, the dense 27B uses 16 / 48 and the MoE 122B and
397B use 16 / 64. Qwen3.8-2.4T-A95B uses 16 / 128.

Parameter counts are independent of dtype. Physical storage also depends on
dtype, tensor representations, sharding, and runtime resources.

## Construction

Direct users of the [phase APIs](../../../../docs/python/phases.md) can construct
an ordinary module from a family's `Config`, or declare one on `meta`:

```python
from localmotion_workloads.models.catalog import build_on_meta

model = build_on_meta("qwen35-9b", dtype="bfloat16")
```

This declares model structure. The public client's `Model.from_pretrained(...)`
resolves a checkpoint and uses the registered bounded initializer during worker
startup. Training checkpoints preserve mutable training state separately from
the frozen base; see [saved Plans and checkpoints](../../../../docs/python/advanced/saved-plans.md).

## Precision and LoRA

Choose trainable parameters, LoRA rank/targets and optimizer in the
[client configuration](../../../../docs/python/catalog.md). Each family’s `registration.py` supplies its default adapter targets. Explicit targets replace those defaults;
base weights stay frozen when LoRA is enabled.

For routed MoE, `LoRA(rank=32)` shares the gate and up input factors and the
down output factor across experts within each layer. The defaults also adapt
the always-active MLP and give packed Q/K/V/Z and shared gate/up projections
separate input factors. Use `routed_experts="per_expert"` for independent
expert adapters or `"none"` to skip the routed bank. See [MoE LoRA and Tinker](../../../../docs/python/advanced/build/moe-lora.md)
for the family comparison, packed projection options and EP placement.

Parameter storage overrides, gradient/master/state dtypes and stochastic rounding
are described in [precision](../../../../docs/python/advanced/precision.md).
Family pages document architecture-specific defaults such as Qwen3.5's FP32 decay
parameters and GLM's compressed expert weights.

## Expert parallelism

Select DP or EP in the build candidates. Execution accepts one global batch. The server supplies worker resources and communication bindings.
See the [parallelism reference](../../../../docs/reference/engine/parallelism.rst) for public
configuration and direct-Executor contracts.

The MoE implementations accept an expert factory for sharded execution. Shared
expert construction lives in [models/moe](models/moe); routing and
architecture-specific expert math stay with the model. MLOps owns the distributed
expert kernels and provider dispatch.

## Inputs, outputs and objectives

Public batches use `Datum` records and the model's declared input schema. Shared
packing validates boundaries and scheduled padding before submission. Use the
[objective guide](../../../../docs/python/advanced/objectives.md) for cross entropy,
masked fine-tuning, balancing, policy losses and distillation.

Direct model calls accept tensors and packed sequence metadata. Their family
pages describe any additional inputs. Training uses the shared chunked head
objectives; chunking limits temporary logits without changing token weighting.
