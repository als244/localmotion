# Qwen 3.5 MoE

Three Gated DeltaNet blocks followed by gated GQA, repeating through the
network, with MoE after every mixer. The default shape follows the text decoder
of [Qwen3.5-35B-A3B](https://huggingface.co/Qwen/Qwen3.5-35B-A3B/blob/main/config.json).
It has a shared SwiGLU expert with a learned sigmoid gate, zero-centered RMSNorm,
and normalized top-k routed probabilities. The checkpoint's vision encoder and
multi-token prediction module are outside this text model.

The recurrent decay parameters `A_log` and `dt_bias` keep FP32 storage and
gradients by default when the surrounding projections use BF16, as in the dense
variant. Family registration declares these defaults for shared training setup.

## Shapes

[config.py](config.py) holds `Config` and `PRESETS`, the named shapes the
[catalog](../../../catalog) serves; the
[catalog table](../../../../MODELS.md#preset-dimensions-and-parameter-counts) lists
their widths and parameter counts.

| Catalog name | Shape |
|---|---|
| `qwen35moe-tiny` | a two-layer smoke-test shape, one DeltaNet block then one full-attention block, eight routed experts and a shared one |
| `qwen35moe-35b-a3b` | Qwen3.5-35B-A3B's text decoder |
| `qwen35moe-122b-a10b` | Qwen3.5-122B-A10B, with 8 of 256 routed experts active per token |
| `qwen35moe-397b-a17b` | Qwen3.5-397B-A17B, with 10 of 512 routed experts active per token |

## Configuration

`Config` shares its fields with Qwen 3 MoE through
[MoE configuration](../moe/config.py); the
[Qwen 3 MoE README](../qwen3moe/README.md#configuration) tabulates every
field with both families' defaults. This family's defaults are 40 layers of
width 2,048, 16/2 heads of width 256, 256 experts of width 512 and top-8, a
512-wide shared expert, a 248,320-row vocabulary, 262,144 positions, RoPE base
1e7 on a quarter of each head, zero-centered norms, gated attention and a
full-attention block every fourth layer.

## Implementations

[`Qwen35MoE`](../moe/model.py) composes Qwen’s attention, routed experts and language-model head. Both Qwen mixture families use this backbone. By default experts run locally. Supplying an expert-parallel group shards the expert banks across ranks. [Expert construction](../../../../MODELS.md#expert-parallelism)

## Checkpoint

`checkpoint.py` reads a local Hugging Face Qwen 3.5 MoE checkpoint, the
vision-language model whose text decoder's keys begin
`model.language_model.` (the vision tower and the multi-token-prediction
head are ignored): `Qwen35MoECheckpoint(directory)` turns the `text_config`
into this family's `Config` through `config.from_huggingface` and
`load_into(model)` writes every parameter once, through a plain tensor or
this rank's rows of an FSDP2 shard. The full-attention query projection keeps
the checkpoint's per-head interleaving of queries and gates, which this
family's attention splits per head; the other attention and linear-attention
parameters load as the dense Qwen 3.5 family's do; the routed experts are
the checkpoint's fused banks, `mlp.experts.gate_up_proj` of shape
`[E, 2I, H]` with each expert's gate rows before its up rows and
`mlp.experts.down_proj` of `[E, H, I]`, which are `moe.experts.gate_up_weight` and `moe.experts.down_weight` as they
are; the shared expert's gate and up projections join as its `gate_up`.

## Construction

```python
from localmotion_workloads.models.families.qwen.qwen35moe.config import PRESETS
from localmotion_workloads.models.families.qwen.moe.model import Qwen35MoE

model = Qwen35MoE(PRESETS["35b-a3b"])
```

`localmotion_workloads.models.catalog.build_on_meta("qwen35moe-35b-a3b", dtype="bfloat16")`
declares the same model on `meta`. The
[model catalog](../../../../MODELS.md) covers dtypes, LoRA, inputs and the loss.


LoRA defaults are declared in [the family registration](registration.py), shared by the family's
implementations; explicit caller targets override the defaults. DeltaNet
`w_ba` (beta/decay) stays frozen. Packed QKV+Z and the output projection remain
targets, alongside the full-attention projections and the routed experts.
