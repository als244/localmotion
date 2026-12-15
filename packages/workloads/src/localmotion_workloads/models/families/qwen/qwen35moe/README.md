# Qwen 3.5 MoE

Three Gated DeltaNet blocks followed by gated GQA, repeating through the
network, with MoE after every mixer. The default shape follows the text decoder
of [Qwen3.5-35B-A3B](https://huggingface.co/Qwen/Qwen3.5-35B-A3B/blob/main/config.json).
It has a shared SwiGLU expert with a learned sigmoid gate, zero-centered RMSNorm,
and normalized top-k routed probabilities. The default preset uses text.
[Image training](../../../../../../../../docs/python/data.md#packed-images-and-text)
adds the frozen vision encoder and projector. Multi-token prediction remains
outside this model.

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
| `qwen35moe-2.4t-a95b` | Qwen3.8-2.4T-A95B, with 10 of 512 routed experts active per token |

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

The reader accepts text weights under `model.` and multimodal checkpoints with
text weights under `model.language_model.`. For Qwen3.8-2.4T-A95B it loads the
embedding, all 92 decoder blocks, final norm and language-model head. The separate
`mtp.*` weights belong to the optional multi-token prediction head.

For a local checkpoint, `Qwen35MoECheckpoint(directory).load_into(model)`
fills ordinary parameters or the rank-local rows of FSDP2 shards. The reader
preserves the interleaved query and gate rows for each attention head. It packs
the shared expert's gate and up projections into `moe.shared.gate_up.weight`.

The Qwen3.8 BF16 checkpoint stores fused `mlp.experts.gate_up_proj` and
`mlp.experts.down_proj` banks. They map to `moe.experts.gate_up_weight` of shape
`[experts, 2 × intermediate, hidden]`, with gate rows first, and
`moe.experts.down_weight` of shape `[experts, hidden, intermediate]`.
The FP8 checkpoint stores gate, up and down per expert, each with one BF16
scale per 128 × 128 weight block. Loading keeps frozen expert payloads in
E4M3 and widens their scales exactly to FP32. Trainable banks use BF16 compute
weights by default. Set `config={"trainable_compute_weights": "checkpoint"}`
to requantize those banks from the floating masters after each optimizer update.

`Model.from_pretrained` selects the expert storage from checkpoint metadata.
Both releases resolve to `localmotion/qwen35moe@1` and use the same parameter
names, LoRA targets and trainable patterns. [BF16 checkpoint](https://huggingface.co/Qwen/Qwen3.8-2.4T-A95B) · [FP8 checkpoint](https://huggingface.co/Qwen/Qwen3.8-2.4T-A95B-FP8)

```python
from localmotion_client import Model

bf16 = Model.from_pretrained("Qwen/Qwen3.8-2.4T-A95B")
fp8 = Model.from_pretrained("Qwen/Qwen3.8-2.4T-A95B-FP8")
```

If the checkpoint is already on shared storage, pass its absolute directory
to `Model.from_pretrained`, for example
`Model.from_pretrained("/models/Qwen3.8-2.4T-A95B-FP8")`. Workers validate
the index and shard headers in place. The file-ordered reader copies weights
with matching dtypes and layouts directly into host storage. Expert-parallel
workers read only their own expert rows. On Linux, vectored reads place BF16
gate and up rows in the interleaved order the kernel expects. FP8 scales and
promoted trainable weights use bounded CPU conversions.

## Construction

```python
from localmotion_workloads.models.families.qwen.qwen35moe.config import PRESETS
from localmotion_workloads.models.families.qwen.moe.model import Qwen35MoE

model = Qwen35MoE(PRESETS["35b-a3b"])
```

`localmotion_workloads.models.catalog.build_on_meta("qwen35moe-35b-a3b", dtype="bfloat16")`
declares the same model on `meta`. The
[model catalog](../../../../MODELS.md) covers dtypes, LoRA, inputs and the loss.

The [default LoRA targets](registration.py) include full attention,
DeltaNet Q/K/V/Z and output projections, and the shared MLP and routed experts.
Packed Q/K/V/Z projections have separate input factors. DeltaNet
`w_ba` (beta/decay) stays frozen. Explicit targets replace the defaults.
The shared MLP also has separate gate and up input factors. Routed experts
share the gate and up input factors and the down output factor within each
layer. The router and shared-expert gate stay frozen.
