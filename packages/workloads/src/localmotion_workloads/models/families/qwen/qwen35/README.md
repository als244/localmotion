# Dense Qwen 3.5

A repeating hybrid of Gated DeltaNet and gated GQA, followed by a dense SwiGLU
MLP in every block. `full_attention_interval=4` means three DeltaNet blocks,
then one full-attention block. This family has no routed experts.

The recurrent decay parameters `A_log` and `dt_bias` keep FP32 storage and
gradients by default when the surrounding projections use BF16, as in the MoE
variant. Family registration declares these defaults for shared training setup.

## Shapes

[config.py](config.py) holds `Config` and `PRESETS`, the named shapes the
[catalog](../../../catalog) serves; the
[catalog table](../../../../MODELS.md#preset-dimensions-and-parameter-counts) lists
their widths and parameter counts. The published sizes count the text decoder.
[Image training](../../../../../../../../docs/python/data.md#packed-images-and-text)
adds the frozen vision encoder and projector. Multi-token prediction remains
outside this model.

| Catalog name | Shape |
|---|---|
| `qwen35-numerical` | the exact-scale shape the numerical gate runs |
| `qwen35-tiny` | a two-layer smoke-test shape, one DeltaNet block then one full-attention block |
| `qwen35-0.8b` | Qwen3.5-0.8B's text decoder, with tied embeddings |
| `qwen35-2b` | Qwen3.5-2B's text decoder, with tied embeddings and 262,144 positions |
| `qwen35-4b` | Qwen3.5-4B's text decoder, with tied embeddings |
| `qwen35-9b` | Qwen3.5-9B's text decoder |
| `qwen35-27b` | Qwen3.5-27B's text decoder, 262,144 positions |

## Configuration

| Options | Meaning / defaults |
|---|---|
| `n_layers`, `d_model`, `d_ff`, `vocab_size` | Decoder depth, residual width, dense MLP width, vocabulary rows |
| `full_attention_interval` | Full attention every Nth block, counting from 1 |
| `n_heads`, `n_kv_heads`, `head_dim` | Full-attention query/KV heads and per-head width |
| `partial_rotary_factor` | Fraction of each attention head using RoPE; 0.25 in every preset |
| `lin_k_heads`, `lin_v_heads` | DeltaNet key/value head counts; value heads must divide into key-head groups |
| `lin_k_head_dim`, `lin_v_head_dim` | DeltaNet key/value head widths |
| `lin_conv_kernel` | Depthwise causal-convolution width |
| `rope_base` | 10,000,000 |
| `tied_embeddings` | Share embedding and output-head weights. Enabled for `0.8b`, `2b` and `4b`. |
| `max_seq_len` | Rotary-table capacity. Published presets use 262,144 positions except `9b`, which uses 131,072. |
| `norm_epsilon` | RMSNorm epsilon. Published presets use 1e-6. |
| `zero_centered_norm` | Published presets store RMSNorm gains as offsets from one, except for the DeltaNet output norm. |
| `initializer_range` | Standard deviation the catalog initializer draws embeddings and projections from, as Hugging Face does; 0.02 |

Full-attention projection width is `n_heads * head_dim` and may differ from
`d_model`. The rotary width must be positive and even. With tied embeddings,
freezing or training either name affects the same Parameter.

## Implementations

[implementations/pytorch/](implementations/pytorch) is the readable
numerical authority; [implementations/mlops.py](implementations/mlops.py) is
its state-dictionary-compatible twin on the operation library, whose DeltaNet
mixer lives in [Qwen’s DeltaNet layer](../delta_net.py) because the Qwen
mixture families use it too. Both expose `Model`.

The PyTorch reference separates full attention (`attention.py`), convolution and
linear attention (`linear_attention.py`), the recurrence and its custom-op
registration (`delta_rule/`), and decoder assembly (`model.py`).

## Checkpoint

`checkpoint.py` reads a local Hugging Face Qwen 3.5 checkpoint, the
vision-language model whose text decoder's keys begin
`model.language_model.`. The default text preset skips the vision tower.
`Qwen35Checkpoint(directory)` turns the `text_config` into this family's
`Config` through `config.from_huggingface` and `load_into(model)` writes
every parameter once, through a plain tensor or this rank's rows of an FSDP2
shard. A full-attention block's query projection carries the attention gate,
interleaved per head in the checkpoint and split into all queries then all
gates here, so its rows are reordered on load; a linear-attention block's
`w_qkvz` is `in_proj_qkv` followed by `in_proj_z` and its `w_ba` is
`in_proj_b` followed by `in_proj_a`.

## Construction

```python
from localmotion_workloads.models.families.qwen.qwen35.config import PRESETS
from localmotion_workloads.models.families.qwen.qwen35.implementations.mlops import Model

model = Model(PRESETS["9b"])
```

`localmotion_workloads.models.catalog.build_on_meta("qwen35-9b", "mlops", dtype="bfloat16")`
declares the same model on `meta`. The
[model catalog](../../../../MODELS.md) covers dtypes, LoRA, inputs and the loss.

The [default LoRA targets](registration.py) include full attention,
DeltaNet Q/K/V/Z and output projections, and the dense MLP.
Packed Q/K/V/Z projections have separate input factors. DeltaNet
`w_ba` (beta/decay) stays frozen. Explicit targets replace the defaults.
