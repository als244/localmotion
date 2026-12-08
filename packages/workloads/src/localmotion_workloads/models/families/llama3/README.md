# Llama 3

GQA attention and a dense SwiGLU MLP in every decoder block, with RMSNorm and
RoPE. Embedding and output-head weights are separate unless `tied_embeddings`
shares them, as the Llama 3.2 presets do.

## Shapes

[config.py](config.py) holds `Config` and `PRESETS`, the named shapes the
[catalog](../../catalog) serves; the
[catalog table](../../../MODELS.md#preset-dimensions-and-parameter-counts) lists
their widths and parameter counts.

| Catalog name | Shape |
|---|---|
| `llama3-numerical` | the exact-scale shape the numerical gate runs |
| `llama3-tiny` | a two-layer smoke-test shape |
| `llama3-1b` | Llama-3.2-1B's decoder, with tied embeddings |
| `llama3-3b` | Llama-3.2-3B's decoder, with tied embeddings |
| `llama3-8b` | Llama-3.1-8B's decoder |
| `llama3-70b` | Llama-3.1-70B's decoder |
| `llama3-405b` | Llama-3.1-405B's decoder |

The published presets use Llama 3 rotary scaling with an original context of
8,192 tokens. The 3.1 presets scale long wavelengths by a factor of 8 and
the 3.2 presets by 32. Short wavelengths keep their original frequencies.
Intermediate wavelengths blend the two frequencies.
`llama3-numerical` and `llama3-tiny` apply no scaling.

## Configuration

| Option | Meaning / default |
|---|---|
| `n_layers`, `d_model` | Number of decoder blocks and residual width |
| `n_heads`, `n_kv_heads` | Query heads and grouped key/value heads; query heads must divide into KV groups |
| `d_ff` | Intermediate width of each dense SwiGLU projection |
| `vocab_size` | Embedding/output-head row count; may include padded vocabulary rows |
| `rope_base` | RoPE base; 500,000 |
| `max_seq_len` | Maximum supported sequence length / rotary-table capacity; 131,072 |
| `tied_embeddings` | Share embedding and output-head weights; false |
| `rope_scaling` | Llama 3's rotary frequency scaling (`factor`, `low_freq_factor`, `high_freq_factor`, `original_max_position_embeddings`), or none; none |
| `norm_epsilon` | Stabilizer of every RMSNorm; 1e-5 |
| `initializer_range` | Standard deviation the catalog initializer draws embeddings and projections from, as Hugging Face does; 0.02 |

`head_dim` is derived as `d_model // n_heads`; the division must be exact.
All shape fields above `rope_base` are required for a custom configuration.
With tied embeddings, freezing or training either name affects the same
Parameter.

## Implementations

[implementations/pytorch.py](implementations/pytorch.py) is the readable
numerical authority; [implementations/mlops.py](implementations/mlops.py) is
its state-dictionary-compatible twin on the operation library. Both expose
`Model`.

## Checkpoint

`checkpoint.py` reads a local Hugging Face Llama 3 checkpoint:
`Llama3Checkpoint(directory)` turns its `config.json` into this family's
`Config` through `config.from_huggingface` (the rotary scaling of Llama 3.1
and 3.2 included; `max_seq_len` stays the configuration's default rotary
capacity unless overridden) and `load_into(model)` writes every parameter once
from the memory-mapped safetensors shards, through a plain tensor or this
rank's rows of an FSDP2 shard. The names map one to one, a tied head is
written once from the embedding, and no projection is permuted: the rotary
tables are computed, and the rotate-half convention matches the checkpoint's.

## Construction

```python
from localmotion_workloads.models.families.llama3.config import PRESETS
from localmotion_workloads.models.families.llama3.implementations.mlops import Model

model = Model(PRESETS["8b"])
```

`localmotion_workloads.models.catalog.build_on_meta("llama3-8b", "mlops", dtype="bfloat16")`
declares the same model on `meta`. The
[model catalog](../../../MODELS.md) covers dtypes, LoRA, inputs and the loss.

## Objectives

The shared [objective components](../../../../../../../docs/python/advanced/objectives.md) provide token
cross entropy and policy objectives. Their head integration bounds temporary
logits by processing token rows in chunks; the planner accounts for the retained
activations and gradients.
