# Qwen4 MoE text decoder

The `qwen4moe` family provides `tiny` and `35b-a3b`. The published text checkpoint has 40 decoder blocks, 256 routed experts with top-8 routing, a shared expert, four hyper-connection streams and a per-layer n-gram embedding (Engram). Thirty blocks use gated DeltaNet and ten use indexed attention. The published Qwen4 text configuration and 1,102 checkpoint tensors account for 55,518,065,792 parameters. This family accepts text inputs. The multimodal checkpoint also contains a vision encoder and multi-token prediction weights.

The checkpoint reader accepts the conditional-generation and text-only prefixes. It reads the Engram shards in numeric order and loads the three integer hash buffers. Packed sequences restart their n-grams, dilated convolution and indexed attention independently. The upstream reference is the released Qwen4 MoE implementation in Transformers 5.26.0. [Transformers source](https://github.com/huggingface/transformers/blob/v5.26.0/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py)

## Text fine-tuning

Use `Model.from_pretrained(path, lora=LoRA(rank=16))` for the standard adapter targets. They include the routed experts' fused gate/up and down banks in every block, the full-attention projections, and the DeltaNet input and output projections. Use `Model.from_pretrained(path, trainable=("blocks.38.*", "blocks.39.*"))` to train the final two blocks of the published decoder. The data-parallel and expert-parallel models expose the same base parameter names. These fine-tuning examples use the data-parallel model.

Short sequences use the existing causal FlashAttention path. For longer sequences, the indexer averages its key features over each completed group of four tokens. Each query ranks those groups by summing rectified dot products from four index heads. It selects up to 512 complete groups and includes the visible part of the unfinished group. The main attention then uses the original key and value rows, with 16 query heads sharing two KV heads. Packed documents have independent positions, groups and attention boundaries.

MLOps scores compressed keys in tiles and applies grouped-query sparse attention directly to the selected rows. Nsight Systems displays the fused CUDA kernels as `mlops_selected_block_gqa_forward` and `mlops_selected_block_gqa_backward`. Both support FP16 and BF16. The text decoder also has an eager FP32 reference path.

On CUDA, per-stream RMSNorm reuses the tiled MLOps reduction with one learned gain vector per stream. The Qwen4 stream mixer applies a sigmoid to each feature and averages the gated features across streams. Residual injection broadcasts one learned scalar gate per stream. Both operations have fused forward and backward kernels. The Engram gate combines its key and query normalizations with their dot product. Packed n-gram hashing and the dilated lexical convolution also run as fused operations.

With frozen stream gains, the compiled RMSNorm input gradient can fuse the incoming branch sums and the outgoing skip addition into one row reduction. Dense low-rank adapters on supported CUDA shapes add their update inside the low-rank GEMM, preserving the interleaved query and gate layout.

Both graph-pair variants retain the indexer's discrete block starts and the attention log-sum-exp values. At 32,768 tokens these tensors occupy 64.125 MiB and 2 MiB per sparse layer and microbatch. The default `cost-input` policy replays the attention forward when recomputing a block. The `cost-attention` policy also retains the 256 MiB BF16 attention result, so that block needs only the backward kernel. The planner can spill retained activations between uses.

A 32K sequence fits in one physical microbatch. To accumulate four such sequences per optimizer update, pass the following geometry to Build and Plan. The chunk sizes determine how many tokens run together inside token-local projections and expert operations. The attention window and packed boundaries still cover the complete sequence.

```python
from localmotion_client import BatchConfig
from localmotion_client.text import text_build_candidates

build_candidates = text_build_candidates(
    microbatch_tokens=[32768],
    max_sequences_per_microbatch=1,
    max_sequence_length=32768,
    projection_chunks=[0],
    moe_chunks=[0],
    retention=["cost-attention"],
)
global_batch = BatchConfig(
    limits={"token_capacity": 131072, "max_sequences": 4, "max_sequence_length": 32768}
)
```

Long sequences can use the same `projection_chunks` and `moe_chunks` build options as the Qwen3.5 MoE recipe. The routed adapter path processes token assignments in chunks. The causal convolution, DeltaNet recurrence and sparse attention keep their sequence history. Above 8,192 candidate blocks, the CUDA indexer ranks 4,096 candidates per tile and merges the best candidates, with ties resolved by physical block order. The published 2,048-token index budget keeps 512 complete blocks plus the causal tail. The four-stream residual occupies `tokens × 4 × 2048 × 2` bytes in BF16. Account for retained residuals when adding checkpoint boundaries. [Execution chunking](../../../../../../../../docs/python/advanced/build/chunking.md)

On a single RTX 5090 with 188 GiB of host RAM, rank-16 LoRA completed an update on one 98,304-token sequence with 4,096-token projection and expert chunks, `retention=["attention-input"]`, and an extra checkpoint boundary at `*blocks.1.attn_hyper_connection`. Its Plan peaked at 30.65 GiB on device and 176.58 GiB in host spill. Training the final two base blocks completed a 131,072-token update with the same chunks and an additional boundary at `*blocks.*.mlp_hyper_connection`. Its Plan peaked at 31.25 GiB on device and 130.13 GiB in spill. Both runs used FP32 gradients, masters and AdamW moments.

## Engram placement and training

The published Engram table occupies 40,960,917,504 bytes in BF16. It defaults to frozen in the pinned host spill pool. Build accepts ordinary PyTorch parameter names or glob patterns for placement. The same options work with other compatible embeddings. Kernels read pinned spill pages using their CUDA device pointers. Include the full table in the host spill budget.

```python
from localmotion_client import BuildCandidates, BuildCase, LoRA, Model
from localmotion_client.preparation import BuildOptions

table = "*.ple.ple_embedding.ngram_embedding.weight"
model = Model.from_pretrained("/models/Qwen4-35B-A3B", lora=LoRA(rank=16))
candidates = BuildCandidates(
    cases=[BuildCase(2048, build=BuildOptions(mapped_parameters={table: "host"}))],
    microbatch_limits={"max_sequence_length": 2048, "max_sequences": 8},
)
```

The table's ordinary parameter name is `blocks.1.ple.ple_embedding.ngram_embedding.weight` for the published model. `trainable=("*",)` trains the whole text model including this table. `trainable=(table,)` trains only the selected table.

A single-rank worker can train the mapped table. A replicated table can be frozen across ranks. Training uses a dense mapped gradient by default. For a single-rank step with FP32 gradient accumulation and MLOps AdamW, set `BuildOptions(mapped_parameters={table: "host"}, sparse_gradient_rows={table: 65536})`. Size the capacity for distinct rows across the optimizer update, including accumulation. The compact gradient reserves two hash slots per requested row and a status row. Each slot holds an int32 row ID and an FP32 gradient vector. Repeated IDs share the same slot. AdamW streams the mapped weights and moments, reading zero gradients for missing rows so that momentum and weight decay follow ordinary AdamW. Its moments and an optional master weight still require table-sized backing.
