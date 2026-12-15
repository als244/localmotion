# Qwen4 MoE text decoder

The `qwen4moe` family provides `tiny` and `35b-a3b`. The published text checkpoint has 40 decoder blocks, 256 routed experts with top-8 routing, a shared expert, four hyper-connection streams and a per-layer n-gram embedding (Engram). Thirty blocks use gated DeltaNet and ten use indexed attention. The published BF16 text configuration and 1,102 checkpoint tensors account for 55,518,065,792 parameters. The default preset uses text. [Image training](../../../../../../../../docs/python/data.md#packed-images-and-text) adds the frozen vision encoder and projector. Interleaved rotary positions follow the image grid while Engram and sparse attention retain the packed token order. Multi-token prediction remains outside this model.

The checkpoint reader accepts the conditional-generation and text-only prefixes. It reads the Engram shards in numeric order and loads the three integer hash buffers. Packed sequences restart their n-grams, dilated convolution and indexed attention independently. The upstream reference is the released Qwen4 MoE implementation in Transformers 5.26.0. [Transformers source](https://github.com/huggingface/transformers/blob/v5.26.0/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py)

## Checkpoint precision

`Model.from_pretrained` recognizes both the BF16 and FP8 releases from their metadata. Both resolve to `localmotion/qwen4moe@1`. In the FP8 release all 40 blocks store every routed expert's gate, up and down projections in E4M3 with one FP32 scale per 128×128 block. Their shared experts, routers and mixer projections use BF16. The 128 Engram shards store E4M3 values with one shared BF16 scale. The lookup reads selected rows directly from mapped host memory and returns BF16. [Checkpoint configuration](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8/blob/main/config.json)

Frozen expert banks retain their checkpoint representation. On GPUs with compute capability 8.9 or newer, the local grouped expert path quantizes each activation row once per projection with a dynamic scale per 128 input features. Output tiles reuse the quantized activations and scales in forward and input-gradient products, with or without routed-expert LoRA. Older CUDA GPUs use BF16 products with tiled weight decoding. The default for trainable routed banks is a BF16 compute weight. To keep them in their original format, use the model setting below with an FP32 optimizer master. The encoder recomputes the weight scales from the updated master each step. A trainable Engram table uses the default BF16 compute-weight setting.

```python
from localmotion_client import Model

model = Model.from_pretrained(
    "/models/Qwen4-35B-A3B-FP8",
    trainable=("blocks.39.moe.experts.*",),
    config={"trainable_compute_weights": "checkpoint"},
)
```

## Expert parallelism

Use the same `Model.from_pretrained(...)` workload for a local or expert-parallel
run. With default LoRA, shard only `gate_up_weight`, `down_weight`,
`lora_gate_up_b` and `lora_down_a` under `blocks.*.moe.experts.`.
Use `expert_parallel(2, experts=["blocks.*.moe.experts.*"])` for base-weight
training or `routed_experts="per_expert"`.
The [placement example](../../../../../../../../docs/python/advanced/build/moe-lora.md#use-the-same-layout-in-data-and-expert-parallel-training)
keeps gate/up A and down B replicated. Each rank processes its own packed sequences,
holds a slice of the expert axis, and uses the ordinary decoder parameter names.
The same call supports BF16 and block-FP8 checkpoints on Hopper.

Frozen FP8 banks retain their checkpoint payloads and 128×128 weight scales.
The EP expert GEMMs use dynamic activation scales per 128 features, as in local
execution. Trainable banks use the workload's compute-weight policy. Both banks
in an EP layer must have the same compute precision. When a trainable bank
uses BF16 compute, its FP32 master starts from those rounded BF16 values.

## Text fine-tuning

Use `Model.from_pretrained(path, lora=LoRA(rank=16))` for the standard adapter targets. They include the routed and shared MLPs in every block, the full-attention projections, and the DeltaNet input and output projections. The default shares outer factors across routed experts and splits packed Q/K/V/Z and shared gate/up adapters. Routers and shared-expert gates stay frozen. The last-two-block pipeline variants train block 38 and the attention, experts and hyper-connections in block 39 at 64K or 128K. All hard top-k indexers stay frozen. The data-parallel and expert-parallel models expose the same base parameter names. These fine-tuning examples use the data-parallel model. [64K pipeline example](../../../../../../../../examples/pipeline/qwen4/README.md#64k-last-two-blocks) · [128K pipeline example](../../../../../../../../examples/pipeline/qwen4/README.md#128k-last-two-blocks)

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

Long sequences can use the same `projection_chunks` and `moe_chunks` build options as the Qwen3.5 MoE recipe. The routed adapter path processes token assignments in chunks. The causal convolution, DeltaNet recurrence and sparse attention keep their sequence history. The four-stream residual occupies `tokens × 4 × 2048 × 2` bytes in BF16. Account for retained residuals when adding checkpoint boundaries. [Execution chunking](../../../../../../../../docs/python/advanced/build/chunking.md)

The checkpoint's 2,048-token index budget selects 512 complete four-token blocks plus the causal tail. Qwen4 tells MLOps that columns follow the physical order of the four-token
groups. The long-sequence BF16 indexer can then skip future columns, reuse
each key tile across four heads and rank each row in shared memory. With
CUB headers available, score scratch takes 64 MiB at 64K and 128 MiB at
128K. At 256K it takes 256 MiB on SM90 or 128 MiB on other GPUs. Equal scores favor the earlier physical block, and selections respect packed sequence boundaries.

On a single RTX 5090 with 188 GiB of host RAM, the earlier per-expert rank-16 LoRA configuration completed an update on one 98,304-token sequence with 4,096-token projection and expert chunks, `retention=["attention-input"]`, and an extra checkpoint boundary at `*blocks.1.attn_hyper_connection`. Its Plan peaked at 30.65 GiB on device and 176.58 GiB in host spill. Training the final two base blocks completed a 131,072-token update with the same chunks and an additional boundary at `*blocks.*.mlp_hyper_connection`. Its Plan peaked at 31.25 GiB on device and 130.13 GiB in spill. Both runs used FP32 gradients, masters and AdamW moments.

The same 4,096-token chunks and block 1 boundary also completed an update on 106,496 tokens with BF16 gradient, master and moment storage and stochastic rounding. The planner reported 31.19 GiB on device and 176.28 GiB in host spill. The depthwise SiLU convolution uses 64-bit addresses when a strided QKV projection or its gradient spans more than 2³¹ elements. It reads that projection directly and reconstructs the preactivation during backward.

At 131,072 tokens, 2,048-token projection and expert chunks bound token-local work. A four-stream BF16 residual or its gradient still occupies 2 GiB when it crosses a region boundary. Keeping the scalar RMSNorm weight offsets inside the chunk reduced one ordinary DeltaNet block’s LoRA backward workspace from 25.086 to 23.668 GiB. The original measurement required mapped host backing for four read-only task inputs to let the unchanged kernels finish. With the revised layout and the stochastic BF16 optimizer, that block's live inputs and outputs exceeded the device budget by 1.176 GiB. A separate FP32-optimizer layout with a checkpoint cut before every mixer fit a simulated 31.35 GiB device budget by using 253.53 GiB of host spill, including 135.01 GiB of saved activations.

Qwen4 runs all 16 DeltaNet Q/K heads together by default, including when projections or experts use token chunking. To opt in, set `linear_attention_head_chunks` in `text_build_candidates`. For this checkpoint, `[8]` gives two groups, `[4]` gives four, and `[0]` selects the default. Each group preserves the complete sequence and its document boundaries in forward and backward.

In an isolated 128K DeltaNet backward replay, two groups reduced workspace to 22.182 GiB and increased block time from 540.5 to 560.6 ms. Four groups used 18.665 GiB and took 585.4 ms.

For the last two base blocks, a 163,840-token document completed an FP32 AdamW update using 2,048-token projection and expert chunks. The plan peaked at 31.06 GiB on device and 143.51 GiB in host spill. This case used `attention-input` retention and the following `before_modules@1` patterns in addition to the standard decoder block boundaries.

```python
[
    "*blocks.1.attn_hyper_connection",
    "*blocks.*.mixer",
    "*blocks.*.mlp_hyper_connection",
    "*blocks.38.mixer.lin_norm",
    "*blocks.3[89].moe",
    "*blocks.39.attn_hyper_connection",
]
```

Adding `*blocks.3[89].moe.shared` to those patterns and reducing both chunk sizes to 1,024 supported a 196,608-token update on the same GPU. The plan used 31.25 GiB on device and 150.64 GiB in host spill. Block 38's DeltaNet backward used 22.64 GiB of workspace. Its recurrent state and state gradient each store a BF16 128 × 128 matrix for every chunk slot and value head. With 3,074 slots and 32 heads, each allocation occupied 3.002 GiB.

At 212,992 tokens every task completed measurement, but the planner rejected the schedule at 31.4 GiB device and 188.4 GiB spill. At 262,144 tokens block 38 backward exhausted physical device memory during measurement, requesting 2 GiB with 374 MiB free. These lengths describe a single document per update with the final two blocks trainable.

The following historical comparisons used per-expert LoRA with shared MLPs frozen and one input factor for packed Q/K/V/Z. The full-checkpoint FP32 reference checked two AdamW updates on a 16-token document. All 360 active adapter tensors and all 41 active tensors in the last two base blocks met the gradient, master update and moment thresholds in their respective runs. At BF16 with four 32,768-token documents, both public losses stayed within 1% of the independent reference before and after the update. The sampled gradient relative L2 errors were 17.84% for LoRA and 2.75% for the last two blocks, above the 2.5% bound. [Training reference and comparison commands](../../../../../../../../qualification/reference/training/qwen4/README.md)

In a 2,304-token BF16 diagnostic, each implementation received identical block inputs and incoming gradients. Giving them the same top-eight expert IDs raised the aggregate LoRA gradient cosine from 0.999877 to 0.999968 and the final-two-block cosine from 0.999980 to 0.999986. Both computed routing probabilities and their derivatives independently. Sampled gradients for every active tensor in both modes met the thresholds with matched IDs. With independently computed activations and backward passes, the first-step gradient relative L2 errors were 9.05% for LoRA and 3.59% for the last two blocks even with the same expert IDs.

With independent routing, 2,048-token projection and expert chunks, and one 2,304-token document, the public pipeline completed a full-checkpoint AdamW update in each mode. Against Transformers with FP32 routing, the sampled gradient relative L2 was 44.75% for LoRA and 13.04% for the last two blocks. LoRA’s post-update loss was 2.02991 versus 2.05689 in the reference, a 1.31% difference. The last-two-block loss was 2.24126 versus 2.24049, a 0.035% difference.

## Engram placement and training

Qwen4 freezes the Engram table by default. For LoRA and for training other
layers, Build selects `"ssd"`. The 38.15 GiB BF16 table or 19.07 GiB FP8
table stays in the checkpoint files. Keep them available and unchanged on a
fast local filesystem while the worker runs. The worker reads missing rows
into pinned spill. A GPU kernel reads the rows and slot indices directly.
Measure times a populated cache. Execute also pays for ID processing and
any file reads that cannot overlap GPU work.

The published checkpoint requests 16 rows per token. At 65,536 tokens the
default BF16 configuration reserves two 264 MiB buffers per worker. Queue
one batch ahead to let the worker compute n-gram IDs from the next batch's
tokens and document lengths and fill its buffer in parallel. The current
batch retains its buffer for backward recomputation. If pinned memory is
tight, set `ssd_cache_rows={"*.ngram_embedding.weight": 262_144}` in
`BuildOptions` to use a single 66 MiB buffer and four synchronous windows.

When the full table fits in pinned spill, you can avoid file reads during
training by overriding the placement at Build. Include the full table in
the spill budget for this option.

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

The table's ordinary parameter name is `blocks.1.ple.ple_embedding.ngram_embedding.weight` for the published model. `trainable=("*",)` trains the whole text model including this table. `trainable=(table,)` trains only the selected table. Either selection automatically uses `"host"` for this table. Build rejects an explicit `"ssd"` override for a trainable table.

A single-rank worker can train the mapped table. A replicated table can be frozen across ranks. Training uses a dense mapped gradient by default. For a single-rank step with FP32 gradient accumulation and MLOps AdamW, set `BuildOptions(mapped_parameters={table: "host"}, sparse_gradient_rows={table: 65536})`. Size the capacity for distinct rows across the optimizer update, including accumulation. The compact gradient reserves two hash slots per requested row and a status row. Each slot holds an int32 row ID and an FP32 gradient vector. Repeated IDs share the same slot. AdamW streams the mapped weights and moments, reading zero gradients for missing rows so that momentum and weight decay follow ordinary AdamW. Its moments and an optional master weight still require table-sized backing.
