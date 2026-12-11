# MoE LoRA and Tinker

**Sharing factors across routed experts reduces the number of trainable
scalars. Packing projections together can reduce the tensor count without
changing the scalar count.** For Qwen4-35B-A3B at rank 4, the LocalMotion
default trains 234,004,480 scalars in 360 tensors. Changing only the routed
layout brings that to 67,215,360 scalars in the same 360 tensors. Matching
the other Tinker targets brings it to 69,181,440 scalars in 520 tensors.
The corresponding Tinker export contains 860 tensors.

At **rank 32**, the same three LocalMotion configurations train
1,872,035,840, 537,722,880 and 553,451,520 scalars, respectively. The tensor
counts stay fixed. These differences matter for gradients and AdamW state.
Step time also depends on the shapes of the matrix products and reductions.

## Choose the routed layout

```python
from localmotion_client import LoRA, Model

model = Model(
    "qwen4moe",
    config={"preset": "35b-a3b"},
    lora=LoRA(
        rank=4,
        alpha=32,
        routed_experts="shared_outer",
        shared_experts=True,
        split_projections=True,
    ),
)
```

- `routed_experts="per_expert"` is the default. Each expert has its own
  adapter for packed gate/up and another for down. Its gate and up use one
  input factor A.
- `routed_experts="shared_outer"` gives gate and up distinct A matrices.
  Every expert in the layer uses those two matrices and a common down B.
  Each expert still learns its own gate B, up B and down A. Sharing stops
  at the layer boundary.
- `routed_experts="none"` omits routed adapters. Other selected modules
  still train.
- `shared_experts=True` also targets the always-active MLP in families
  that have one. This is independent of how the routed adapters share
  weights. Its routing gate stays frozen.
- `split_projections=True` gives each projection its own A within supported
  packed linear layers, including Qwen Q/K/V/Z and shared MLP gate/up.
  It leaves the routed layout unchanged. Both switches default to `False`.

The example chooses the targets observed for Qwen4. Use
[`parameter_summary(workload)`](trainable-parameters.md#inspect-a-workload-on-cpu)
to inspect a specific recipe on CPU. Selecting explicit `targets` replaces
the family defaults. The base model and output head remain frozen here.

## What one routed layer stores

Let E be the number of routed experts, D the model width, F the intermediate
width of one expert and r the adapter rank. For an input vector x the adapter
adds `(alpha / r) B A x` to the base projection. Shapes below use
`[output, input]` after the expert axis. Each column packs all experts.

| LocalMotion parameter | Per expert | Shared outer | Corresponding Tinker export |
| --- | --- | --- | --- |
| `lora_gate_up_a` | `[E,r,D]` | `[1,2r,D]` | `w1` and `w3` A, each `[1,r,D]` |
| `lora_gate_up_b` | `[E,2F,r]` | `[E,2F,r]` | `w1` and `w3` B, each `[E,F,r]` |
| `lora_down_a` | `[E,r,F]` | `[E,r,F]` | `w2` A, `[E,r,F]` |
| `lora_down_b` | `[E,D,r]` | `[1,D,r]` | `w2` B, `[1,D,r]` |

The default costs `E r (2D + 3F)` trainable scalars per layer. Shared
outer costs `3r (D + EF)`. Both use four LocalMotion parameter tensors.
The Tinker exports checked below use six keys per routed layer. Top-k affects
how much work a token does, while all E experts contribute to parameter
storage. Changing the rank scales both scalar totals linearly.

For Qwen4, `E=256`, `D=2048`, `F=512` and `r=4`. Across 40 routed layers
the count falls from 230,686,720 to 63,897,600. Adapting the always-active
MLPs with separate gate/up adds 1,228,800 scalars. Separate Q/K/V/Z input
factors in 30 linear-attention layers add another 737,280. Together those
explain the gap between 67,215,360 and 69,181,440.

## LocalMotion across MoE families

These CPU inventories use rank 4, default targets and a frozen head.
Only `routed_experts` varies. The three layout columns count **trainable
scalars in the whole model**. The last column counts trainable PyTorch
parameter tensors for either layout. With `none` subtract four tensors per
routed layer. Each count excludes frozen weights, gradients, optimizer
state and parallel replicas.

| Model | Routed layers × E | Per expert | Shared outer | None | Tensors with routed LoRA |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3-30B-A3B | 48 × 128 | 160,628,736 | 61,145,088 | 3,342,336 | 576 |
| Qwen3-235B-A22B | 94 × 128 | 628,744,192 | 239,099,904 | 12,705,792 | 1,128 |
| Qwen3.5 / 3.6-35B-A3B | 40 × 256 | 234,004,480 | 67,215,360 | 3,317,760 | 360 |
| Qwen3.5-122B-A10B | 48 × 256 | 459,816,960 | 159,596,544 | 6,832,128 | 432 |
| Qwen3.5-397B-A17B | 60 × 512 | 1,393,274,880 | 389,591,040 | 9,154,560 | 540 |
| Qwen3.8-2.4T-A95B | 92 × 512 | 4,271,579,136 | 1,193,615,360 | 26,943,488 | 828 |
| Qwen4-35B-A3B | 40 × 256 | 234,004,480 | 67,215,360 | 3,317,760 | 360 |
| GLM-5.3 | 75 × 256 | 1,442,778,624 | 504,589,824 | 27,201,024 | 1,098 |
| GLM-5.3-Flash | 42 × 288 | 704,512,000 | 310,214,656 | 10,878,976 | 568 |
| Inkling-2-Mini | 24 × 128 | 100,761,600 | 44,802,048 | 1,671,168 | 288 |
| OLMoE-7B-A1B | 16 × 64 | 30,408,704 | 14,024,704 | 1,048,576 | 192 |

## Compare with Tinker

The comparison uses rank 4, `train_attn=True`, `train_mlp=True` and
`train_unembed=False`. Live checks used Tinker adapter exports on
2026-12-11. For each one, unpacking LocalMotion's projections and normalizing
the layer and projection names gave an exact match for every exported factor
name and shape. The Tinker column counts **safetensors keys**. The service's
internal tensor count is unknown. This check establishes layout and target
coverage only. Initial values, numeric precision, routing and training
trajectories can differ.

For rows marked *Cookbook* the only evidence is the pinned
[Tinker Cookbook component counts](https://github.com/thinking-machines-lab/tinker-cookbook/blob/17b46ad987955559cee37195b0ee09f90897e4a0/tinker_cookbook/hyperparam_utils.py#L145-L248).
We multiplied `mlp + attn` by four. A matching total alone cannot establish
the shapes. A dash means no corresponding inventory was checked.

| Model | Evidence | LocalMotion scalars after target alignment | Tinker scalars | LocalMotion tensors | Tinker keys |
| --- | --- | ---: | ---: | ---: | ---: |
| Qwen3-30B-A3B | Cookbook | 61,145,088 | 61,145,088 | 576 | — |
| Qwen3-235B-A22B-Instruct-2507 | Cookbook | 239,099,904 | 239,099,904 | 1,128 | — |
| Qwen3.5-35B-A3B-Base | Live | 69,181,440 | 69,181,440 | 520 | 860 |
| Qwen3.6-35B-A3B | Live | 69,181,440 | 69,181,440 | 520 | 860 |
| Qwen3.5-397B-A17B | Live | 395,489,280 | 395,489,280 | 780 | 1,290 |
| Qwen4-35B-A3B | Live | 69,181,440 | 69,181,440 | 520 | 860 |
| GLM-5.3 | Cookbook | 497,106,432 | 497,106,432 | 1,236 | — |
| GLM-5.3-Flash | Live | 311,058,432 | 311,058,432 | 776 | 860 |
| Inkling-2-Mini | Live | 45,576,192 | 45,576,192 | 384 | 432 |
| Llama-3.1-8B (dense) | Cookbook | 10,485,760 | 10,485,760 | 448 | — |
| Qwen3-8B (dense) | Live | 10,911,744 | 10,911,744 | 504 | 504 |
| Qwen3.5-9B (dense) | Live | 10,813,440 | 10,813,440 | 352 | 496 |

No corresponding Tinker inventory was verified for Qwen3.5-122B,
Qwen3.8-2.4T or OLMoE. The dense Qwen families above and Llama 3 have
no routed bank. Changing `routed_experts` leaves their counts unchanged.
The `regression` example has no MoE or Tinker counterpart.

### Which other targets change the totals?

- **Qwen3 MoE** uses shared outer alone. For **Qwen3.5 MoE, Qwen3.6 MoE
  and Qwen4**, also enable both switches shown above. The 340 additional
  Qwen4 export keys come from splitting routed gate/up (80), shared
  gate/up (80) and linear-attention Q/K/V/Z (180). The dense Qwen3.5
  comparison only needs split projections.
- **GLM** adds the always-active expert projections. Include the dense
  prefix MLPs and routed MLPs. For attention, include `q_a_proj`,
  `kv_a_proj_with_mqa` and `o_proj` in the compressed layers and Q/K/V/O
  in the ordinary attention layers. Omit `q_b_proj` and `kv_b_proj`.
  The Flash export has two more keys for each of 42 packed routed layers.
- **Inkling-2-Mini** adds `wr_du` and `gate_attn` to `wq_du`, `wk_dv`,
  `wv_dv` and `wo_ud` in each attention layer. Each of its 24 routed
  layers contributes two additional export keys.

These are the explicit target lists for the two published models with
additional attention choices. They use zero-based layer numbers. GLM's
first three MLPs are dense and the remaining 42 are routed.

```python
glm_flash = LoRA(
    rank=4,
    alpha=32,
    routed_experts="shared_outer",
    shared_experts=True,
    targets=[
        *(f"layers.*.self_attn.{name}" for name in
          ("q_proj", "k_proj", "v_proj", "o_proj", "q_a_proj", "kv_a_proj_with_mqa")),
        *(f"layers.*.mlp.{name}_proj" for name in ("gate", "up", "down")),
        *(f"layers.{i}.mlp" for i in range(3, 45)),
    ],
)
inkling_mini = LoRA(
    rank=4,
    alpha=32,
    routed_experts="shared_outer",
    targets=[
        *(f"layers.*.attn.{name}" for name in
          ("wq_du", "wk_dv", "wv_dv", "wo_ud", "wr_du", "gate_attn")),
        *(f"layers.{i}.mlp" for i in range(24)),
    ],
)
```

The [Tinker adapter tests](https://github.com/thinking-machines-lab/tinker-cookbook/blob/17b46ad987955559cee37195b0ee09f90897e4a0/tests/weights/test_adapter_qwen3_5.py#L296-L306)
also describe the compact expert layout. Serving exporters and file
conversion are outside the scope of these comparisons.

## Use the same layout in data and expert parallel training

Data parallelism uses the same model configuration. For Quack expert
parallelism, choose BF16 adapters and a rank divisible by 16. Shard the
base expert banks and the two expert-indexed factors. Leave the outer
factors replicated so the training runtime can sum their gradient
contributions from every worker.

```python
from localmotion_client import LoRA, Model
from localmotion_client.parallelism import expert_parallel

model = Model(
    "qwen4moe",
    implementation="mlops_ep",
    config={"preset": "35b-a3b"},
    lora=LoRA(rank=32, alpha=32, routed_experts="shared_outer",
              shared_experts=True, split_projections=True),
)
parallelism = expert_parallel(2, experts=[
    "blocks.*.moe.experts.*_weight",
    "blocks.*.moe.experts.lora_gate_up_b",
    "blocks.*.moe.experts.lora_down_a",
])
```

For GLM, use `layers.*.mlp.experts.` as the prefix and target all routed
layers or omit all routed adapters in an EP run. An all-inclusive
`experts.*` pattern also selects the shared factors and is rejected in
this mode. The original per-expert layout still accepts that pattern.
Inkling-2-Mini uses the local grouped kernels with data parallelism.
