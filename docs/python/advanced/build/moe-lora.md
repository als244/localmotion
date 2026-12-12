# MoE LoRA and Tinker

`LoRA(rank=32)` on Qwen4-35B-A3B trains **553,451,520 scalars in 520
parameter tensors**. LocalMotion stores several projections together. For
example, the gate and up adapters have independent input factors but occupy
one PyTorch parameter. Unpacking all projections gives 860 adapter factors,
the same layout as the Tinker export checked below.

## Choose the routed layout

```python
from localmotion_client import LoRA, Model

model = Model(
    "qwen4moe",
    config={"preset": "35b-a3b"},
    lora=LoRA(rank=32),
)
```

The default targets cover attention and MLPs. The base parameters, routers,
indexers and output head stay frozen. This corresponds to Tinker's
`train_attn=True`, `train_mlp=True` and `train_unembed=False`.

- `routed_experts="shared_outer"` is the default. Every routed expert in a
  layer uses the same gate A, up A and down B. Each expert still learns its
  own gate B, up B and down A. Sharing stops at the layer boundary.
- `routed_experts="per_expert"` gives each expert its own adapter for
  packed gate/up and another for down. Its gate and up use one input factor A.
- `routed_experts="none"` omits routed adapters. Other selected modules
  still train.
- `shared_experts=True` includes the always-active MLP where available.
  This is the default with family targets. An explicit `targets` list
  replaces the family defaults. Pass `shared_experts=True` alongside the
  list to add the shared MLPs to that selection.
- `split_projections=True` is the default. Each projection has its own A
  within supported packed dense linear layers, including Qwen Q/K/V/Z and
  shared MLP gate/up. This option leaves the routed layout unchanged.

Use [`parameter_summary(workload)`](trainable-parameters.md#inspect-a-workload-on-cpu)
to inspect the trainable names and shapes on CPU.

### Reproduce an earlier adapter layout

Changing the layout can change both names and shapes. Rebuild and replan
before training with the new defaults. To reproduce the earlier Qwen4
rank-32 setup with 1,872,035,840 trainable scalars in 360 parameter tensors,
use the following settings.

```python
from localmotion_client import LoRA

adapter = LoRA(
    rank=32,
    routed_experts="per_expert",
    shared_experts=False,
    split_projections=False,
)
```

GLM and Inkling also changed attention targets. To load older text adapters,
pass the corresponding `targets` below alongside the three layout options
above. Use explicit routed layer numbers. A glob like `layers.*.mlp` also
matches dense MLP containers in GLM and controller modules in Inkling.

```python
def previous_glm_targets(*, flash):
    attention = ["q_a_proj", "q_b_proj", "kv_a_proj_with_mqa", "kv_b_proj", "o_proj"]
    if flash:
        attention.extend(["q_proj", "k_proj", "v_proj"])
    return [
        *(f"layers.*.self_attn.{name}" for name in attention),
        *(f"layers.*.mlp.{name}_proj" for name in ("gate", "up", "down")),
        *(f"layers.{i}.mlp" for i in range(3, 45 if flash else 78)),
    ]


previous_inkling_targets = [
    *(f"layers.*.attn.{name}" for name in ("wq_du", "wk_dv", "wv_dv", "wo_ud")),
    *(f"layers.{i}.mlp" for i in range(24)),
]
```

Check the model's parameter summary against the saved adapter before
loading. At rank 32 the previous GLM-5.3-Flash configuration has
5,636,096,000 trainable scalars in 568 tensors. Inkling-2-Mini has
806,092,800 in 288 tensors.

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

The per-expert layout costs `E r (2D + 3F)` trainable scalars per layer.
The default shared outer layout costs `3r (D + EF)`. Both use four
LocalMotion parameter tensors.
The Tinker exports checked below use six keys per routed layer. Top-k affects
how much work a token does, while all E experts contribute to parameter
storage. Changing the rank scales both scalar totals linearly.

With shared outer factors, the layer computes two rank vectors per token,
`z_gate = A_gate x` and `z_up = A_up x`. For each selected expert the
adapter contributes `B_gate z_gate` to the gate and `B_up z_up` to the up
projection. The local BF16 SonicMoE path interleaves the two results for
Quack's fused base projection and SwiGLU. Depending on the GPU and shape,
it uses a paired grouped matrix multiply or a single grouped multiply with
temporary zeros in the off-diagonal blocks of B. Both preserve the separate
gate and up projections and the same four parameter tensors. For the
down adapter, the layer sums the route-weighted rank vectors before applying
the shared B once per token.

For Qwen4, `E=256`, `D=2048`, `F=512` and `r=4`. Across 40 routed layers
sharing reduces the routed count from 230,686,720 to 63,897,600. Adapting the always-active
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

| Model | Routed layers × E | Per expert | Shared outer (default) | None | Tensors with routed LoRA |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3-30B-A3B | 48 × 128 | 160,628,736 | 61,145,088 | 3,342,336 | 576 |
| Qwen3-235B-A22B | 94 × 128 | 628,744,192 | 239,099,904 | 12,705,792 | 1,128 |
| Qwen3.5 / 3.6-35B-A3B | 40 × 256 | 235,970,560 | 69,181,440 | 5,283,840 | 520 |
| Qwen3.5-122B-A10B | 48 × 256 | 463,503,360 | 163,282,944 | 10,518,528 | 624 |
| Qwen3.5-397B-A17B | 60 × 512 | 1,399,173,120 | 395,489,280 | 15,052,800 | 780 |
| Qwen3.8-2.4T-A95B | 92 × 512 | 4,289,667,072 | 1,211,703,296 | 45,031,424 | 1,196 |
| Qwen4-35B-A3B | 40 × 256 | 235,970,560 | 69,181,440 | 5,283,840 | 520 |
| GLM-5.3 | 75 × 256 | 1,435,295,232 | 497,106,432 | 19,717,632 | 1,236 |
| GLM-5.3-Flash | 42 × 288 | 705,355,776 | 311,058,432 | 11,722,752 | 776 |
| Inkling-2-Mini | 24 × 128 | 101,535,744 | 45,576,192 | 2,445,312 | 384 |
| OLMoE-7B-A1B | 16 × 64 | 30,408,704 | 14,024,704 | 1,048,576 | 192 |

## Compare with Tinker

The comparison uses rank 4, `train_attn=True`, `train_mlp=True` and
`train_unembed=False`. Live checks used Tinker adapter exports on
2026-12-11. For each one, unpacking the default LocalMotion projections and normalizing
the layer and projection names gave an exact match for every exported factor
name and shape. The Tinker column counts **safetensors keys**. The service's
internal tensor count is unknown. This check establishes layout and target
coverage only. Initial values, numeric precision, routing and training
trajectories can differ.

For rows marked *Cookbook* the only evidence is the pinned
[Tinker Cookbook component counts](https://github.com/thinking-machines-lab/tinker-cookbook/blob/17b46ad987955559cee37195b0ee09f90897e4a0/tinker_cookbook/hyperparam_utils.py#L145-L248).
We multiplied `mlp + attn` by four. A matching total alone cannot establish
the shapes. A dash means no corresponding inventory was checked.

| Model | Evidence | LocalMotion default scalars | Tinker scalars | LocalMotion tensors | Tinker keys |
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
| Qwen3.5 / 3.6-27B (dense) | Cookbook | 29,163,520 | 29,163,520 | 704 | — |

No corresponding Tinker inventory was verified for Qwen3.5-122B,
Qwen3.8-2.4T or OLMoE. The dense Qwen families above and Llama 3 have
no routed bank. Changing `routed_experts` leaves their counts unchanged.
The `regression` example has no MoE or Tinker counterpart.

### Family-specific targets

- **Qwen3 MoE** has routed experts and separate attention projections.
  **Qwen3.5 MoE, Qwen3.6 MoE and Qwen4** also adapt the shared MLP and split
  packed projections. The 340 additional Qwen4 export keys come from
  unpacking routed gate/up (80), shared gate/up (80) and linear-attention
  Q/K/V/Z (180). Dense Qwen3.5 splits Q/K/V/Z too.
- **GLM-5.3 and GLM-5.3-Flash** adapt the dense prefix MLPs, routed
  experts and shared MLPs. Compressed attention adapts `q_a_proj`,
  `kv_a_proj_with_mqa` and `o_proj`. The expansion projections `q_b_proj`
  and `kv_b_proj` stay frozen. Flash also adapts the Q/K/V/O projections
  in its linear-attention layers. A live Flash export confirmed these
  targets. For GLM-5.3 the attention and MLP totals each match the Cookbook.
- **Inkling-2-Mini** adapts relative-position projection `wr_du` and
  attention output gate `gate_attn` alongside `wq_du`, `wk_dv`, `wv_dv`,
  `wo_ud` and the routed experts. The 24 physical layers reuse the same
  parameters across repeated visits.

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
    lora=LoRA(rank=32),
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
