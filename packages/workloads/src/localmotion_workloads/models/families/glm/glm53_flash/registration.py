"""glm53_flash catalog and training integration; no framework imports."""

from functools import partial

from localmotion_workloads.models.families.glm.initialization.metadata import describe
from localmotion_workloads.models.registration import Family

FAMILY = Family(
    name="glm53_flash",
    lora_targets=(
        "layers.*.self_attn.q_a_proj",
        "layers.*.self_attn.q_b_proj",
        "layers.*.self_attn.kv_a_proj_with_mqa",
        "layers.*.self_attn.kv_b_proj",
        "layers.*.self_attn.o_proj",
        "layers.*.self_attn.q_proj",
        "layers.*.self_attn.k_proj",
        "layers.*.self_attn.v_proj",
        "layers.*.mlp.gate_proj",
        "layers.*.mlp.up_proj",
        "layers.*.mlp.down_proj",
        "layers.*.mlp",
        "visual.*.qkv",
        "visual.*.proj",
        "visual.*.gate_proj",
        "visual.*.up_proj",
        "visual.*.down_proj",
    ),
    shared_expert_targets=(
        "layers.*.mlp.shared_experts.gate_proj",
        "layers.*.mlp.shared_experts.up_proj",
        "layers.*.mlp.shared_experts.down_proj",
    ),
    presets=(
        (
            "published",
            "GLM-5.3-Flash, native checkpoint storage and LoRA",
        ),
        ("tiny", "GLM-5.3-Flash's small random fixture"),
    ),
    implementations=("mlops",),
    implementation_paths={"mlops": f"{__package__}.model:Model"},
    mixture=True,
    training="localmotion_workloads.models.families.glm.glm53_flash.training:register",
    pretrained_config=partial(describe, prefix="model.language_model."),
    checkpoint_types=("glm5_next", "glm5_next_text"),
)
