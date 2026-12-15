"""Portable frozen image tower settings. No torch or model provider imports."""

from dataclasses import asdict, dataclass
from math import isqrt


@dataclass(frozen=True)
class Vision:
    kind: str
    image_token: int
    width: int
    heads: int
    layers: int
    intermediate: int
    grid: int
    projection: int
    output: int

    def __post_init__(self):
        if self.kind not in ("qwen", "inkling"):
            raise ValueError("unknown image tower")
        for key, value in asdict(self).items():
            if key != "kind" and (type(value) is not int or value < 1):
                raise ValueError(f"invalid vision {key}")
        if self.width % (4 * self.heads) or self.width // self.heads > 256:
            raise ValueError("unsupported axial attention head width")
        if not self.cls and self.projection != 4 * self.width:
            raise ValueError("invalid Qwen image merger width")

    @property
    def cls(self):
        return self.kind == "inkling"

    @property
    def tile_shape(self):
        return (40, 40, 3) if self.cls else (4, 3, 16, 16)


def kind(family):
    if family in ("qwen35", "qwen35moe", "qwen4moe"):
        return "qwen"
    if family == "inkling2_mini":
        return "inkling"
    raise ValueError(f"{family} does not support prepared images")


def from_checkpoint(family, metadata):
    tower = kind(family)
    c = metadata.get("vision_config")
    if not isinstance(c, dict):
        raise ValueError("image_text requires a checkpoint with vision_config")
    if (
        c.get("deepstack_visual_indexes")
        or c.get("spatial_merge_size", c.get("adapter_merge_size", 2)) != 2
        or c.get("temporal_patch_size", 2) != 2
        or c.get("in_channels", c.get("num_channels", 3)) != 3
        or (c.get("rope_parameters") or {}).get("rope_theta", 10000) != 10000
    ):
        raise ValueError("unsupported vision geometry")
    if tower == "inkling":
        if (
            c.get("patch_size", c.get("native_patch_size", 20)) != 20
            or c.get("projector_bias", False)
            or c.get("hidden_act", "gelu") != "gelu"
            or c.get("layer_norm_eps", 1e-5) != 1e-5
        ):
            raise ValueError("unsupported Inkling tower")
        return Vision(
            tower,
            metadata.get("image_token_id", 200054),
            c["hidden_size"],
            c["num_attention_heads"],
            c["num_hidden_layers"],
            c.get("intermediate_size") or int(c["hidden_size"] * c.get("mlp_ratio", 4)),
            c["posemb_grid_size"],
            c["projection_hidden_dim"],
            c["text_hidden_size"],
        )
    grid = isqrt(c["num_position_embeddings"])
    rope = metadata["text_config"].get("rope_parameters") or metadata[
        "text_config"
    ].get("rope_scaling", {})
    if (
        grid**2 != c["num_position_embeddings"]
        or c["patch_size"] != 16
        or c["hidden_act"] != "gelu_pytorch_tanh"
        or not rope.get("mrope_interleaved", False)
        or tuple(rope.get("mrope_section", ())) != (11, 11, 10)
    ):
        raise ValueError("unsupported Qwen image geometry or rotary sections")
    return Vision(
        tower,
        metadata["image_token_id"],
        c["hidden_size"],
        c["num_heads"],
        c["depth"],
        c["intermediate_size"],
        grid,
        4 * c["hidden_size"],
        c["out_hidden_size"],
    )


def resolve(settings):
    if settings.input_preset == "text":
        if settings.vision is not None:
            raise ValueError("vision settings require input_preset='image_text'")
        return None
    if settings.input_preset != "image_text":
        raise ValueError("unknown decoder input preset")
    family = kind(settings.family)
    arch = settings.architecture
    if settings.vision is not None:
        spec = Vision(**settings.vision)
    elif settings.preset == "tiny" and arch["vocab_size"] <= 1024:
        spec = Vision(
            family, arch["vocab_size"] - 1, 128, 2, 1, 256, 8, 512, arch["d_model"]
        )
    else:
        raise ValueError(
            "image_text requires pretrained vision settings or a tiny fixture"
        )
    if (
        spec.kind != family
        or spec.output != arch["d_model"]
        or spec.image_token >= arch["vocab_size"]
    ):
        raise ValueError("image tower differs from decoder geometry")
    if settings.compute_dtype != "bfloat16":
        raise ValueError("image training currently requires bfloat16")
    return asdict(spec)
