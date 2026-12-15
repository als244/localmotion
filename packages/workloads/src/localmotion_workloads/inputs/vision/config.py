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
    video_token: int | None = None

    def __post_init__(self):
        if self.kind not in ("qwen", "inkling", "glm"):
            raise ValueError("unknown image tower")
        for key, value in asdict(self).items():
            if key == "video_token" and value is None:
                continue
            if key != "kind" and (type(value) is not int or value < 1):
                raise ValueError(f"invalid vision {key}")
        if self.video_token is not None and (
            self.cls or (self.video_token == self.image_token) != (self.kind == "glm")
        ):
            raise ValueError("invalid video placeholder for this tower")
        if self.width % (4 * self.heads) or self.width // self.heads > 256:
            raise ValueError("unsupported axial attention head width")
        if self.kind == "qwen" and self.projection != 4 * self.width:
            raise ValueError("invalid Qwen image merger width")

    @property
    def cls(self):
        return self.kind == "inkling"

    @property
    def side(self):
        return {"inkling": 40, "qwen": 32, "glm": 28}[self.kind]

    @property
    def tile_shape(self):
        if self.cls:
            return (40, 40, 3)
        patch = self.side // 2
        temporal = (2,) if self.video_token is not None else ()
        return (4, 3, *temporal, patch, patch)


def processor_files(reference):
    """Pin trusted local template and tokenizer bytes separately from the weights."""
    from hashlib import sha256
    from pathlib import Path

    root = Path(reference)
    if (root / "tokenizer-compat" / "tokenizer.json").is_file():
        root /= "tokenizer-compat"
    files = (root / "tokenizer.json", root / "chat_template.jinja")
    if not all(p.is_file() for p in files):
        return None, None, None
    if files[0].stat().st_size > 32 << 20 or files[1].stat().st_size > 1 << 20:
        raise ValueError("oversized message processor files")
    tokenizer, template = (p.read_bytes() for p in files)
    pin = sha256(sha256(tokenizer).digest() + sha256(template).digest()).hexdigest()
    return pin, tokenizer, template


def kind(family):
    if family in ("qwen35", "qwen35moe", "qwen4moe"):
        return "qwen"
    if family == "glm53_flash":
        return "glm"
    if family == "inkling2_mini":
        return "inkling"
    raise ValueError(f"{family} does not support prepared images")


def from_checkpoint(family, metadata, *, video=False):
    tower = kind(family)
    if video and (tower == "inkling" or not metadata.get("video_token_id")):
        raise ValueError("checkpoint has no supported video processor")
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
    if tower == "glm":
        if (
            c["patch_size"] != 14
            or c.get("hidden_act", "silu") != "silu"
            or not c.get("attention_bias", True)
            or c.get("attention_dropout", 0) != 0
            or c.get("swiglu_limit", 10) != 10
            or c.get("rms_norm_eps", 1e-5) != 1e-5
            or (c.get("rope_parameters") or {}).get("rope_type", "axial") != "axial"
        ):
            raise ValueError("unsupported GLM vision geometry")
        # The template's video marker expands to ordinary image placeholders
        # inside a video span. The decoder uses the image token for both.
        return Vision(
            tower,
            metadata["image_token_id"],
            c["hidden_size"],
            c["num_heads"],
            c["depth"],
            c["intermediate_size"],
            1,
            c["projection_intermediate_size"],
            c["out_hidden_size"],
            metadata["image_token_id"] if video else None,
        )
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
        metadata["video_token_id"] if video else None,
    )


def resolve(settings):
    if settings.input_preset == "text":
        if settings.vision is not None:
            raise ValueError("vision settings require input_preset='image_text'")
        return None
    video = settings.input_preset == "image_video_text"
    if not video and settings.input_preset != "image_text":
        raise ValueError("unknown decoder input preset")
    family = kind(settings.family)
    arch = settings.architecture
    output = arch.get("d_model", arch.get("hidden_size"))
    if settings.vision is not None:
        spec = Vision(**settings.vision)
    elif settings.preset == "tiny" and arch["vocab_size"] <= 1024:
        spec = Vision(
            family,
            arch["vocab_size"] - 1,
            128,
            2,
            1,
            256,
            8,
            512,
            output,
            arch["vocab_size"] - (1 if family == "glm" else 2) if video else None,
        )
    else:
        raise ValueError(
            "image_text requires pretrained vision settings or a tiny fixture"
        )
    if (
        spec.kind != family
        or video != (spec.video_token is not None)
        or (spec.video_token is not None and spec.video_token >= arch["vocab_size"])
        or spec.output != output
        or spec.image_token >= arch["vocab_size"]
    ):
        raise ValueError("image tower differs from decoder geometry")
    if settings.compute_dtype != "bfloat16":
        raise ValueError("image training currently requires bfloat16")
    return asdict(spec)
