"""Convert ordered user content and a final answer into ordinary training records."""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache

from localmotion_client.messages import Audio, Image, Video
from localmotion_client.vision import image_text_batch

from . import glm, media
from .config import processor_files

# Covers tokenizer loading, inline bytes, bounded codec and resize scratch,
# tiling and the resulting CPU records until the owned snapshot takes over.
WORKSPACE = 768 << 20
_VIDEO = "<|vision_start|><|video_pad|><|vision_end|>"


def _resize(frames, *, clip):
    """Qwen 16x16 patches, 2x2 merger and temporal stride 2."""
    import torch
    from torch.nn import functional as F

    n, h, w, _ = frames.shape
    if clip and min(h, w) < 32:
        scale = 32 / min(h, w)
        h, w = int(h * scale), int(w * scale)
    if max(h, w) > 200 * min(h, w):
        raise ValueError("unsupported aspect ratio")
    minimum, maximum = (4096, 25165824) if clip else (65536, 16777216)
    height, width = (max(1, round(d / 32)) * 32 for d in (h, w))
    if n * height * width > maximum:
        scale = math.sqrt(n * h * w / maximum)
        height, width = (max(1, math.floor(d / scale / 32)) * 32 for d in (h, w))
    elif n * height * width < minimum:
        scale = math.sqrt(minimum / (n * h * w))
        height, width = (math.ceil(d * scale / 32) * 32 for d in (h, w))
    if n * height * width > media.MAX_PIXELS:
        raise ValueError("resized media exceeds pixel budget")
    if frames.shape[1:3] == (height, width):
        return frames
    tensor = torch.from_numpy(frames.copy()).permute(0, 3, 1, 2)
    return (
        F.interpolate(
            tensor, (height, width), mode="bicubic", align_corners=False, antialias=True
        )
        .permute(0, 2, 3, 1)
        .numpy()
    )


@dataclass
class _Budget:
    pixels: int = media.MAX_PIXELS
    items: int = media.MAX_MEDIA
    text: int = 256 << 10

    def read(self, part, vision):
        if isinstance(part, Audio):
            raise ValueError("this workload has no audio encoder")
        if isinstance(part, Video) and vision.get("video_token") is None:
            raise ValueError("video needs a checkpoint with image_video_text enabled")
        if self.items < 1 or self.pixels < 1:
            raise ValueError("media budget exceeded")
        self.items -= 1
        if isinstance(part, Image):
            frames = media.image(part.data, self.pixels)[None]
            times = None
        elif vision["kind"] == "glm":
            frames, times = media.video(part.data, self.pixels, sample=glm.sample)
        else:
            frames, times = media.video(part.data, self.pixels)
        before = frames.size // 3
        if vision["kind"] == "qwen":
            frames = _resize(frames, clip=times is not None)
        elif vision["kind"] == "glm":
            frames = glm.resize(frames, clip=times is not None)
        self.pixels -= max(before, frames.size // 3)
        if self.pixels < 0:
            raise ValueError("aggregate decoded pixel budget exceeded")
        if times is None:
            return [frames[0]], None
        pairs = list(frames.reshape(-1, 2, *frames.shape[1:]))
        if vision["kind"] == "glm":
            return pairs, glm.video_prompt(times)
        return pairs, "".join(f"<{t:.1f} seconds>{_VIDEO}" for t in times)


def _document(turns, vision, budget, tokenizer, template):
    from transformers.utils.chat_template_utils import render_jinja_template

    inkling = vision["kind"] == "inkling"
    messages = []
    tiles = []
    replacements = []
    expected = "user"
    for i, turn in enumerate(turns):
        if not (i == 0 and turn.role == "system"):
            if turn.role != expected:
                raise ValueError("expected alternating user and assistant messages")
            expected = "assistant" if expected == "user" else "user"
        parts = []
        for part in turn.content:
            if isinstance(part, str):
                budget.text -= len(part.encode())
                if (
                    budget.text < 0
                    or "<|" in part
                    or "<think>" in part
                    or "</think>" in part
                ):
                    raise ValueError(
                        "message text is too large or contains a reserved marker"
                    )
                parts.append({"type": "text", "text": part})
            else:
                if turn.role != "user":
                    raise ValueError("only user messages may contain media")
                values, replacement = budget.read(part, vision)
                tiles.extend(values)
                if replacement is not None:
                    replacements.append(replacement)
                parts.append({"type": part.kind})
        content = parts if turn.role == "user" else "".join(p["text"] for p in parts)
        messages.append({"role": turn.role, "content": content})
    if (
        len(messages) < 2
        or messages[-1]["role"] != "assistant"
        or not messages[-1]["content"].strip()
    ):
        raise ValueError("training and scoring need a final assistant answer")

    def render(turns, prompt):
        strings, _ = render_jinja_template(
            [turns],
            chat_template=template,
            add_generation_prompt=prompt,
            enable_thinking=False,
            reasoning_effort="none" if inkling else "off",
        )
        marker = "<|video|>" if vision["kind"] == "glm" else _VIDEO
        fields = strings[0].split(marker)
        return fields[0] + "".join(
            a + b for a, b in zip(replacements, fields[1:], strict=True)
        )

    prompt = render(messages[:-1], True)
    full = render(messages, False).rstrip("\n")
    if not full.startswith(prompt) or len(full) == len(prompt):
        raise ValueError("chat template does not preserve the generation prefix")
    # Encode the two sides separately so a BPE merge across the boundary
    # cannot put an answer byte in the unsupervised prompt.
    prefix = tokenizer.encode(prompt, add_special_tokens=False).ids
    answer = tokenizer.encode(full[len(prompt) :], add_special_tokens=False).ids
    return prefix + answer, tiles, [False] * len(prefix) + [True] * len(answer)


@lru_cache(maxsize=1)
def _tokenizer(raw: bytes):
    # Key by the verified contents, never by a user path or model name.
    # Only tokenizer assets are shared. No batch or attachment is retained.
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_str(raw.decode())
    tokenizer.no_truncation()
    tokenizer.no_padding()
    return tokenizer


def process(config, conversations, operation):
    """Installed CPU hook for supervised next-token tasks."""
    model = config.model
    vision = model.config.get("vision")
    pin = model.config.get("processor_revision")
    if not vision or not pin or not model.initialize:
        raise ValueError(
            "messages require a local vision checkpoint with a tokenizer and template"
        )
    revision, raw, template = processor_files(model.initialize.reference)
    if revision != pin:
        raise ValueError("checkpoint message processor changed")
    tokenizer = _tokenizer(raw)
    template = template.decode()
    budget = _Budget()
    rows = [
        _document(turns, vision, budget, tokenizer, template) for turns in conversations
    ]
    ids, images, masks = zip(*rows, strict=True)
    return image_text_batch(config, ids, images, loss_masks=masks)
