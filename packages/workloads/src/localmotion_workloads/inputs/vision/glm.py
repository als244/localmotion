"""GLM-5.3-Flash canvas, frame sampling and template conventions."""

import math

import numpy as np

from . import media


def sample(n, rate):
    """Two frames per second, timestamped by the first frame of each pair."""
    fps = float(rate)
    duration = n / fps
    count = int(duration * 2)
    if count == 0:
        raise ValueError("GLM requires at least half a second of video")
    # Match the checkpoint processor's whole-second cutoff, followed by
    # uniform resampling of the selected extent for a fractional last second.
    if n < count:
        selected = range(n)
    else:
        selected = []
        # The native processor multiplies by a floating frame period during
        # selection. Division can pick a different boundary frame at 49 fps.
        period = 1.0 / fps
        for index in range(n):
            if index * period >= len(selected) / 2:
                selected.append(index)
                if len(selected) >= 2 * int(duration):
                    break
        if len(selected) < count:
            selected = np.linspace(0, selected[-1], count, dtype=int)
    indices = list(dict.fromkeys(map(int, selected)))
    return indices, [i / fps for i in indices[::2]]


def resize(frames, *, clip):
    """Preserve aspect ratio and pad the bottom/right before normalization."""
    from transformers.models.glm5_next.image_processing_pil_glm5_next import (
        smart_resize,
    )

    n, h, w, _ = frames.shape
    temporal = n if clip else 2
    height, width = smart_resize(
        temporal, h, w, min_pixels=16, max_pixels=240000 if clip else 8000
    )
    if n * height * width > media.MAX_PIXELS:
        raise ValueError("resized media exceeds pixel budget")
    scale = min(height / h, width / w)
    if temporal * h * w >= 16 * 2 * 28**2:
        scale = min(1.0, scale)
    rh = max(1, min(height, math.floor(h * scale)))
    rw = max(1, min(width, math.floor(w * scale)))
    if (rh, rw) != (h, w):
        if clip:
            import torch

            values = torch.from_numpy(frames.copy()).permute(0, 3, 1, 2)
            frames = (
                torch.nn.functional.interpolate(
                    values,
                    (rh, rw),
                    mode="bicubic",
                    align_corners=False,
                    antialias=True,
                )
                .permute(0, 2, 3, 1)
                .numpy()
            )
        else:
            from PIL import Image

            image = Image.fromarray(frames[0]).resize(
                (rw, rh), Image.Resampling.BICUBIC
            )
            frames = np.asarray(image)[None]
    return np.pad(frames, ((0, 0), (0, height - rh), (0, width - rw), (0, 0)))


def video_prompt(times):
    return "".join(
        f"<|begin_of_image|><|image|><|end_of_image|>{t:.1f} seconds" for t in times
    )
