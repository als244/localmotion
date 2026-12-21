"""CPU helpers for packed RGB and text. The model supplies the tile layout."""

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import replace
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ._records import integer
from .config.preparation import BuildCandidates
from .datum import Datum
from .protocol.training import ResolvedTraining
from .text import text_batch, text_build_candidates


def image_text_build_candidates(
    *, visual_capacity: int, max_images: int, **text_options: Any
) -> BuildCandidates:
    """Bound projected visual rows and media segments per physical microbatch.

    All other options go to `~localmotion_client.text.text_build_candidates`.
    Microbatch size and sequence length count decoder rows after visual
    encoding and next-token shifting. Projected rows use that same budget.

    Parameters
    ----------
    visual_capacity : int
        Maximum projected visual rows per microbatch per input partition.
    max_images : int
        Maximum number of stills and sampled video frame pairs combined.
    **text_options
        Packed text settings including ``microbatch_tokens``, sequence limits,
        chunk sizes and optional rank layouts.

    Returns
    -------
    BuildCandidates
        Candidate builds sharing the supplied image limits.
    """
    integer(visual_capacity, "visual_capacity", minimum=1)
    integer(max_images, "max_images", minimum=1)
    base = text_build_candidates(**text_options)
    return replace(
        base,
        microbatch_limits={
            **base.microbatch_limits,
            "visual_capacity": visual_capacity,
            "max_images": max_images,
        },
    )


def _tiles(
    image: ArrayLike, shape: tuple[int, ...], *, video: bool = False
) -> tuple[NDArray[np.uint8], tuple[int, int, int, int]]:
    rgb = np.asarray(image)
    if len(shape) == 5 and shape[:3] == (4, 3, 2):
        if video:
            if rgb.ndim != 4 or rgb.shape[0] != 2:
                raise ValueError("video placeholders need exactly two RGB frames")
            frames = (rgb[0], rgb[1])
        else:
            frames = (rgb, rgb)
        planes = []
        for frame in frames:
            plane, geometry = _tiles(frame, (4, 3, *shape[-2:]))
            planes.append(plane)
        return np.stack(planes, axis=3), geometry
    if video:
        raise ValueError("video frames require a temporal tile layout")
    if (
        rgb.ndim != 3
        or rgb.shape[2] != 3
        or min(rgb.shape[:2]) < 1
        or rgb.dtype != np.uint8
    ):
        raise ValueError("expected a nonempty uint8 RGB image [height, width, 3]")
    height, width, _ = rgb.shape
    if len(shape) == 4 and shape[:2] == (4, 3) and shape[2] == shape[3]:
        patch = shape[2]
        side = patch * 2
        if height % side or width % side:
            raise ValueError(f"preprocess image dimensions to multiples of {side}")
        h, w = height // side, width // side
        blocks = rgb.reshape(h, 2, patch, w, 2, patch, 3).transpose(0, 3, 1, 4, 6, 2, 5)
    elif len(shape) == 3 and shape[0] == shape[1] and shape[2] == 3:
        side = shape[0]
        h, w = (height + side - 1) // side, (width + side - 1) // side
        padded = np.pad(rgb, ((0, h * side - height), (0, w * side - width), (0, 0)))
        blocks = padded.reshape(h, side, w, side, 3).transpose(0, 2, 1, 3, 4)
    else:
        raise ValueError("unsupported RGB tile layout")
    return blocks.reshape(h * w, *shape), (h, w, height, width)


def image_text_batch(
    config: ResolvedTraining,
    sequences: Iterable[Any],
    images: Iterable[Sequence[Any]],
    *,
    loss_masks: Iterable[Any] | None = None,
) -> list[Datum]:
    """Prepare interleaved images and text for a single global update.

    Pass ``training.get_config()`` and one CPU token sequence and list of
    prepared HWC uint8 RGB arrays per document. Tokenize with the checkpoint's
    template, keeping one image placeholder per array and preserving any
    start/end markers. Use an empty list for an image-free document. Resize
    before calling this helper. No image is resized, cropped or dropped here.

    With ``image_video_text``, interleave consecutive pairs shaped
    ``[2, height, width, 3]`` with still images. Supply a timestamp and one
    placeholder between vision markers per pair. GLM uses the image token
    for both, with the timestamp after each pair. Each pair consumes one
    image slot. Still images repeat the frame across the temporal patch.

    Optional masks address original, unexpanded target tokens. Placeholder
    targets are always excluded. Expansion precedes next-token shifting and
    the remaining targets share a single batch mean.

    Parameters
    ----------
    config : ResolvedTraining
        Resolved image-enabled workload from ``training.get_config()``.
    sequences : iterable
        One sequence of token IDs per document with one placeholder per image.
    images : iterable
        Ordered lists of prepared CPU RGB images, one list per document.
    loss_masks : iterable, optional
        One boolean target mask per unexpanded token sequence.

    Returns
    -------
    list of Datum
        Packed text targets, image tiles and their placement metadata.
    """
    vision = config.model.config.get("vision")
    if not isinstance(vision, Mapping):
        raise ValueError("image_text_batch requires resolved image_text settings")
    placeholder = integer(vision.get("image_token"), "vision.image_token")
    video = vision.get("video_token")
    if video is not None:
        video = integer(video, "vision.video_token")
    tile_shape = next(
        (f.shape[1:] for f in config.inputs.fields if f.path == ("inputs", "tiles")),
        None,
    )
    if not tile_shape:
        raise ValueError("image_text_batch requires a resolved inputs.tiles shape")
    shape = tuple(
        integer(dim, "inputs.tiles dimension", minimum=1) for dim in tile_shape
    )
    expanded = []
    masks = []
    media = []
    for index, (sequence, items) in enumerate(zip(sequences, images, strict=True)):
        ids = np.asarray(sequence)
        if ids.ndim != 1 or ids.size < 2 or ids.dtype.kind not in "iu":
            raise ValueError("expected a one-dimensional sequence of token IDs")
        visual = ids == placeholder
        if video is not None:
            visual |= ids == video
        where = np.flatnonzero(visual)
        if len(where) != len(items) or visual[-1]:
            raise ValueError(
                f"document {index} needs one placeholder per image, then text"
            )
        repeats = np.ones(len(ids), dtype=np.int64)
        descriptors = []
        tiles = []
        offset = 0
        for start, item in zip(where, items, strict=True):
            # GLM shares a decoder placeholder for stills and frame pairs.
            pair = video is not None and ids[start] == video
            if video == placeholder:
                pair = np.ndim(item) == 4
            blocks, geometry = _tiles(item, shape, video=pair)
            descriptors.append((int(start) + offset, *geometry))
            tiles.append(blocks)
            repeats[start] = len(blocks)
            offset += len(blocks) - 1
        flat = np.concatenate(tiles) if tiles else np.empty((0, *shape), np.uint8)
        media.append((flat, np.asarray(descriptors, dtype=np.int32).reshape(-1, 5)))
        expanded.append(np.repeat(ids, repeats))
        masks.append((~visual, repeats))

    def mask(
        allowed: NDArray[np.bool_],
        repeats: NDArray[np.int64],
        supplied: ArrayLike | None = None,
    ) -> NDArray[np.bool_]:
        if supplied is not None:
            array = np.asarray(supplied)
            if array.shape != allowed.shape or not np.isin(array, [0, 1]).all():
                raise ValueError("loss masks must align with unexpanded tokens")
            allowed = allowed & array.astype(bool)
        return np.repeat(allowed, repeats)

    targets = (
        [mask(*m) for m in masks]
        if loss_masks is None
        else [mask(*m, supplied) for m, supplied in zip(masks, loss_masks, strict=True)]
    )
    records = text_batch(expanded, loss_masks=targets)
    return [
        Datum(
            {**datum.inputs, "tiles": tiles, "images": descriptors}, datum.loss_inputs
        )
        for datum, (tiles, descriptors) in zip(records, media, strict=True)
    ]


__all__ = ["image_text_batch", "image_text_build_candidates"]
