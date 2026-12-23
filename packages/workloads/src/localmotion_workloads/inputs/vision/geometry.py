"""Build packed image and decoder coordinates from validated per-item spans."""

import numpy as np

from localmotion_client.protocol.inputs import TensorField

from ..text.preparation import TOKENS

TILES = ("inputs", "tiles")
IMAGES = ("inputs", "images")


def fields(c, tokens, slots, count, *, rotary_tokens=None):
    patches = 4 * slots
    encoder = patches + (count if c.cls else 0)

    def field(name, shape, dtype="int32", padding=0):
        return TensorField(("inputs", name), dtype, shape, padding=padding)

    base = [
        field("feature_row", (tokens,), padding=-1),
        field("vision_positions", (encoder, 2)),
        field("vision_offsets", (count + 2,)),
    ]
    if c.kind == "glm":
        return base
    extra = (
        [
            field("patch_indices", (patches,), "int64"),
            field("patch_source", (encoder,), padding=-1),
            field("valid_pixels", (slots, 2)),
        ]
        if c.cls
        else [field("mrope", (3, rotary_tokens or tokens))]
    )
    return [
        *base,
        field("position_indices", (patches, 4)),
        field("position_weights", (patches, 4), "float32"),
        *extra,
    ]


def _taps(coords, size, c):
    x = coords.astype(np.float32)
    source = (x + 0.5) * c.grid / size - 0.5 if c.cls else x * (c.grid - 1) / (size - 1)
    base = np.floor(source)
    indices = (base.astype(np.int32)[:, None] + np.arange(2, dtype=np.int32)).clip(
        0, c.grid - 1
    )
    weight = source[:, None] - base[:, None] - np.arange(2, dtype=np.float32)
    return indices, 1 - np.abs(weight)


def _patches(c, a, start, h, w, height, width, image):
    slots = h * w
    y, x = np.divmod(np.arange(slots, dtype=np.int32), w)
    patches = slice(start * 4, (start + slots) * 4)
    row = 2 * y.repeat(4) + np.tile([0, 0, 1, 1], slots)
    col = 2 * x.repeat(4) + np.tile([0, 1, 0, 1], slots)
    if c.kind == "glm":
        a["vision_positions"][patches] = np.stack((row, col), axis=1)
        return y, x
    rows, rw = _taps(row, 2 * h, c)
    cols, cw = _taps(col, 2 * w, c)
    a["position_indices"][patches] = (
        rows[:, :, None] * c.grid + cols[:, None, :]
    ).reshape(-1, 4)
    a["position_weights"][patches] = (rw[:, :, None] * cw[:, None, :]).reshape(-1, 4)
    if c.cls:
        # Each class token occupies its own row before the image. Inkling
        # uses width first and coordinates starting at one.
        indices = np.arange(patches.start, patches.stop) + image + 1
        a["patch_indices"][patches] = indices
        a["vision_positions"][indices] = np.stack((col + 1, row + 1), axis=1)
        a["valid_pixels"][start : start + slots] = np.stack(
            (height - 40 * y, width - 40 * x), axis=1
        ).clip(1, 40)
    else:
        a["vision_positions"][patches] = np.stack((row, col), axis=1)
    return y, x


def fill(c, context, arrays, *, rows=None):
    """Validate complete placeholder spans even when a CP cut divides an image."""
    a = {p[-1]: v for p, v in arrays.items() if p[0] == "inputs"}
    owner = context.routed.owner
    if rows is None:
        _fill_pack(c, context.routed.fields, owner.regions, a)
        return
    tokens = len(owner.fields[TOKENS])
    full = {**a, "feature_row": np.full(tokens, -1, dtype=np.int32)}
    local_rotary = "mrope" in a and a["mrope"].shape[1] != tokens
    if local_rotary:
        full["mrope"] = np.zeros((3, tokens), dtype=np.int32)
    _fill_pack(c, owner.fields, owner.regions, full)
    a["feature_row"][:] = full["feature_row"][rows]
    if local_rotary:
        a["mrope"][:] = full["mrope"][:, rows]


def _fill_pack(c, inputs, regions, a):
    cursor = image = 0
    for region in regions:
        span = region.fields[TOKENS][0]
        tiles = region.fields[TILES][0]
        tokens = inputs[TOKENS][span]
        if tiles.start != cursor:
            raise ValueError("noncontiguous image tile placement")
        prev = pos = 0
        for descriptor in inputs[IMAGES][region.fields[IMAGES]]:
            start, h, w, height, width = map(int, descriptor)
            size = h * w
            stop = start + size
            side = c.side
            if (
                min(h, w, height, width) < 1
                or start < prev
                or stop > len(tokens)
                or cursor + size > tiles.stop
                or not (
                    side * (h - 1) < height <= side * h
                    and side * (w - 1) < width <= side * w
                )
                or (not c.cls and (height != side * h or width != side * w))
            ):
                raise ValueError("invalid image span, grid or valid pixel extent")
            if tokens[start] not in (c.image_token, c.video_token) or not np.all(
                tokens[start:stop] == tokens[start]
            ):
                raise ValueError("image span must cover image placeholders")
            dst = span.start + start
            a["feature_row"][dst : dst + size] = np.arange(cursor, cursor + size)
            y, x = _patches(c, a, cursor, h, w, height, width, image)
            if c.kind == "qwen":
                m = a["mrope"]
                m[:, span.start + prev : dst] = pos + np.arange(start - prev)
                pos += start - prev
                m[0, dst : dst + size] = pos
                m[1, dst : dst + size] = pos + y
                m[2, dst : dst + size] = pos + x
                pos += max(h, w)
            prev = stop
            image += 1
            cursor += size
            a["vision_offsets"][image] = 4 * cursor + (image if c.cls else 0)
        visual = tokens == c.image_token
        if c.video_token is not None:
            visual |= tokens == c.video_token
        if cursor != tiles.stop or np.any(visual != (a["feature_row"][span] >= 0)):
            raise ValueError("unmatched image placeholders or tiles")
        if c.kind == "qwen":
            a["mrope"][:, span.start + prev : span.stop] = pos + np.arange(
                len(tokens) - prev
            )
    # Put unused rows in a separate bidirectional sequence. Empty trailing
    # segments pad the metadata to its compiled size, including all-text calls.
    a["vision_offsets"][image + 1 :] = len(a["vision_positions"])
    if c.cls:
        indices = a["patch_indices"]
        indices[4 * cursor :] = np.arange(4 * cursor, len(indices)) + image
        # Inverse map leaves class rows and extra class slots at -1.
        a["patch_source"][indices] = np.arange(len(indices), dtype=np.int32)
