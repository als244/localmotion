"""Opt-in prepared image fields for packed token workloads."""

from dataclasses import replace
from math import isqrt

from localmotion.training.components import (
    InputView,
    IntegerRuns,
    RepresentativePattern,
    RepresentativeSample,
    UniformIntegers,
)
from localmotion_client.protocol.inputs import Capacity, InputSchema, TensorField

from ..text import preparation as text
from . import geometry
from .config import Vision

_LIMITS = {"visual_capacity", "max_images"}


def context_inputs(config, schema, placement):
    """Keep complete encoder inputs within the group and shard decoder rows."""
    shared = (geometry.TILES, geometry.IMAGES) if config.vision else ()
    return text.context_inputs(config, schema, placement, replicated=shared)


def schema(config):
    base = text.schema(config)
    if not config.vision:
        return base
    c = Vision(**config.vision)
    return InputSchema(
        [
            *base.fields,
            TensorField(
                ("tiles",),
                "uint8",
                ("visual", *c.tile_shape),
                "pack",
                0,
                exact_dtype=True,
            ),
            TensorField(
                ("images",),
                "int32",
                ("image", 5),
                "pack",
                0,
                minimum=0,
                exact_dtype=True,
            ),
        ],
        [
            *base.capacities,
            Capacity("visual_capacity", "visual slots", "sum", ("tiles",), 0),
            Capacity("max_images", "images", "sum", ("images",), 0),
        ],
    )


def _tokens(context):
    if not context.model.config.get("vision"):
        return context
    batches = []
    for batch in context.batches:
        if not batch.limits.keys() >= _LIMITS or any(
            type(batch.limits.get(key)) is not int or not 1 <= batch.limits[key] < 2**28
            for key in _LIMITS
        ):
            raise ValueError(
                "image_text requires positive visual_capacity and max_images limits"
            )
        batches.append(
            replace(
                batch,
                limits={k: v for k, v in batch.limits.items() if k not in _LIMITS},
            )
        )
    return replace(context, batches=tuple(batches))


def defaults(context, *, preset):
    return text.defaults(_tokens(context), preset=preset)


def buffers(context, batch, paths, case):
    buffers = text.buffers(_tokens(context), batch, paths, case)
    vision = context.model.config.get("vision")
    if not vision:
        return buffers
    c = Vision(**vision)
    limits = context.batches[batch].limits
    result = []
    for b in buffers:
        # Complete documents stay on one partition. Reserve for skew and let
        # packing check the actual per-worker span and tile capacities.
        slots = min(
            b.fields[text.TOKENS][0],
            limits["visual_capacity"],
            context.microbatch_limits.get("visual_capacity", limits["visual_capacity"]),
        )
        count = min(
            slots,
            limits["max_images"],
            context.microbatch_limits.get("max_images", limits["max_images"]),
        )
        result.append(
            replace(
                b,
                fields={
                    **b.fields,
                    geometry.TILES: (slots, *c.tile_shape),
                    geometry.IMAGES: (count, 5),
                },
            )
        )
    return tuple(result)


def adapter(config, layout, *, base):
    original = base(config, layout)
    if not config.vision:
        return original
    c = Vision(**config.vision)
    shapes = layout.buffer.fields
    (tokens,) = shapes[text.TOKENS]
    (local,) = layout.local_shape(text.TOKENS)
    extra = geometry.fields(
        c,
        local,
        shapes[geometry.TILES][0],
        shapes[geometry.IMAGES][0],
        rotary_tokens=tokens if config.global_mrope else local,
    )
    rows = layout.placement.region(text.TOKENS, (tokens,), layout.logical_rank)[0]
    # Reconstruct geometry in logical coordinates before slicing. Only the
    # local feature map and the declared rotary coordinates reach the device.
    scratch = 0
    if local != tokens:
        scratch = 4 * tokens
        if c.kind == "qwen" and not config.global_mrope:
            scratch += 12 * tokens

    def fill(context, arrays):
        original.fill(context, arrays)
        geometry.fill(c, context, arrays, rows=rows if local != tokens else None)

    views = [
        v for v in original.views if v.source not in (geometry.TILES, geometry.IMAGES)
    ]
    return replace(
        original,
        views=[*views, InputView(geometry.TILES, geometry.TILES)],
        metadata=[*original.metadata, *extra],
        fill=fill,
        # Per-document masks and positions, and up to four patch rows per
        # slot with axes, four bilinear taps and interpolation products.
        fill_scratch_bytes=original.fill_scratch_bytes
        + scratch
        + 32 * tokens
        + 1024 * shapes[geometry.TILES][0],
    )


def representative(context, batch, physical):
    base = text.representative(_tokens(context), batch, physical)
    vision = context.model.config.get("vision")
    if not vision:
        return base
    c = Vision(**vision)
    (sample,) = base.samples
    length = sample.dimensions["position"]
    n = min(length, physical.fields[geometry.TILES][0])
    h = isqrt(n)
    w = n // h
    slots = h * w
    side = c.side
    values = dict(sample.values)
    values[geometry.IMAGES] = IntegerRuns(
        [(1, i) for i in (0, h, w, h * side, w * side)]
    )
    values[geometry.TILES] = UniformIntegers(0, 255)
    runs = [(slots, c.image_token)]
    if slots < length:
        runs.append((length - slots, 0))
    values[text.TOKENS] = IntegerRuns(runs)
    samples = [
        RepresentativeSample(values, {"position": length, "visual": slots, "image": 1})
    ]
    if sample.count > 1:
        other = {
            **sample.values,
            text.TOKENS: UniformIntegers(
                0, min(c.image_token, c.video_token or c.image_token) - 1
            ),
        }
        samples.append(
            RepresentativeSample(
                other,
                {"position": length, "visual": 0, "image": 0},
                count=sample.count - 1,
            )
        )
    return RepresentativePattern("packed_image_text", samples)
