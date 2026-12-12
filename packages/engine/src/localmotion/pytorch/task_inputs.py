"""Bounded, alias-preserving task inputs, with explicit caller overrides."""

from collections.abc import Mapping, Sequence
from typing import Any, cast

import torch

from localmotion.artifacts.program import Program
from localmotion.errors import CaptureError

from .accelerator import DEVICE_TYPE
from .control_samples import copy_sample


def prepare_inputs(
    program: Program,
    key: str,
    device: torch.device,
    *,
    supplied: Sequence[Any] | None = None,
    slots: Sequence[Mapping[str, Any]] = (),
    values: Mapping[str, Any] | None = None,
) -> tuple[Any, ...]:
    description = program.bindings["task_inputs"][key]
    if supplied is not None:
        if len(supplied) != description["count"]:
            raise ValueError(f"{key}: supplied input count differs from the task")
        return tuple(supplied)
    arguments: list[Any] = [None] * description["count"]
    for position, value in description["static_values"]:
        arguments[position] = value
    for slot in slots:
        if values is not None and slot["object_id"] in values:
            arguments[slot["leaf_index"]] = values[slot["object_id"]]
    geometries = dict(
        zip(
            description["tensor_positions"], description["tensor_geometry"], strict=True
        )
    )
    groups: dict[int, list[int]] = {}
    for position, group in zip(
        description["tensor_positions"], description["tensor_aliases"], strict=True
    ):
        groups.setdefault(group, []).append(position)
    provenance = description.get("provenance", ())
    for positions in groups.values():
        missing = [position for position in positions if arguments[position] is None]
        if not missing:
            continue
        existing = [
            arguments[position]
            for position in positions
            if arguments[position] is not None
        ]
        geometry = geometries[positions[0]]
        on_device = geometry["device_type"] == DEVICE_TYPE
        target = device if on_device else torch.device("cpu")
        capacity = max(_extent(geometries[position]) for position in positions)
        mapped = description.get("mapped_inputs", {}).get(str(positions[0]))
        if existing:
            storage = existing[0].untyped_storage()
        elif mapped:
            from .mapped import representative_storage

            storage = representative_storage(
                capacity,
                device,
                cache_rows=geometry["shape"][0] if mapped == "ssd" else 0,
            )
        else:
            storage = torch.zeros(
                capacity, dtype=torch.uint8, device=target
            ).untyped_storage()
        for position in missing:
            geometry = geometries[position]
            value = torch.empty(0, dtype=_dtype(geometry), device=target).set_(
                storage,
                geometry["storage_offset"],
                geometry["shape"],
                geometry["stride"],
            )
            source = provenance[position] if provenance else {}
            if not existing:
                _initialize(value, source, seed=position)
            arguments[position] = value
    return tuple(arguments)


def _dtype(geometry: Mapping[str, Any]) -> torch.dtype:
    return cast(torch.dtype, getattr(torch, geometry["dtype"].removeprefix("torch.")))


def _extent(geometry: Mapping[str, Any]) -> int:
    span = (
        0
        if 0 in geometry["shape"]
        else 1
        + sum(
            (size - 1) * stride
            for size, stride in zip(geometry["shape"], geometry["stride"], strict=True)
        )
    )
    return int((geometry["storage_offset"] + span) * _dtype(geometry).itemsize)


_FLOAT_DTYPES = {torch.float32, torch.float64, torch.float16, torch.bfloat16}
_FP8_DTYPES = {
    dtype
    for name in ("float8_e4m3fn", "float8_e5m2")
    if (dtype := getattr(torch, name, None)) is not None
}


def _leaf_name(source: Mapping[str, Any]) -> str:
    name = source.get("source")
    if not isinstance(name, str) or not name:
        return ""
    return name.rsplit(".", 1)[-1].lower()


def _is_bias(source: Mapping[str, Any]) -> bool:
    leaf = _leaf_name(source)
    return leaf == "bias" or leaf.endswith("_bias")


def _is_positive_scale(source: Mapping[str, Any]) -> bool:
    leaf = _leaf_name(source)
    return leaf in {"amax", "scale", "scales"} or leaf.endswith(
        ("_amax", "_scale", "_scales", "_denominator")
    )


def _fill_uint8_range(value: torch.Tensor, low: int, high: int, *, seed: int) -> None:
    generator = torch.Generator(device=value.device).manual_seed(seed)
    if value.dtype is torch.uint8:
        value.random_(low, high, generator=generator)
        return
    if value.is_contiguous():
        value.view(torch.uint8).random_(low, high, generator=generator)
        return
    raw = torch.empty(value.shape, dtype=torch.uint8, device=value.device)
    raw.random_(low, high, generator=generator)
    value.copy_(raw.view(value.dtype))


def _initialize(
    value: torch.Tensor, source: Mapping[str, Any], *, seed: int = 0
) -> None:
    role = source.get("role")
    if "value" in source or "value_bytes" in source:
        copy_sample(value, source)
    elif role in {"control", "constant", "optimizer_hyperparameter"}:
        raise CaptureError(
            f"task input {source.get('source')} needs caller-supplied values"
        )
    elif role == "statistic":
        value.fill_(1)
    elif value.dtype in _FLOAT_DTYPES:
        if role in {"optimizer_state", "gradient"}:
            value.zero_()
        elif role in {"parameter", "buffer"} and _is_bias(source):
            # Router/layer biases must not overwhelm small synthetic logits and
            # collapse MoE expert routing onto a handful of active experts.
            value.zero_()
        elif role in {"parameter", "buffer"} and _is_positive_scale(source):
            value.fill_(1.0)
        else:
            value.uniform_(
                -0.02,
                0.02,
                generator=torch.Generator(device=value.device).manual_seed(seed),
            )
    elif value.dtype in _FP8_DTYPES:
        if role in {"optimizer_state", "gradient"}:
            value.zero_()
        else:
            # Byte range 0x38..0x3f decodes to finite values in [0.5, 1.875] for
            # both float8_e4m3fn and float8_e5m2 (no zeros, subnormals, or NaNs).
            _fill_uint8_range(value, 0x38, 0x40, seed=seed)
    elif value.dtype is torch.uint8 and role == "parameter":
        # Byte range 0x79..0x7f is finite in both MXFP8 UE8M0 exponents
        # (2^-6..1.0) and packed NVFP4 E2M1 nibbles (non-zero weights).
        _fill_uint8_range(value, 0x79, 0x80, seed=seed)
    else:
        value.zero_()
