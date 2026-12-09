"""CUDA tensor views backed by pinned host spill storage."""

from functools import cache
from typing import cast

import torch

from localmotion.libraries import resolve_library


@cache
def _load_adapter() -> None:
    path = resolve_library("liblocalmotion_pytorch.so")
    if path is None:
        raise RuntimeError(
            "mapped parameter storage requires the LocalMotion PyTorch adapter"
        )
    torch.ops.load_library(str(path))  # type: ignore[no-untyped-call]


def device_view(
    host: torch.Tensor, device: torch.device, *, representative: bool = False
) -> torch.Tensor:
    if host.numel() == 0:
        return torch.empty(0, dtype=torch.uint8, device=device)
    _load_adapter()
    dispatch = torch.empty(0, dtype=torch.uint8, device=device)
    return cast(
        torch.Tensor,
        torch.ops.localmotion._pinned_cuda_bytes(host, dispatch, representative),
    )


def representative_storage(size: int, device: torch.device) -> torch.UntypedStorage:
    host = torch.empty(size, dtype=torch.uint8, device="cpu", pin_memory=True)
    return device_view(host, device, representative=True).untyped_storage()
