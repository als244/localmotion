"""Optional NVML payload samples in the selected worker's NVTX timeline."""

import ctypes
import logging
from collections.abc import Callable

import torch

from localmotion.libraries import resolve_library

_LOG = logging.getLogger(__name__)


def start() -> Callable[[], None] | None:
    """Start a per-window sampler. An unavailable counter must not strand peers."""
    try:
        path = resolve_library("liblocalmotion_nvlink.so")
        if path is None:
            raise RuntimeError("rebuild with NVTX counters support")
        library = ctypes.CDLL(str(path))
        begin = library.localmotion_nvlink_start
        begin.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_void_p)]
        begin.restype = ctypes.c_char_p
        end = library.localmotion_nvlink_stop
        end.argtypes = [ctypes.c_void_p]
        end.restype = ctypes.c_char_p
        # A masked worker's CUDA ordinal need not be the NVML index.
        uuid = torch.cuda.get_device_properties(torch.cuda.current_device()).uuid
        handle = ctypes.c_void_p()
        error = begin(f"GPU-{uuid}".encode("ascii"), ctypes.byref(handle))
        if error:
            raise RuntimeError(error.decode(errors="replace"))
    except (AttributeError, OSError, RuntimeError) as exc:
        _LOG.warning("NVML NVLink samples unavailable: %s", exc)
        return None

    def stop() -> None:
        if handle.value:
            error = end(handle)
            handle.value = None
            if error:
                _LOG.warning(
                    "NVML NVLink sampling interrupted: %s",
                    error.decode(errors="replace"),
                )

    return stop
