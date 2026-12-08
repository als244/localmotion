"""Translate validated safetensors declarations into worker-local byte ranges."""

from functools import cache
from math import prod

from mlops.sequential_moe.precision.safetensors import DTYPES

from localmotion.checkpoint.file_ranges import FileRange


class FileIndex:
    def __init__(self, reader):
        self.reader = reader

        # Resolve each shard once. The length prefix locates its payload, and
        # the reader has already checked every extent against that payload.
        @cache
        def payload(shard):
            path = reader.path(shard)
            with path.open("rb") as stream:
                prefix = stream.read(8)
            if len(prefix) != 8:
                raise EOFError(f"truncated safetensors header in {path}")
            return path, 8 + int.from_bytes(prefix, "little")

        self.payload = payload

    def ranges(self, parts, dtype):
        # Casts use the model's ordinary copy path, including its rounding.
        if any(
            DTYPES[self.reader.info[key]["dtype"]] != dtype for key, _, _ in parts()
        ):
            return None
        return self._ranges(parts(), dtype.itemsize)

    def _ranges(self, parts, width):
        for name, offset, elements in parts:
            info = self.reader.info[name]
            if offset < 0 or elements < 0 or offset + elements > prod(info["shape"]):
                raise ValueError(f"checkpoint slice leaves {name}")
            path, payload = self.payload(self.reader.files[name])
            yield FileRange(
                path,
                payload + info["data_offsets"][0] + offset * width,
                elements * width,
            )
