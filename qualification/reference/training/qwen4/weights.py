"""Read one upstream layer or one LocalMotion export tensor at a time."""

import json
import mmap
import subprocess
import tarfile
import tempfile
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path

import torch
from safetensors import safe_open
from torch import nn


class Checkpoint:
    def __init__(self, directory, device="cuda", dtype=None):
        self.directory = Path(directory)
        self.device = device
        self.dtype = dtype
        self.index = json.loads(
            (self.directory / "model.safetensors.index.json").read_text()
        )["weight_map"]
        self.files = {}
        self.context = ExitStack()

    def tensor(self, name):
        file = self.index[name]
        if file not in self.files:
            self.files[file] = self.context.enter_context(
                safe_open(self.directory / file, framework="pt", device="cpu")
            )
        return self.files[file].get_tensor(name)

    def configure(self, module, prefix):
        state = {k: self.placed(self.tensor(prefix + k)) for k in module.state_dict()}
        module.load_state_dict(state, assign=True, strict=True)
        return module.requires_grad_(False)

    def placed(self, value):
        return value.to(
            device=self.device, dtype=self.dtype if value.is_floating_point() else None
        )


class ShardedEmbedding(nn.Module):
    """Evaluate the upstream hash IDs on CPU, returning just the selected features."""

    def __init__(self, checkpoint, prefix):
        super().__init__()
        self.shards = [
            checkpoint.tensor(f"{prefix}shard_{i}.weight")
            for i in range(
                sum(k.startswith(prefix + "shard_") for k in checkpoint.index)
            )
        ]
        self.ends = torch.tensor([s.size(0) for s in self.shards]).cumsum(0)
        self.output_dtype = checkpoint.dtype
        # The upstream wrapper consults weight.device before invoking the lookup.
        self.register_buffer("weight", torch.empty(0), persistent=False)

    def forward(self, ids):
        ids = ids.cpu()
        flat = ids.flatten()
        shard_ids = torch.bucketize(flat, self.ends, right=True)
        features = torch.empty(
            (flat.numel(), self.shards[0].size(1)), dtype=self.shards[0].dtype
        )
        start = 0
        for i, shard in enumerate(self.shards):
            rows = (shard_ids == i).nonzero().flatten()
            features[rows] = shard[flat[rows] - start]
            start += shard.size(0)
        return features.view(*ids.shape, -1).to(
            dtype=self.output_dtype or features.dtype
        )


class RankArchive:
    def __init__(self, path):
        path = Path(path)
        if path.is_dir():
            rank = path / "ranks" / "rank-00000.lm"
            path = rank if rank.exists() else path / "rank-00000.lm.zst"
        with ExitStack() as stack:
            if path.suffix == ".zst":
                stream = stack.enter_context(tempfile.TemporaryFile())
                subprocess.run(["zstd", "-qdc", path], stdout=stream, check=True)
                stream.seek(0)
            else:
                stream = stack.enter_context(path.open("rb"))
            self.data = mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_COPY)
            with tarfile.open(fileobj=stream, mode="r:") as archive:
                manifest = json.load(archive.extractfile("manifest.json"))
                self.rows = {
                    r["name"]: (r, archive.getmember(r["member"]).offset_data)
                    for r in manifest["tensors"]
                }
                self.compute_dtypes = {
                    row["archive"]: getattr(
                        torch, row["tensor"]["geometry"]["dtype"].removeprefix("torch.")
                    )
                    for row in manifest.get("model_tensors", ())
                    if row["tensor"]["identity"]["role"] == "parameter"
                }
                self.trainable = tuple(
                    row["archive"]
                    for row in manifest.get("model_tensors", ())
                    if row["tensor"]["identity"]["role"] == "parameter"
                    and row["tensor"]["ownership"]["trainable"]
                )

    def tensor(self, name):
        row, offset = self.rows[name]
        dtype = getattr(torch, row["dtype"].removeprefix("torch."))
        data = torch.frombuffer(
            self.data, dtype=dtype, offset=offset, count=row["storage_elements"]
        )
        return data.as_strided(row["shape"], row["stride"], row["storage_offset"])

    def layer_parameters(self):
        result = defaultdict(dict)
        for parameter_name in self.trainable:
            name = "master." + parameter_name
            if name not in self.rows:
                name = parameter_name
            parts = parameter_name.split(".", 2)
            if parts[0] == "blocks":
                _, layer, suffix = parts
                result[int(layer)][suffix] = self.tensor(name).float().clone()
        return dict(result)
