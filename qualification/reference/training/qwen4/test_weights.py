"""Trainable FP32 parameters can be their own native optimizer masters."""

import io
import json
import tarfile

import torch

from qualification.reference.training.qwen4.compare import snapshot_sample
from qualification.reference.training.qwen4.weights import RankArchive


def test_native_and_separate_masters(tmp_path):
    path = tmp_path / "rank.lm"
    gain, decay, frozen = ("blocks.0." + k for k in ("gain", "A_log", "frozen"))
    moment = "optimizer." + decay + ".exp_avg"
    values = {
        gain: 3.0,
        "master." + gain: 4.0,
        decay: 5.0,
        moment: 0.1,
        moment + "_sq": 0.02,
    }
    tensors = []
    model_tensors = [
        {
            "archive": key,
            "tensor": {
                "geometry": {"dtype": "float32"},
                "identity": {"role": "parameter"},
                "ownership": {"trainable": key != frozen},
            },
        }
        for key in (gain, decay, frozen)
    ]
    with tarfile.open(path, "w") as archive:

        def put(key, blob):
            info = tarfile.TarInfo(key)
            info.size = len(blob)
            archive.addfile(info, io.BytesIO(blob))

        for name, value in values.items():
            put(name, torch.tensor([value], dtype=torch.float32).numpy().tobytes())
            tensors.append(
                {
                    "name": name,
                    "member": name,
                    "dtype": "float32",
                    "storage_elements": 1,
                    "shape": [1],
                    "stride": [1],
                    "storage_offset": 0,
                }
            )
        put(
            "manifest.json",
            json.dumps({"tensors": tensors, "model_tensors": model_tensors}).encode(),
        )
    archive = RankArchive(path)
    masters = archive.layer_parameters()[0]
    assert {k: v.item() for k, v in masters.items()} == {"gain": 4.0, "A_log": 5.0}
    sampled = snapshot_sample(archive)["tensors"]
    assert set(sampled) == {"master." + gain, "master." + decay, moment, moment + "_sq"}
    assert sampled["master." + decay].item() == 5.0
    archive.trainable = ()
    checkpoint = snapshot_sample(archive)["tensors"]
    assert checkpoint["master." + decay].item() == 5.0
