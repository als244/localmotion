"""Verify Regression training and checkpoint continuation with a lightweight client."""

import importlib.abc
import json
import socket
import sys
import tarfile
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


class Block(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, *args):
        if fullname.split(".")[0] in {
            "torch",
            "triton",
            "mlops",
            "localmotion",
            "localmotion_workloads",
        }:
            raise AssertionError("client imported " + fullname)


sys.meta_path.insert(0, Block())
here = Path(__file__).resolve().parent
application = next(
    parent for parent in (here, *here.parents) if (parent / "examples").is_dir()
)
sys.path.insert(0, str(application))
sys.path.insert(0, str(here))
from _example_resume import run_continuation  # noqa: E402
from _regression_batches import SyntheticBatches, regression_request  # noqa: E402
from _regression_service_client import Oracle  # noqa: E402

from localmotion_client import SSH, ServiceClient  # noqa: E402


def final_checkpoint(checkpoint, destination, initial, ranks):
    info = checkpoint.manifest().result().info
    assert info.completed_updates == info.metadata["next_update"] == 3
    checkpoint.download(destination).result()
    values = {
        name: np.zeros(np.size(value), np.float32) for name, value in initial.items()
    }
    covered = {name: np.zeros(value.shape, bool) for name, value in values.items()}
    hashes = {}
    for rank in range(ranks):
        with tarfile.open(destination / f"ranks/rank-{rank:05d}.lm") as archive:
            manifest = json.load(archive.extractfile("manifest.json"))
            assert not manifest["derived_tensors"] and not manifest["gathered_tensors"]
            for row in manifest["tensors"]:
                hashes[rank, row["name"]] = row["blake3"]
                if row["name"] not in initial:
                    continue
                assert row["dtype"] == "torch.float32" and row["storage_offset"] == 0
                value = np.frombuffer(
                    archive.extractfile(row["member"]).read(),
                    dtype="<f4" if manifest["byteorder"] == "little" else ">f4",
                )
                start = row.get("region_offset", 0)
                end = min(start + value.size, values[row["name"]].size)
                owned = value[: end - start]
                destination_values = values[row["name"]][start:end]
                already = covered[row["name"]][start:end]
                np.testing.assert_array_equal(
                    destination_values[already], owned[already]
                )
                destination_values[:] = owned
                already[:] = True
    assert all(part.all() for part in covered.values())
    return hashes, {
        name: value.reshape(np.shape(initial[name])) for name, value in values.items()
    }


def qualify(options):
    connection = (
        {"ssh": SSH(options["ssh_host"], options["port"])}
        if options.get("ssh_host")
        else {"base_url": f"http://127.0.0.1:{options['port']}"}
    )
    with (
        TemporaryDirectory(prefix="localmotion-regression-example-") as temporary,
        ServiceClient(**connection, token=options["token"]) as service,
    ):
        root = Path(temporary)
        source = SyntheticBatches(ranks=options["ranks"])
        first, resumed = run_continuation(
            service,
            root,
            regression_request(options["ranks"], options["pieces"]),
            source,
            pieces=options["pieces"],
        )
        metrics, continuation = first.metrics, resumed.metrics
        for row in metrics + continuation:
            assert 0 < row["execution_seconds"] <= row["client_elapsed_seconds"]
        assert [row["loss"] for row in metrics[1:]] == [
            row["loss"] for row in continuation
        ]
        initial = options["initial"]
        oracle = Oracle(initial, "float32")
        for index, row in enumerate(metrics):
            batch = source[index]
            _, expected, gradients = oracle.forward_backward(
                inputs=np.stack([datum.inputs["value"] for datum in batch]),
                targets=np.stack([datum.loss_inputs["targets"] for datum in batch]),
                weights=np.array(
                    [datum.loss_inputs["weights"] for datum in batch], np.float32
                ),
            )
            np.testing.assert_allclose(row["loss"], expected, rtol=2e-5, atol=1e-6)
            oracle.update(gradients)
        hashes, actual = final_checkpoint(
            first.checkpoint, root / "first-checkpoint", initial, options["ranks"]
        )
        resumed_hashes, _ = final_checkpoint(
            resumed.checkpoint, root / "resumed-checkpoint", initial, options["ranks"]
        )
        assert hashes == resumed_hashes
        for name, value in actual.items():
            np.testing.assert_allclose(
                value - np.array(initial[name], np.float32),
                oracle.weights[name] - np.array(initial[name], np.float32),
                rtol=3e-4,
                atol=3e-6,
            )
        return {
            "client_host": socket.gethostname(),
            "runs": [first.run_id, resumed.run_id],
            "ranks": options["ranks"],
            "pieces": options["pieces"],
            "metrics": metrics,
            "resumed_metrics": continuation,
            "exact_checkpoint_continuation": True,
            "actual_example": True,
            "independent_loss_and_weights": True,
        }


raw = sys.stdin.buffer.read((4 << 20) + 1)
assert len(raw) <= 4 << 20
print(json.dumps(qualify(json.loads(raw))))
