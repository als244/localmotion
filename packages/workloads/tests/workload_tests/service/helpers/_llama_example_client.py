"""Verify Llama training and checkpoint continuation with a lightweight client."""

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
# A copied example tree lives beside this script on Tubingen; a checkout does
# on Chicago. Neither route installs the engine or supplied model package.
here = Path(__file__).resolve().parent
application = next(
    parent for parent in (here, *here.parents) if (parent / "examples").is_dir()
)
sys.path.insert(0, str(application))
sys.path.insert(0, str(here))
from _example_resume import run_continuation  # noqa: E402

from examples.advanced.checkpoint_resume import llama_workload  # noqa: E402
from examples.data.text import TokenBatches  # noqa: E402
from localmotion_client import SSH, BuildCandidates, Memory, ServiceClient  # noqa: E402
from localmotion_client.preparation import PlanningOptions  # noqa: E402


def final_checkpoint(checkpoint, destination):
    info = checkpoint.manifest().result().info
    assert info.completed_updates == info.metadata["next_update"] == 3
    checkpoint.download(destination).result()
    with tarfile.open(destination / "ranks/rank-00000.lm") as archive:
        manifest = json.load(archive.extractfile("manifest.json"))
    return {row["name"]: row["blake3"] for row in manifest["tensors"]}


def qualify(options):
    connection = (
        {"ssh": SSH(options["ssh_host"], options["port"])}
        if options.get("ssh_host")
        else {"base_url": f"http://127.0.0.1:{options['port']}"}
    )
    with (
        TemporaryDirectory(prefix="localmotion-llama-example-") as temporary,
        ServiceClient(**connection, token=options["token"]) as service,
    ):
        root = Path(temporary)
        data = root / "data"
        data.mkdir()
        values = np.arange(4096, dtype=np.uint32) % 32
        values.tofile(data / "train.bin")
        ((values + 7) % 32).tofile(data / "val.bin")
        (data / "meta.json").write_text(json.dumps({"vocab_size": 512}))
        workload = llama_workload(
            preset="tiny",
            sequence_length=4,
            sequences_per_step=3,
            memory=Memory(2, 0.125),
        )
        request = dict(
            config=workload,
            build_candidates=BuildCandidates(microbatch_sizes=[4, 12]),
            planning=PlanningOptions(microbatch_counts=[1, 3]),
        )
        first, resumed = run_continuation(
            service,
            root,
            request,
            TokenBatches(data, 4, 3),
            pieces=2,
            validation=TokenBatches(data, 4, 3, split="val"),
        )
        metrics, continuation = first.metrics, resumed.metrics
        assert all(np.isfinite(row["loss"]) for row in metrics)
        assert final_checkpoint(
            first.checkpoint, root / "first-checkpoint"
        ) == final_checkpoint(resumed.checkpoint, root / "resumed-checkpoint")
        return {
            "client_host": socket.gethostname(),
            "runs": [first.run_id, resumed.run_id],
            "metrics": metrics,
            "resumed_metrics": continuation,
            "exact_checkpoint_continuation": True,
            "actual_example": True,
        }


raw = sys.stdin.buffer.read((4 << 20) + 1)
assert len(raw) <= 4 << 20
print(json.dumps(qualify(json.loads(raw))))
