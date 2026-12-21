"""Measure DP32 and four EP8 groups on four eight-GPU nodes."""

import argparse
import os

from examples.pipeline._qwen_moe import NODES, worker_resources
from localmotion_client import ServiceClient

from .settings import OUTPUT


def measure(service, nodes):
    service.measure_training(
        OUTPUT / "builds.lm",
        OUTPUT / "measurements.lm",
        worker_resources=worker_resources(nodes),
        progress=True,
    ).result()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nodes", required=True, nargs=NODES, help="Service node IDs")
    args = parser.parse_args()
    with ServiceClient(
        os.environ.get("LOCALMOTION_URL", "http://127.0.0.1:8000")
    ) as client:
        measure(client, args.nodes)
