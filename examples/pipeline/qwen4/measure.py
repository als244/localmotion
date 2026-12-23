"""Measure Qwen4 on one GPU or an eight-GPU node for decoder training."""

import argparse
import os

from examples.pipeline._qwen_moe import worker_resources
from localmotion_client import ServiceClient

from .settings import DECODER, OUTPUT


def measure(service, nodes):
    service.measure_training(
        OUTPUT / "builds.lm",
        OUTPUT / "measurements.lm",
        worker_resources=worker_resources(nodes, node_count=1) if DECODER else None,
        progress=True,
    ).result()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    if DECODER:
        parser.add_argument("--nodes", required=True, nargs=1, help="Service node ID")
    args = parser.parse_args()
    with ServiceClient(
        os.environ.get("LOCALMOTION_URL", "http://127.0.0.1:8000")
    ) as client:
        measure(client, args.nodes if DECODER else None)
