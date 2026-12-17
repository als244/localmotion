"""Measure the 32-rank builds on four eight-GPU nodes."""

import argparse
import os

from localmotion_client import Resources, ServiceClient

from .settings import GPUS_PER_NODE, NODES, OUTPUT


def measure(service, nodes):
    if len(nodes) != NODES or len(set(nodes)) != NODES:
        raise ValueError(f"Choose {NODES} distinct service nodes")
    # Each contiguous group of ranks must share an intra-node fabric.
    workers = [
        Resources(node=node, devices=[index])
        for node in nodes
        for index in range(GPUS_PER_NODE)
    ]
    service.measure_training(
        OUTPUT / "builds.lm",
        OUTPUT / "measurements.lm",
        worker_resources=workers,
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
