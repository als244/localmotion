"""Command-line paths and connection settings shared by the demo files."""

import argparse
from pathlib import Path


def arguments(
    name,
    dataset,
    *,
    saved_plan=False,
    checkpoint=None,
    nodes=0,
    prebuild=False,
    device_gib=None,
):
    parser = argparse.ArgumentParser(description=name.replace("_", " "))
    connection = parser.add_mutually_exclusive_group()
    connection.add_argument(
        "--host", default="training-host", help="OpenSSH host alias"
    )
    connection.add_argument(
        "--url", help="HTTPS service URL or an existing loopback tunnel"
    )
    parser.add_argument(
        "--port", type=int, default=8000, help="service port on that host"
    )
    parser.add_argument("--data", type=Path, default=Path("data") / dataset)
    parser.add_argument("--output", type=Path, default=Path("runs/client") / name)
    parser.add_argument("--steps", type=int, default=4)
    if device_gib is not None:
        parser.add_argument(
            "--device-gib",
            type=float,
            default=device_gib,
            help="GPU memory budget per rank in GiB (default %(default)s)",
        )
    if prebuild:
        parser.add_argument(
            "--build-only",
            type=Path,
            nargs="?",
            const=Path("builds.lm"),
            metavar="PATH",
            help="build all ranks on one GPU and save to a new .lm file or directory",
        )
    if checkpoint is not None:
        parser.add_argument(
            "--checkpoint",
            default=checkpoint,
            help="Hub ID or absolute path on the training server",
        )
    if nodes:
        parser.add_argument(
            "--nodes",
            nargs=nodes,
            metavar="NODE",
            help=(
                f"{nodes} registered node names ordered fastest-first; "
                "when omitted, picked from list_hardware() by GPU capacity"
            ),
        )
    parser.add_argument(
        "--repeat-first-batch",
        action="store_true",
        help="repeat real data for a short learning check",
    )
    if saved_plan:
        parser.add_argument(
            "--prepared",
            type=Path,
            required=True,
            help="directory containing the saved plans.lm",
        )
    options = parser.parse_args()
    if options.steps < 1:
        parser.error("--steps must be positive")
    if not prebuild or options.build_only is None:
        (options.output / "traces").mkdir(parents=True, exist_ok=True)
    return options
