"""Fresh Python workers for repository clients, with one visible GPU per rank."""

import sys
from collections.abc import Iterable, Mapping


def training_worker_environment(
    environment: Mapping[str, str], *, rank: int, world_size: int
) -> dict[str, str]:
    """Set rank and thread defaults before the training worker imports PyTorch."""
    child = {
        **environment,
        "RANK": str(rank),
        "WORLD_SIZE": str(world_size),
        "LOCAL_RANK": "0",
        "LOCAL_WORLD_SIZE": "1",
    }
    # A host-wide OpenMP team per GPU makes small initialization copies expensive.
    child.setdefault("OMP_NUM_THREADS", "1")
    if world_size > 1:
        # Match torchrun's default during preparation and communication calibration.
        child.setdefault("TORCH_NCCL_ASYNC_ERROR_HANDLING", "1")
    return child


def worker_command(
    module: str, arguments: Iterable[object], *, ranks: int = 1
) -> list[str]:
    python = [sys.executable, *(["-S"] if sys.flags.no_site else [])]
    if ranks == 1:
        return [*python, "-u", "-m", module, *map(str, arguments)]
    return distributed_command(
        [
            *python,
            "-u",
            "-m",
            "localmotion.orchestration.launch.rank_device",
            "-m",
            module,
            *map(str, arguments),
        ],
        ranks=ranks,
    )


def distributed_command(command: Iterable[str], *, ranks: int) -> list[str]:
    """Launch an already wrapped per-rank command on one node."""
    if ranks == 1:
        return list(command)
    python = [sys.executable, *(["-S"] if sys.flags.no_site else [])]
    return [
        *python,
        "-m",
        "torch.distributed.run",
        "--standalone",
        f"--nproc-per-node={ranks}",
        "--no-python",
        *command,
    ]
