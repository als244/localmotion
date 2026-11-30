"""Build one unfinalized preparation template in an isolated CPU worker subprocess."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from localmotion.diagnostics.progress import Progress
from localmotion.orchestration.launch.workers import Workers
from localmotion.training.preparation.capture.build import build_template
from localmotion.training.preparation.phases.artifacts import attempt
from localmotion.training.preparation.phases.job import load_job


def run_candidate(
    directory: str | Path,
    key: str,
    *,
    rank: int = 0,
    rank_map: dict[int, int] | None = None,
) -> bool:
    """Build one template with ``finalize=False`` and save ``programs/<key>.lm``."""
    root, registry, inventory = load_job(directory)
    mapping = {0: 0} if rank_map is None else rank_map
    group = Workers(rank, mapping)
    path = root / "programs" / f"{key}.lm"

    def capture() -> None:
        program = build_template(
            registry,
            inventory,
            key,
            rank_map=group.rank_map,
            finalize=False,
        )
        program.save(path)

    reporter = Progress(lambda line: print(line, flush=True))
    with reporter.activate():
        return attempt(root, key, "build", capture, group)


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) < 2:
        raise SystemExit(
            "usage: python -m localmotion.training.preparation.phases.build_candidate "
            "<job_dir> <template_key> [rank] [rank_map_json]"
        )
    directory = args[0]
    key = args[1]
    rank = int(args[2]) if len(args) >= 3 else 0
    rank_map = (
        {int(k): int(v) for k, v in json.loads(args[3]).items()}
        if len(args) >= 4
        else None
    )
    run_candidate(directory, key, rank=rank, rank_map=rank_map)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
