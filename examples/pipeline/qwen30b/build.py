"""Compile the candidate rank programs on one build GPU."""

import argparse

from localmotion_client import BuildCandidates
from localmotion_client.parallelism import data_parallel

from .settings import OUTPUT, workload

candidates = BuildCandidates(
    microbatch_sizes=[8192, 16384, 32768, 65536],
    microbatch_limits={"max_sequence_length": 4096, "max_sequences": 128},
    parallelism=[data_parallel(8)],
)

if __name__ == "__main__":
    from localmotion import build_training, parameter_summary

    from .layouts import benchmark_8, benchmark_16

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--layout", choices=["dp8", "compare-8", "compare-16"], default="dp8"
    )
    layout = parser.parse_args().layout
    print(parameter_summary(workload), flush=True)
    build_training(
        OUTPUT / "builds.lm",
        workload,
        build_candidates={
            "dp8": candidates,
            "compare-8": benchmark_8,
            "compare-16": benchmark_16,
        }[layout],
    )
