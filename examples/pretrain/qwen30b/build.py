"""Compile the eight logical ranks on one build GPU."""

from localmotion_client import BuildCandidates
from localmotion_client.parallelism import data_parallel

from .settings import workload

candidates = BuildCandidates(
    microbatch_sizes=[8192, 16384, 32768, 65536],
    microbatch_limits={"max_sequence_length": 4096, "max_sequences": 128},
    parallelism=[data_parallel(8)],
)

if __name__ == "__main__":
    from localmotion import build_training

    build_training("builds.lm", workload, build_candidates=candidates)
