"""Build both 16-rank layouts on one GPU."""

from settings import PREPARATION, RANKS, workload

from localmotion import build_training
from localmotion_client import BuildCandidates
from localmotion_client.parallelism import data_parallel

if __name__ == "__main__":
    build_training(
        PREPARATION / "builds.lm",
        workload(),
        build_candidates=BuildCandidates(
            microbatch_sizes=[65536],
            microbatch_limits={"max_sequence_length": 4096, "max_sequences": 128},
            parallelism=[
                data_parallel(RANKS),
                data_parallel(RANKS, ranks_per_replica=8),
            ],
        ),
    )
