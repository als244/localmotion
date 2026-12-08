"""Build one 32K LoRA microbatch per rank for flat DP8."""

from settings import PREPARATION, RANKS, SEQUENCE_LENGTH, workload

from localmotion import build_training
from localmotion_client.parallelism import data_parallel
from localmotion_client.text import text_build_candidates

candidates = text_build_candidates(
    microbatch_tokens=[SEQUENCE_LENGTH],
    max_sequence_length=SEQUENCE_LENGTH,
    max_sequences_per_microbatch=1,
    parallelism=[data_parallel(RANKS)],
)

if __name__ == "__main__":
    build_training(PREPARATION / "builds.lm", workload(), build_candidates=candidates)
