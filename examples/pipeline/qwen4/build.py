"""Build full-length and 8K-chunked projection and expert candidates."""

from localmotion import build_training
from localmotion_client import BuildCandidates
from localmotion_client.preparation import Policy
from localmotion_client.text import text_build_candidates

from .settings import OUTPUT, SEQUENCE_LENGTH, workload

partition = Policy(
    "localmotion/before_modules@1",
    {"base": "auto", "patterns": ["*blocks.1.attn_hyper_connection"]},
)
cases = [
    text_build_candidates(
        microbatch_tokens=[SEQUENCE_LENGTH],
        max_sequences_per_microbatch=1,
        max_sequence_length=SEQUENCE_LENGTH,
        projection_chunks=[chunk],
        moe_chunks=[chunk],
        partition=partition,
        retention=["attention-input"],
    ).cases[0]
    for chunk in (0, 8192)
]
candidates = BuildCandidates(
    cases=cases,
    microbatch_limits={"max_sequence_length": SEQUENCE_LENGTH, "max_sequences": 1},
)

if __name__ == "__main__":
    build_training(OUTPUT / "builds.lm", workload(), build_candidates=candidates)
