"""Compile the eight logical ranks on one build GPU."""

from localmotion import build_training
from localmotion_client import BuildCandidates

from .settings import workload

candidates = BuildCandidates(microbatch_sizes=[16384, 32768, 65536])

if __name__ == "__main__":
    build_training("build.lm", workload, build_candidates=candidates)
