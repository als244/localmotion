"""Build DP8 and EP8 for both retention policies on one GPU."""

from localmotion import build_training, parameter_summary

from .settings import OUTPUT, candidates, workload

if __name__ == "__main__":
    setup = workload()
    print(parameter_summary(setup), flush=True)
    build_training(OUTPUT / "builds.lm", setup, build_candidates=candidates())
