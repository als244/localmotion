"""Train Qwen3.8 LoRA adapters on FineWeb-Edu using the saved 32-GPU plan."""

from functools import partial

from examples.pipeline._qwen_execute import execute_cli, run_updates
from examples.pipeline._qwen_moe import GPUS_PER_NODE, RANKS

from .settings import OUTPUT, SEQUENCE_LENGTH, TOKENS

train = partial(
    run_updates,
    sequence_length=SEQUENCE_LENGTH,
    tokens=TOKENS,
    # Long captures compete with the host spill pool. Profile one GPU per node.
    profile_ranks=range(0, RANKS, GPUS_PER_NODE),
)


if __name__ == "__main__":
    execute_cli(train, OUTPUT, __doc__)
