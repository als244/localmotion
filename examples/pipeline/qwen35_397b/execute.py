"""Run full-parameter updates on FineWeb-Edu with a saved 32-GPU plan."""

from functools import partial

from examples.pipeline._qwen_execute import execute_cli, run_updates

from .settings import OUTPUT, SEQUENCE_LENGTH, TOKENS

train = partial(run_updates, sequence_length=SEQUENCE_LENGTH, tokens=TOKENS)


if __name__ == "__main__":
    execute_cli(train, OUTPUT, __doc__)
