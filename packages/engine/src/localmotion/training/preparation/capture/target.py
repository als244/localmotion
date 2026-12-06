"""Current target checks shared by saved build and measurement reuse."""

from dataclasses import replace

from localmotion.artifacts.program import Program, is_finalized


def check_target(program: Program, *, for_finalization: bool = False) -> Program:
    """Bind a compatible unfinalized capture to its measurement GPU."""
    import torch

    from localmotion.artifacts._values import plain
    from localmotion.artifacts.device import require_compiled_device
    from localmotion.pytorch.numerics import (
        program_numerical_contracts,
        validate_numerical_settings,
    )
    from localmotion.pytorch.toolchain import build_setup

    require_compiled_device(program, 0)
    saved = plain(program.setup)
    target = build_setup(torch.device("cuda", 0))
    if saved != target:
        if (
            not for_finalization
            or is_finalized(program)
            or not saved.get("gpu")
            or {**saved, "gpu": target["gpu"]} != target
        ):
            raise ValueError(
                "measurement device/toolchain differs from the saved Program"
            )
        # CUDA capability, compiler build and numerical settings still match.
        # Kernel finalization and all measurements run on this physical GPU.
        program = replace(program, setup=target)
    validate_numerical_settings(program_numerical_contracts(program))
    return program
