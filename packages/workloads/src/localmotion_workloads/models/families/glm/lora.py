"""Apply the same adapter selection to GLM checkpoint and catalog models."""

from localmotion_workloads.lora import configure_lora


def enable_lora(model, config):
    configure_lora(
        model,
        rank=config.lora_rank,
        alpha=config.lora_alpha,
        factor_dtype=config.lora_factor_dtype,
        head="lora" if config.lora_head else "frozen",
    )
