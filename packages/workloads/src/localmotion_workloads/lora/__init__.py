"""Configure LoRA adapters or inspect trainable parameters."""

__all__ = ["configure_lora", "parameter_report"]


def __getattr__(name):
    if name == "configure_lora":
        from .selection import configure_lora

        return configure_lora
    if name == "parameter_report":
        from mlops.lora import parameter_report

        return parameter_report
    raise AttributeError(name)
