"""CPU-only declarations shared by the built-in family registrations."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

from localmotion_workloads.providers import ModelImplementation


@dataclass(frozen=True)
class ParameterInitialization:
    """Parameter-distribution choices for the shared bounded decoder initializer."""

    log_uniform_decay: bool = False
    time_bias: int = 0
    normal_leaves: tuple[str, ...] = ("gate_up_weight", "down_weight")
    zero_leaves: tuple[str, ...] = ()
    one_leaves: tuple[str, ...] = ()
    zero_suffixes: tuple[str, ...] = ()
    buffer_values: Callable | None = None


@dataclass(frozen=True)
class Family:
    """One family's catalog, checkpoint and public training integration.

    ``presets`` contains (size, description) rows. Shapes
    themselves live in the family's config module. ``training`` names an
    installed registration hook, imported only when loading components.
    """

    name: str
    presets: tuple[tuple[str, str], ...] = ()
    implementations: tuple[ModelImplementation, ...] = ("pytorch", "mlops")
    implementation_paths: Mapping[str, str] = field(default_factory=dict)
    lora_targets: tuple[str, ...] | None = None
    shared_expert_targets: tuple[str, ...] | None = None
    mixture: bool = False
    expert_parallel: bool = False
    checkpoint_reader: str | None = None
    checkpoint_types: tuple[str, ...] = ()
    initialization: ParameterInitialization | None = None
    training: str | None = None
    validate_pretrained: Callable[[dict, Any], None] | None = None
    pretrained_config: Callable[[dict, dict, dict], dict] | None = None
    parameter_dtypes: Mapping[str, str] = field(default_factory=dict)
    quantization_file: str | None = None
    inspect_quantized_only: bool = False

    def __post_init__(self):
        from localmotion_client.config.precision import parameter_dtypes

        object.__setattr__(
            self, "parameter_dtypes", parameter_dtypes(self.parameter_dtypes)
        )

    def model_class(self, implementation: str) -> Any:
        """Load the requested backend only when constructing a model."""
        from importlib import import_module

        from .families import family_module

        if implementation not in self.implementations:
            raise ValueError(f"{self.name} has no {implementation!r} implementation")
        if target := self.implementation_paths.get(implementation):
            module, _, name = target.partition(":")
            return getattr(import_module(module), name)
        return family_module(self.name, f"implementations.{implementation}").Model
