"""Framework-neutral memory planning and transparent execution support."""

from importlib import import_module
from importlib.metadata import PackageNotFoundError, version
from typing import Any

try:
    __version__ = version("localmotion")
except PackageNotFoundError:  # pragma: no cover - source tree without install
    __version__ = "0.1.0.dev0"

_PUBLIC = {
    "export_huggingface": "export_hf",
    "local_client": "server.local",
    "build_forward": "build.forward",
    "build_forward_backward": "build.training",
    "build_step": "build.step",
    "build_training": "training.preparation.prebuilt",
    "parameter_summary": "training.parameters",
    "prebuild_training": "training.preparation.prebuilt",
    "write_memory_report": "training.preparation.offline.memory_report",
    "MemoryReport": "training.preparation.offline.memory_report",
    "MemoryBatch": "training.preparation.offline.memory_report",
    "plan_training": "training.preparation.offline.executable",
    "validate_plans": "training.preparation.artifacts.receipts",
    "format_plans": "inspect_plans",
    "load_plans": "training.preparation.artifacts.catalog",
    "SavedPlan": "training.preparation.artifacts.catalog",
    "Program": "artifacts",
    "Measurements": "artifacts",
    "MeasuredProgram": "artifacts",
    "Plan": "artifacts",
    "TaskMeasurement": "artifacts",
    "SweepResult": "artifacts",
    "apply_measurements": "measurement.apply",
    "measure_computation": "measurement.computation",
    "MeasurementOptions": "task.measurement_options",
    "TaskMeasurementCache": "measurement.cache",
    "OverlapMeasurementCache": "measurement.overlap_cache",
    "measure_overlap": "measurement.overlap",
    "MemoryBudgets": "artifacts.budgets",
    "PoolMemoryMeasurement": "artifacts.pool_memory",
    "measure_pool_memory": "measurement.pool_memory",
    "CommunicationInfo": "communication",
    "measure_communication": "communication.measure",
    "plan_program": "planning.plan",
    "optimizer_program": "planning.training.operations",
    "backward_program": "planning.training.backward",
    "instantiate_examples": "planning.training.examples",
    "sweep_programs": "planning.sweep",
    "PlanningInputs": "training.preparation.offline.inputs",
    "write_report": "reporting",
    "Executor": "execution",
    "ExecutionResult": "execution",
    "TensorChunk": "artifacts.tensors",
    "save_checkpoint": "checkpoint",
    "load_checkpoint": "checkpoint",
    "Parallelism": "parallelism",
    "ParameterStorage": "parallelism",
    "Replicated": "parallelism",
    "Sharded": "parallelism",
    "GroupRef": "parallelism",
    "Resource": "resources",
    "OperatorPreparation": "operator_preparation",
}


def __getattr__(name: str) -> Any:
    if name not in _PUBLIC:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(f".{_PUBLIC[name]}", __name__), name)
    globals()[name] = value
    return value


__all__ = ["__version__", *_PUBLIC]
