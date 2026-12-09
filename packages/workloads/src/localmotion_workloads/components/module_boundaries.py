"""Optional checkpoint boundaries at entry to selected PyTorch modules."""

from dataclasses import dataclass
from fnmatch import fnmatchcase


@dataclass(frozen=True)
class BeforeModules:
    """Keep the base partition and split when execution enters a matching module."""

    patterns: tuple[str, ...]
    base: str = "auto"

    def __post_init__(self):
        if self.base not in ("auto", "whole"):
            raise ValueError("module boundaries require an auto or whole base")
        if (
            not self.patterns
            or isinstance(self.patterns, str)
            or any(not isinstance(p, str) or not p for p in self.patterns)
        ):
            raise ValueError("module boundaries require nonempty path patterns")
        object.__setattr__(self, "patterns", tuple(self.patterns))

    def assign_stages(self, graph_module, module):
        from localmotion.pytorch.partition.policy import resolve_partition_assignments

        base, _ = resolve_partition_assignments(graph_module, module, self.base)
        paths = {path for path, _ in module.named_modules()}
        selected = set()
        for pattern in self.patterns:
            matches = {path for path in paths if fnmatchcase(path, pattern)}
            if not matches:
                raise ValueError(f"no module matched checkpoint boundary {pattern!r}")
            selected.update(matches)
        previous_stage, previous_paths, stage = None, set(), -1
        result = {}
        for node, original in base.items():
            current = {
                path
                for path, _ in node.meta.get("nn_module_stack", {}).values()
                if path in selected
            }
            if original != previous_stage or current - previous_paths:
                stage += 1
            result[node.name] = stage
            previous_stage, previous_paths = original, current
        return result


def register(registry):
    from localmotion.training.components import PolicyComponent
    from localmotion_workloads.components.source import component_source

    registry.add_policy(
        PolicyComponent(
            "localmotion/before_modules@1",
            "partition",
            BeforeModules,
            lambda config: config,
        ),
        source=component_source(("components/module_boundaries.py",)),
    )
