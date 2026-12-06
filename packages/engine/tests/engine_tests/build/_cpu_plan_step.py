"""Plan a saved distributed training build without importing GPU code."""

import importlib.abc
import sys
from pathlib import Path


class CPUOnly(importlib.abc.MetaPathFinder):
    def find_spec(self, name, *args):
        if name.split(".")[0] in {"torch", "mlops"} or name.startswith(
            ("localmotion.runtime", "localmotion.build", "localmotion.execution")
        ):
            raise AssertionError("CPU planning imported " + name)


sys.meta_path.insert(0, CPUOnly())

from engine_tests.offline._communication import estimated_communication  # noqa: E402
from localmotion import (  # noqa: E402
    MeasuredProgram,
    MemoryBudgets,
    Plan,
    plan_program,
    write_report,
)

measured = MeasuredProgram.load(sys.argv[1])
world = measured.program.parallelism.world_size
plan = plan_program(
    measured,
    memory_budgets=MemoryBudgets(measured.fixed_device_bytes + (8 << 20), 8 << 20),
    communication_info=estimated_communication(
        measured.program,
        topology={"node": tuple(range(world))},
    ),
)
destination = Path(sys.argv[2])
plan.save(destination / "plan.lm")
loaded = Plan.load(destination / "plan.lm")
assert loaded.simulation_only_reasons
assert loaded._accumulation_plan is None
assert loaded.summary["logical_ranks"] == world
assert any(task.phase == "weight_communication" for task in loaded.program.tasks)
write_report(loaded, destination / "report")
print("CPU-only full-step planning and archive roundtrip passed")
