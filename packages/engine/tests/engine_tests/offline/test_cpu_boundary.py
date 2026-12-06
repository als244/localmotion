"""The public offline path must work even when GPU/framework imports fail."""

import os
import subprocess
import sys
import sysconfig
from dataclasses import replace
from pathlib import Path

from localmotion import MemoryBudgets, plan_program

from ._example import communication, measured, options


def test_fresh_cpu_process_load_plan_replan_and_report(tmp_path):
    source = measured()
    source = replace(
        source, program=replace(source.program, executables={"update_impl": b"opaque"})
    )
    original = plan_program(
        source,
        memory_budgets=MemoryBudgets(100, 64),
        communication_info=communication(),
        search_options=options(),
    )
    original.save(tmp_path / "input.lm")
    root = Path(__file__).resolve().parents[5]
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES="",
        PYTHONPATH=os.pathsep.join(
            (
                str(root / "packages/engine/src"),
                str(root),
                sysconfig.get_path("purelib"),
            )
        ),
    )
    code = """
import importlib.abc, sys
from pathlib import Path
class NoExecutionImports(importlib.abc.MetaPathFinder):
    def find_spec(self, name, *args):
        blocked = ('torch', 'triton', 'mlops', 'localmotion_workloads',
                   'localmotion_client.service', 'localmotion_client.training',
                   'localmotion_client.transport',
                   'localmotion.runtime', 'localmotion.pytorch',
                   'localmotion.compilation', 'localmotion.store')
        if any(name == item or name.startswith(item + '.') for item in blocked):
            raise AssertionError('Offline pipeline imported ' + name)
sys.meta_path.insert(0, NoExecutionImports())
from localmotion import (CommunicationInfo, Plan, Measurements, TaskMeasurement,
                         Parallelism, ParameterStorage, Sharded,
                         apply_measurements, plan_program, write_report)
from localmotion.parallelism.resolve import ParameterGeometry, resolve_parameters
from localmotion.planning.memory_search import GenericPlanningOptions, SearchOptions
from localmotion.planning.shared import shared_memory
plan = Plan.load('input.lm')
parallelism = Parallelism.dp(
    ranks_per_replica=8, num_replicas=2, min_shard_bytes=0
)
assert parallelism.group('all_ranks').size == 8
parameter, = resolve_parameters(parallelism, (
    ParameterGeometry(('weight',), (32, 32), True),
))
assert parameter.copies(0) == tuple(range(16))
assert parameter.compute_weights.region(0) == (0, 128)
assert plan.program.executables['update_impl'] == b'opaque'
updated = plan.measured_program.measurements.merge(Measurements(
    tasks={'update_impl': TaskMeasurement(duration_seconds=2e-6)},
))
result = plan_program(apply_measurements(plan.program, updated),
    memory_budgets=plan.memory_budgets, communication_info=plan.communication_info,
    search_options=SearchOptions(generic=GenericPlanningOptions(
        minimum_object_bytes_evict_eligible=0), workers=1))
assert result.timeline.makespan_ns == 4000
result.save('output.lm')
restored = Plan.load('output.lm')
assert restored.program.executables == plan.program.executables
write_report(restored, 'report')
assert not Path('.localmotion').exists()
print('CPU-only archive, measurement override, planning and report passed')
"""
    result = subprocess.run(
        [sys.executable, *(["-S"] if sys.flags.no_site else []), "-c", code],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "passed" in result.stdout
