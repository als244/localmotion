# Reusable planning and budget sweeps

A saved MeasuredProgram contains its Program and applied measurements. It can be
loaded independently, without a model instance, compiler cache, GPU, or runtime
pool. Planning accepts new memory budgets and communication costs each time.

## Replan one program

```python
from localmotion import (
    MeasuredProgram, CommunicationInfo, MemoryBudgets, plan_program, write_report,
)

program = MeasuredProgram.load("measured.lm")
communication = CommunicationInfo(
    fetch_bytes_per_second=24e9, evict_bytes_per_second=20e9,
)
for gib in (8, 16, 28):
    plan = plan_program(
        program,
        memory_budgets=MemoryBudgets(execution_bytes=gib << 30, spill_bytes=144 << 30),
        communication_info=communication,
    )
    plan.save(f"plan-{gib}.lm")
    write_report(plan, f"report-{gib}")
    print(gib, plan.summary)
```

`execution_bytes` is the total per-rank device allowance, including recorded
runtime/provider overhead. `spill_bytes` is a separate per-rank storage capacity.
Preparation creates no pool whose size limits later searches. Measured task
implementations, shapes, and compatibility requirements remain fixed.

## Compare candidates

`sweep_programs` is an optional convenience loop. It records infeasible cases and
keeps each successful Plan plus a winner for each budget. Callers can instead
write their own loop over `plan_program`. The convenience sweep uses default
traversal; use an explicit loop to compare orderings. See
[planning and search options](../reference/engine/planning.rst).

```python
from localmotion import sweep_programs

result = sweep_programs(
    {"batch4": MeasuredProgram.load("batch4.lm"),
     "batch8": MeasuredProgram.load("batch8.lm")},
    memory_budgets=[MemoryBudgets(gib << 30, 144 << 30) for gib in (8, 16, 28)],
    communication_info=communication,
)
result.save("sweep.lm")
write_report(result, "sweep-report")
for budget, plan in result.best_per_budget.items():
    print(budget, plan.summary)
```

The candidates should represent equivalent useful work when comparing throughput.
Planning does not build new candidates or measure missing tasks. Invalid inputs
and implementation errors propagate; an unsuccessful search is retained as a
case with diagnostics.

## Execute the selected artifact

A separate worker loads a selected Plan and supplies its model tensors and
rank-local inputs. It does not repeat build, measurement, or search. See the
[Executor reference](../reference/engine/execution.rst) for initialization and execution.
The Plan archive includes selected task code, schedule, memory layout, logical
groups and input contracts. Weights and compatible provider libraries remain
external. Compiler caches are optional and are not part of the artifact store.

Manual task durations and memory values can produce simulation reports through
`Measurements` and `apply_measurements`. Values without measurement metadata are estimates.
Estimated memory does not qualify a Plan for execution. Unknown workspace or
provider overhead must be supplied explicitly; it never defaults to zero.

For reproducible comparisons, keep the Program, Measurements, CommunicationInfo,
selected Plans and reports alongside the configuration and source revision. Each
phase artifact is one archive file. The [phase API guide](../python/phases.md)
describes their contents and compatibility checks.
