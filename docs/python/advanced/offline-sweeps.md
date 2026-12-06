# Compare memory and bandwidth offline

One measurement run can support several allocations. Copy `measurements.lm` to a
machine with the CPU planner and the workload package installed. The example
compares three GPU budgets using both the measured link and a named PCIe
scenario. All rates are absolute GiB/s. [CPU-only installation](../../install.md#cpu-only-offline-planner-no-gpu)

```python
from localmotion import load_plans, plan_training
from localmotion_client import BatchConfig, Memory, PlanCandidates, TransferRates

candidates = PlanCandidates(
    memory=[Memory(device_gib=gib, spill_gib=96) for gib in (12, 16, 24)],
    communication=[TransferRates("pcie", fetch_gib_per_second=24, evict_gib_per_second=21)],
)
plan_training(
    "measurements.lm",
    "plans.lm",
    global_batch=BatchConfig(limits={"token_capacity": 2097152, "max_sequences": 4096}),
    plan_candidates=candidates,
    report="plans.html",
)

for name, plan in load_plans("plans.lm").items():
    print(name, plan.estimated_step_seconds)
```

Open `plans.html` to compare predicted full-update times, memory and admitted
schedules. Infeasible cases include the reason. Each link scenario has its own
winner for each budget. At execution, the service automatically selects the
fastest measured winner that fits the allocation. A custom-rate plan can be
replayed by passing its name to `create_training_client`.
[Named cases and replay](planning.md#named-cases-and-transfer-rates) ·
[Runnable example](../../../examples/advanced/offline_sweep.py)
