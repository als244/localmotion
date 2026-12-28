Planning
========

Solve on CPU for a verified execution `Plan` within `MemoryBudgets`, jointly
optimizing microbatch ordering (`StepDataOrdering`), save/recompute choices,
residency, and asynchronous transfers.

Core planning and sweeps
------------------------

.. autofunction:: localmotion.plan_program

.. autoclass:: localmotion.MemoryBudgets

.. autoclass:: localmotion.Plan
   :show-inheritance:

.. autofunction:: localmotion.sweep_programs

.. autoclass:: localmotion.SweepResult
   :show-inheritance:

.. autoclass:: localmotion.artifacts.sweep.SweepCase

Derived programs
----------------

Derive alternate step shapes or operations from an already-captured `Program`
without rebuilding on GPU.

.. autofunction:: localmotion.optimizer_program

.. autofunction:: localmotion.backward_program

.. autofunction:: localmotion.instantiate_examples

Offline service planning
------------------------

Replan and compare exported service measurements on a CPU machine.
``plan_training("measurements.lm", "plans.lm", global_batch=batch, report="plans.html")`` writes an
executable bundle and its offline report.

.. autoclass:: localmotion.PlanningInputs

.. autofunction:: localmotion.plan_training

.. _memory-report:

Interactive device memory sweeps
---------------------------------

Use :func:`localmotion.write_memory_report` to compare device budgets and global batches on CPU
from a single ``measurements.lm`` export. The :doc:`offline sweep guide
</python/advanced/offline-sweeps>` shows how to inspect the curves and
select a saved winner for training.

.. autofunction:: localmotion.write_memory_report

.. autoclass:: localmotion.MemoryReport

.. autoclass:: localmotion.MemoryBatch

Saved training Plans
--------------------

.. autofunction:: localmotion.validate_plans

.. autofunction:: localmotion.load_plans

.. autofunction:: localmotion.format_plans

.. autoclass:: localmotion.SavedPlan

.. autoclass:: localmotion.offline.PlanningSweep

.. autoclass:: localmotion.offline.SweepRow

.. autoclass:: localmotion.offline.LocalPlans
   :show-inheritance:
