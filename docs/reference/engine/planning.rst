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

.. autoclass:: localmotion.PlanningInputs

.. autoclass:: localmotion.training.preparation.offline.sweep.PlanningSweep

.. autoclass:: localmotion.training.preparation.offline.sweep.SweepRow

.. autoclass:: localmotion.training.preparation.offline.plans.LocalPlans
   :show-inheritance:

.. autoclass:: localmotion.training.preparation.planning.requests.PlanningRequest

.. autoclass:: localmotion.training.preparation.capture.templates.TemplateUse
