Planning
========

Choose how a `ProfiledProgram` runs within `MemoryBudgets`, on the CPU:
`~localmotion.plan_program` plans one Program, and `sweep_programs` several
candidates at several budgets. The order a step walks its examples
(`StepDataOrdering`) is a planning choice; their shapes are fixed at build. `optimizer_program`, `backward_program` and `instantiate_examples`
derive other Programs from a captured one without rebuilding it, and
`PlanningInputs` replans the measurements a service preparation exports.

.. autofunction:: localmotion.plan_program

.. autoclass:: localmotion.MemoryBudgets

.. autoclass:: localmotion.Plan
   :show-inheritance:

.. autofunction:: localmotion.sweep_programs

.. autoclass:: localmotion.SweepResult
   :show-inheritance:

.. autoclass:: localmotion.artifacts.sweep.SweepCase

.. autofunction:: localmotion.optimizer_program

.. autofunction:: localmotion.backward_program

.. autofunction:: localmotion.instantiate_examples

.. autoclass:: localmotion.PlanningInputs

.. autoclass:: localmotion.training.preparation.planning.requests.PlanningRequest

.. autoclass:: localmotion.training.preparation.capture.templates.TemplateUse

.. autoclass:: localmotion.training.preparation.offline.plans.LocalPlans
   :show-inheritance:

.. autoclass:: localmotion.training.preparation.offline.sweep.PlanningSweep

.. autoclass:: localmotion.training.preparation.offline.sweep.SweepRow
