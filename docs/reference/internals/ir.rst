Programs and schedules
======================

The framework-neutral program a frontend lowers a model into, and the
schedules planned for it. Nothing here imports a framework, so a saved program
can be planned, simulated and admitted with no model and no device.

- A `LocalMotionProgram` holds the objects (`ObjectSpec`), the storage they
  occupy (`AliasGroupSpec`), the tasks that read and write them (`TaskSpec`,
  costed by `~localmotion.ir.TaskCost`), and the alternative task sequences
  planning chooses between (`TaskAlternativeGroup`).
- A `MemorySchedule` says where each storage starts, which `MemoryAction`
  moves it at each task boundary, and where it ends; an `ExecutionPlan` binds
  a schedule to its selections, entrypoints and admitted memory.
- `index_program`, `index_memory_schedule` and `index_execution_plan` flatten
  a value into arrays once, for a caller that plans or simulates it
  repeatedly.

.. autoclass:: localmotion.ir.LocalMotionProgram

.. autoclass:: localmotion.ir.DeviceSpec

.. autoclass:: localmotion.ir.ObjectSpec

.. autoclass:: localmotion.ir.ObjectRole

.. autoclass:: localmotion.ir.Persistence

.. autoclass:: localmotion.ir.AliasGroupSpec

.. autoclass:: localmotion.ir.MutationSpec

.. autoclass:: localmotion.ir.TransferSpec

.. autoclass:: localmotion.ir.TransferPhase

.. autoclass:: localmotion.ir.SharedResidencyPolicy

.. autoclass:: localmotion.ir.ResourceSpec

.. autoclass:: localmotion.ir.ResourceKind

.. autoclass:: localmotion.ir.TaskSpec

.. autoclass:: localmotion.ir.TaskCost

.. autoclass:: localmotion.ir.TaskResourcePhase

.. autoclass:: localmotion.ir.TaskOverlapCost

.. autoclass:: localmotion.ir.CopyOverlapRates

.. autoclass:: localmotion.ir.TaskAlternativeGroup

.. autoclass:: localmotion.ir.TaskAlternativeOption

.. autoclass:: localmotion.ir.TaskAlternativeChoice

.. autoclass:: localmotion.ir.MemorySchedule

.. autoclass:: localmotion.ir.MemoryAction

.. autoclass:: localmotion.ir.MemoryActionKind

.. autoclass:: localmotion.ir.MemoryLocation

.. autoclass:: localmotion.ir.ResidencySpec

.. autoclass:: localmotion.ir.ExecutionPlan

.. autoclass:: localmotion.ir.EntrypointSpec

.. autoclass:: localmotion.ir.PhysicalAdmission

.. autoclass:: localmotion.ir.PlanPrediction

.. autofunction:: localmotion.ir.shared_residency_footprint

.. autoclass:: localmotion.ir.SharedResidencyFootprint

.. autofunction:: localmotion.ir.index_program

.. autoclass:: localmotion.ir.IndexedProgram

.. autofunction:: localmotion.ir.index_memory_schedule

.. autoclass:: localmotion.ir.IndexedMemorySchedule

.. autofunction:: localmotion.ir.index_execution_plan

.. autoclass:: localmotion.ir.IndexedExecutionPlan

.. autoexception:: localmotion.ir.ValidationError
