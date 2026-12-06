Steps and tasks
===============

A step's and a task's records, which planning, simulation, the runtime and the
diagnostics read in place of anything a framework produced.
`StepDataOrdering` is how a step walks its examples. The task records say
what a frontend captured, compiled and measured for one task: the roles of its
arguments (`TaskInputRole`), the storage it promises to use
(`TaskStorageContract`), the allocations its measured runs made
(`TaskAllocationContract`), and its measurement (`TaskObservation`).

.. autoclass:: localmotion.step.StepDataOrdering

.. autoclass:: localmotion.task.TaskInputRole

.. autodata:: localmotion.task.inputs.REPRESENTATIVE_VALUE_POLICY

.. autoclass:: localmotion.task.storage.TaskStorageContract

.. autoclass:: localmotion.task.storage.StorageRoot

.. autoclass:: localmotion.task.storage.StorageRootKind

.. autoclass:: localmotion.task.storage.OutputView

.. autoclass:: localmotion.task.storage.MutationBinding

.. autoclass:: localmotion.task.allocations.contract.TaskAllocationContract

.. autoclass:: localmotion.task.allocations.contract.TaskAllocationContractStep

.. autoclass:: localmotion.task.allocations.events.TaskAllocationEvent

.. autoclass:: localmotion.task.allocations.events.TaskAllocationOperation

.. autoclass:: localmotion.task.measurements.TaskObservation

.. autoclass:: localmotion.task.measurements.TaskOutputInputBinding
