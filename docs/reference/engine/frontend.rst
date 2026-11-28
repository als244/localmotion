Frontend
========

The PyTorch frontend: the controls that shape what a builder captures, and the
runtime opened for PyTorch. Each control is a separate decision:

- ``partition`` (`PartitionPolicy`, `IsolateOperations`) sets the
  checkpoint-stage boundaries;
- ``chunking`` (`ChunkPolicy`, `ChunkRegions`, `AxisChunks`) runs selected
  regions of a stage in slices along one axis;
- ``graph_pair_policy`` (`GraphPairPolicy`) sets what each stage's save and
  recompute variants keep for backward: each variant's `RetentionPolicy`
  threshold, rules and default, with the flop formulas custom operators
  register, decide its saved-state cut;
- ``gradient_destination_rules`` (`GradientDestinationRule`) let an opaque
  operator add into existing gradient storage;
- `ChunkRegions.lifetimes` (`ExecutionLifetimes`) moves, compacts or replays
  operations inside a task.

Changing a control changes the tasks, their memory and their time, so each
candidate is built and profiled; planning then chooses among the measured
variants and where their values live. A value a variant keeps for backward may
still be spilled.

.. autoclass:: localmotion.pytorch.Runtime

.. autoclass:: localmotion.frontend.RuntimeFrontend

.. autoclass:: localmotion.pytorch.InvocationResult
   :exclude-members: wait

.. autoclass:: localmotion.pytorch.ObjectiveResult

.. autoclass:: localmotion.pytorch.TensorSpec

.. autoclass:: localmotion.pytorch.PartitionPolicy

.. autodata:: localmotion.pytorch.partition.policy.PartitionSpec

.. autoclass:: localmotion.pytorch.IsolateOperations

.. autoclass:: localmotion.pytorch.GraphPairPolicy

.. autoclass:: localmotion.pytorch.RetentionPolicy

.. autoclass:: localmotion.pytorch.RetentionRule

.. autoclass:: localmotion.pytorch.OperatorClass

.. autoclass:: localmotion.pytorch.ChunkPolicy

.. autoclass:: localmotion.pytorch.StageInfo

.. autoclass:: localmotion.pytorch.capture.TensorGeometry

.. autoclass:: localmotion.pytorch.AxisChunks

.. autoclass:: localmotion.pytorch.ChunkAxis

.. autoclass:: localmotion.pytorch.AxisFrom

.. autoclass:: localmotion.pytorch.ChunkLocal

.. autoclass:: localmotion.pytorch.OperatorRule

.. autoclass:: localmotion.pytorch.ChunkRegions

.. autoclass:: localmotion.pytorch.ExecutionLifetimes

.. autoclass:: localmotion.pytorch.LifetimeRule

.. autoclass:: localmotion.pytorch.LifetimeSelection

.. autoclass:: localmotion.pytorch.LifetimeOperation

.. autoclass:: localmotion.pytorch.ReadonlyOperator

.. autoclass:: localmotion.pytorch.LayoutIndependentOperator

.. autoclass:: localmotion.pytorch.GradientDestinationRule

.. autoclass:: localmotion.pytorch.GradientDestinationContext

.. autoclass:: localmotion.pytorch.GradientDestination

.. autoclass:: localmotion.pytorch.GradientDestinationMapping

.. autoclass:: localmotion.pytorch.DestinationView
