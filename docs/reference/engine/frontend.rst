Frontend
========

PyTorch capture policies and runtime frontend bindings. Each policy shapes what
a builder captures, builds, and profiles; planning then chooses among the
measured variants and where saved tensors reside.

Runtime and invocation
----------------------

.. autoclass:: localmotion.pytorch.Runtime

.. autoclass:: localmotion.frontend.RuntimeFrontend

.. autoclass:: localmotion.pytorch.InvocationResult
   :exclude-members: wait

.. autoclass:: localmotion.pytorch.ObjectiveResult

.. autoclass:: localmotion.pytorch.TensorSpec

Stage partitioning
------------------

``partition="auto"`` follows repeated children in a module hierarchy, such as
blocks in a decoder stack. ``"whole"`` makes one stage. For custom boundaries,
implement `PartitionPolicy.assign_stages` and map each executable FX node to
a contiguous stage. Build derives inputs, outputs and backward dependencies
at those boundaries. Follow a six-operation graph from export to stages in
:doc:`Stage partitioning <../../examples/custom-partitioning>`.

.. autoclass:: localmotion.pytorch.PartitionPolicy

.. autodata:: localmotion.pytorch.partition.policy.PartitionSpec

.. autoclass:: localmotion.pytorch.IsolateOperations

Graph pairs and retention
-------------------------

Control what each stage's save and recompute variants retain for backward.

.. autoclass:: localmotion.pytorch.GraphPairPolicy

.. autoclass:: localmotion.pytorch.RetentionPolicy

.. autoclass:: localmotion.pytorch.RetentionRule

.. autoclass:: localmotion.pytorch.OperatorClass

Axis chunking
-------------

``chunking=None`` runs stages whole. A `ChunkPolicy` examines each `StageInfo`
and returns `AxisChunks` to slice compatible inputs along a shared axis.
Map stage input positions to tensor dimensions. For a row-wise projection
with 17 rows and chunk size 7, this produces two 7-row calls and one 3-row
call with the same weights. Use `ChunkRegions` to choose slices separately
for operations within a stage. See the
:doc:`worked projection <../../python/advanced/build/chunking>` for the callback
and how backward combines gradients.

.. autoclass:: localmotion.pytorch.ChunkPolicy

.. autoclass:: localmotion.pytorch.StageInfo

.. autoclass:: localmotion.pytorch.capture.TensorGeometry

.. autoclass:: localmotion.pytorch.AxisChunks

.. autoclass:: localmotion.pytorch.ChunkAxis

.. autoclass:: localmotion.pytorch.AxisFrom

.. autoclass:: localmotion.pytorch.ChunkLocal

.. autoclass:: localmotion.pytorch.OperatorRule

.. autoclass:: localmotion.pytorch.ChunkRegions

Execution lifetimes
-------------------

Move, compact, or replay operations inside a task (`ChunkRegions.lifetimes`).

.. autoclass:: localmotion.pytorch.ExecutionLifetimes

.. autoclass:: localmotion.pytorch.LifetimeRule

.. autoclass:: localmotion.pytorch.LifetimeSelection

.. autoclass:: localmotion.pytorch.LifetimeOperation

.. autoclass:: localmotion.pytorch.ReadonlyOperator

.. autoclass:: localmotion.pytorch.LayoutIndependentOperator

Gradient destinations
---------------------

Allow opaque operators to accumulate directly into existing gradient storage.

.. autoclass:: localmotion.pytorch.GradientDestinationRule

.. autoclass:: localmotion.pytorch.GradientDestinationContext

.. autoclass:: localmotion.pytorch.GradientDestination

.. autoclass:: localmotion.pytorch.GradientDestinationMapping

.. autoclass:: localmotion.pytorch.DestinationView
