Frontend
========

PyTorch capture policies and runtime frontend bindings. Each policy shapes what
a builder captures, builds, and measurements; planning then chooses among the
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
at those boundaries. Compare both modes on Qwen3-30B-A3B in
:doc:`Stage partitioning <../../examples/custom-partitioning>`.

.. autoclass:: localmotion.pytorch.PartitionPolicy

.. autodata:: localmotion.pytorch.partition.policy.PartitionSpec

.. autoclass:: localmotion.pytorch.IsolateOperations

Graph pairs and retention
-------------------------

A `GraphPairPolicy` gives the save and recompute forms independent rules for
retaining forward values. Compare Qwen attention under all three packed-text
presets in :doc:`Graph-pair policies <../../python/advanced/build/stage-policies>`.

.. autoclass:: localmotion.pytorch.GraphPairPolicy

.. autoclass:: localmotion.pytorch.RetentionPolicy

.. autoclass:: localmotion.pytorch.RetentionRule

.. autoclass:: localmotion.pytorch.OperatorClass

Axis chunking
-------------

``chunking=None`` runs stages whole. A `ChunkRegions` policy partitions a
task into execution regions. Its `ChunkPolicy` returns `AxisChunks` for
regions that run in slices and None for regions that run whole. Follow one
128K-token sequence through Qwen’s forward and backward regions in
:doc:`Axis chunking <../../python/advanced/build/chunking>`.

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
