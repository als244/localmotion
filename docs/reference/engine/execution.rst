Execution and checkpoints
=========================

Run a verified `Plan` in a fresh worker process and stream checkpoints or
exported weights. An `Executor` installs the bounded device allocator for the
life of the process; after `Executor.close` or a failure, start a new process.
The spill pool must match the one measured during profiling.

Executor and results
--------------------

.. autoclass:: localmotion.Executor

.. autoclass:: localmotion.ExecutionResult

.. autoclass:: localmotion.TensorChunk

Checkpoints and weight export
-----------------------------

.. autofunction:: localmotion.save_checkpoint

.. autofunction:: localmotion.load_checkpoint

.. autofunction:: localmotion.checkpoint.write_checkpoint

.. autofunction:: localmotion.checkpoint.checkpoint_size

.. autofunction:: localmotion.checkpoint.write_weights

.. autofunction:: localmotion.checkpoint.weights_size

Spill pools
-----------

.. autoclass:: localmotion.memory.SpillPool

.. autoclass:: localmotion.memory.PinnedHostPool
   :show-inheritance:

.. autofunction:: localmotion.memory.pinned_host

.. autoclass:: localmotion.ssd.SSDPool
   :show-inheritance:

.. autofunction:: localmotion.ssd.ssd

.. autoclass:: localmotion.network.RemotePool
   :show-inheritance:

.. autofunction:: localmotion.network.remote
