Execution and checkpoints
=========================

Run a verified `Plan` in a fresh worker process and save or load checkpoints.
An `Executor` installs the bounded device allocator for the life of the
process; after `Executor.close` or a failure, start a new process. The spill
pool must match the one measured during measurement.

Executor and results
--------------------

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - Method
     - Role
   * - `Executor.initialize`
     - Populate initial model/optimizer state through bounded CPU views.
   * - `Executor.run`
     - Execute one scheduled step and return a handle to `ExecutionResult` (or forward outputs).
   * - `Executor.close`
     - Synchronize and release execution and spill pools.
   * - `Executor.discard_gradients`, `Executor.synchronize`
     - Clear accumulated gradients or wait for active work to finish.
   * - `Executor.export_tensors`, `Executor.export_gradients`, `Executor.tensor_chunks`
     - Stream bounded parameter or gradient chunks to host memory.

.. autoclass:: localmotion.Executor

.. autoclass:: localmotion.ExecutionResult

.. autoclass:: localmotion.TensorChunk

Checkpoints
-----------

.. autofunction:: localmotion.save_checkpoint

.. autofunction:: localmotion.load_checkpoint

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
