Execution and checkpoints
=========================

Run a Plan, and save and load its state. An `Executor` opens the process's
one runtime, which installs the device allocator for the life of the process:
a process runs one Executor, and after `Executor.close` or a failed run the
next needs a new process. The spill pool it opens (`SpillPool` and its kinds)
must match the one the Plan's transfers were measured with.

.. autoclass:: localmotion.Executor

.. autoclass:: localmotion.TrainingResult

.. autoclass:: localmotion.TensorChunk

.. autofunction:: localmotion.save_checkpoint

.. autofunction:: localmotion.load_checkpoint

.. autofunction:: localmotion.checkpoint.write_checkpoint

.. autofunction:: localmotion.checkpoint.checkpoint_size

.. autofunction:: localmotion.checkpoint.write_weights

.. autofunction:: localmotion.checkpoint.weights_size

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
