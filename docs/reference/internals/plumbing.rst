Engine and service plumbing
===========================

Supporting records and low-level streaming helpers referenced by the Engine and
Service APIs. Ordinary callers using the top-level phase APIs or `Server`
rarely construct or invoke these directly.

Build and measurement records
-----------------------------

.. autoclass:: localmotion.artifacts.TaskDefinition

.. autoclass:: localmotion.task.measurement_options.TimingWindow

.. autoclass:: localmotion.measurement.cache.CachedTask

Offline planning records
------------------------

.. autoclass:: localmotion.offline.PlanningRequest

.. autoclass:: localmotion.offline.TemplateUse

Checkpoint and weight streaming helpers
---------------------------------------

.. autofunction:: localmotion.checkpoint.write_checkpoint

.. autofunction:: localmotion.checkpoint.checkpoint_size

.. autofunction:: localmotion.checkpoint.write_weights

.. autofunction:: localmotion.checkpoint.weights_size

Service limits and worker records
---------------------------------

.. autoclass:: localmotion.server.LocalCreationLimits

.. autoclass:: localmotion.server.CollectorLimits

.. autoclass:: localmotion.server.WorkerHost

.. autoclass:: localmotion.server.WorkerStartup

.. autoclass:: localmotion.server.WorkerScope
