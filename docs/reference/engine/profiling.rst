Profiling
=========

Measure what a `Program` costs on the hardware it will run on:
`measure_program` its tasks' time and memory, `measure_communication` its
transfers and collectives, `measure_overlap` their contention with its tasks,
and `measure_pool_memory` a spill pool's device memory. Each result is saved
and passed to planning, which measures nothing; `apply_profiles` attaches the
task profiles, with any overlap profiles merged in, on the CPU.

.. autofunction:: localmotion.measure_program

.. autoclass:: localmotion.ProfilingOptions

.. autoclass:: localmotion.task.profiling.TimingWindow

.. autoclass:: localmotion.TaskProfileCache

.. autoclass:: localmotion.profiling.cache.CachedTask

.. autoclass:: localmotion.Profiles
   :show-inheritance:

.. autoclass:: localmotion.TaskProfile

.. autofunction:: localmotion.apply_profiles

.. autoclass:: localmotion.ProfiledProgram
   :show-inheritance:

.. autofunction:: localmotion.measure_communication

.. autoclass:: localmotion.CommunicationInfo
   :show-inheritance:

.. autofunction:: localmotion.measure_overlap

.. autoclass:: localmotion.OverlapProfileCache

.. autofunction:: localmotion.measure_pool_memory

.. autoclass:: localmotion.PoolMemoryProfile
   :show-inheritance:

.. autoexception:: localmotion.profiling.pool_memory.PoolMemoryMeasurementError
