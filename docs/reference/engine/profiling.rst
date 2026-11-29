Profiling
=========

Measure what a `Program` costs on target hardware—task timings and allocations,
host/collective transfers, compute-transfer overlap, and spill-pool overhead—
then attach those measurements on CPU to create a `ProfiledProgram`.

Task profiling
--------------

.. autofunction:: localmotion.measure_program

.. autoclass:: localmotion.Profiles
   :show-inheritance:

.. autofunction:: localmotion.apply_profiles

.. autoclass:: localmotion.ProfiledProgram
   :show-inheritance:

.. autoclass:: localmotion.ProfilingOptions

.. autoclass:: localmotion.TaskProfile

.. autoclass:: localmotion.task.profiling.TimingWindow

.. autoclass:: localmotion.TaskProfileCache

.. autoclass:: localmotion.profiling.cache.CachedTask

Communication and overlap
-------------------------

.. autofunction:: localmotion.measure_communication

.. autoclass:: localmotion.CommunicationInfo
   :show-inheritance:

.. autofunction:: localmotion.measure_overlap

.. autoclass:: localmotion.OverlapProfileCache

Spill-pool memory calibration
-----------------------------

.. autofunction:: localmotion.measure_pool_memory

.. autoclass:: localmotion.PoolMemoryProfile
   :show-inheritance:

.. autoexception:: localmotion.profiling.pool_memory.PoolMemoryMeasurementError
