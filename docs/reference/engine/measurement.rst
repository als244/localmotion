Measure
========

Measure what a `Program` costs on target hardware—task timings and allocations,
host/collective transfers, compute-transfer overlap, and spill-pool overhead—
then attach those measurements on CPU to create a `MeasuredProgram`.

Task measurement
----------------

.. autofunction:: localmotion.measure_computation

.. autoclass:: localmotion.Measurements
   :show-inheritance:

.. autofunction:: localmotion.apply_measurements

.. autoclass:: localmotion.MeasuredProgram
   :show-inheritance:

.. autoclass:: localmotion.MeasurementOptions

.. autoclass:: localmotion.TaskMeasurement

.. autoclass:: localmotion.TaskMeasurementCache

Communication and overlap
-------------------------

.. autofunction:: localmotion.measure_communication

.. autoclass:: localmotion.CommunicationInfo
   :show-inheritance:

.. autofunction:: localmotion.measure_overlap

.. autoclass:: localmotion.OverlapMeasurementCache

Spill-pool memory calibration
-----------------------------

.. autofunction:: localmotion.measure_pool_memory

.. autoclass:: localmotion.PoolMemoryMeasurement
   :show-inheritance:

.. autoexception:: localmotion.measurement.pool_memory.PoolMemoryMeasurementError
