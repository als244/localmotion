Simulator
=========

Price a schedule without running it: `simulate` replays it through the
compiled simulator and returns a `SimulationResult` with every task's and
transfer's interval and the memory peaks.

.. autofunction:: localmotion.simulator.simulate

.. autoclass:: localmotion.simulator.SimulationConfig

.. autoclass:: localmotion.simulator.DeviceSimulationConfig

.. autoclass:: localmotion.simulator.SimulationAdmission

.. autoclass:: localmotion.simulator.SimulationResult

.. autoexception:: localmotion.simulator.SimulationInfeasibleError

.. autoclass:: localmotion.simulator.TaskInterval

.. autoclass:: localmotion.simulator.TransferInterval

.. autoclass:: localmotion.simulator.TransferDirection

.. autoclass:: localmotion.simulator.MemorySnapshot

.. autoclass:: localmotion.simulator.DeviceMemoryPeak

.. autoclass:: localmotion.simulator.CapacityViolation

.. autoclass:: localmotion.simulator.ActionPhysicalDelta

.. autoclass:: localmotion.simulator.TaskPhysicalDelta

.. autoclass:: localmotion.simulator.MemoryReuseDependency
