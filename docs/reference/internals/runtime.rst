Runtime
=======

The runtime a Plan executes on. A process opens one
`~localmotion.runtime.Runtime`, through a framework's `RuntimeFrontend`,
before the framework makes any device allocation; `Executor` opens it in each
worker. It holds the pools ``localmotion.memory`` configures, one `DevicePool`
and one or more spill pools, and the directed routes between them
(`TransferRoute`). The occupancy, timing and admission-replay functions here
serve tooling.

.. autoclass:: localmotion.runtime.Runtime

.. autoclass:: localmotion.runtime.core.PlanState

.. autoclass:: localmotion.runtime.MemoryPool

.. autoclass:: localmotion.runtime.RuntimeRoute

.. autoclass:: localmotion.runtime.TransferCapabilities

.. autoclass:: localmotion.runtime.TransferProfile

.. autoclass:: localmotion.memory.DevicePool

.. autofunction:: localmotion.memory.device

.. autoclass:: localmotion.memory.TransferRoute

.. autofunction:: localmotion.memory.transfer_route

.. autodata:: localmotion.memory.MemoryPoolConfig

.. autoclass:: localmotion.runtime.abi.statistics.MemoryPoolStatistics

.. autoclass:: localmotion.runtime.occupancy.PoolAllocation

.. autoclass:: localmotion.runtime.ObjectRef

.. autoclass:: localmotion.runtime.plan.tracing.TraceCapacities

.. autoclass:: localmotion.runtime.timing.Marker

.. autofunction:: localmotion.runtime.timing.nanoseconds_between

.. autofunction:: localmotion.runtime.timing.wait_for_stream

.. autofunction:: localmotion.runtime.run_admission_replay

.. autoclass:: localmotion.runtime.AdmissionReplayOperation

.. autoclass:: localmotion.runtime.AdmissionReplayOperationKind

.. autoclass:: localmotion.runtime.AdmissionReplayLeaseState

.. autoclass:: localmotion.runtime.AdmissionReplayDecision

.. autoclass:: localmotion.runtime.AdmissionReuseDependency

.. autoclass:: localmotion.runtime.AdmissionReplayResult

.. autoexception:: localmotion.runtime.admission_replay.PhysicalAdmissionError

.. autoexception:: localmotion.runtime.RuntimeConfigurationError

.. autoexception:: localmotion.runtime.RuntimeExecutionError

.. autoclass:: localmotion.runtime.RuntimeFailureDiagnostics
