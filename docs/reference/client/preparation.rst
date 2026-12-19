Build, measure and plan settings
================================

Optional controls for how the service builds, measurements, and plans candidate
layouts before training begins.

Phase options
-------------

`~localmotion.build_training` accepts candidate microbatch sizes and policies.
`ServiceClient.measure_training` accepts GPU timing settings.
`~localmotion.plan_training` takes the execution budgets and CPU search options.
The combined training client accepts the corresponding phase keywords.

.. autoclass:: localmotion_client.BuildCandidates

.. autoclass:: localmotion_client.BuildCase

.. autoclass:: localmotion_client.preparation.BuildOptions

.. autoclass:: localmotion_client.preparation.Policy

.. autoclass:: localmotion_client.preparation.MeasurementConfig

.. autoclass:: localmotion_client.preparation.PlanningOptions

.. autoclass:: localmotion_client.PlanCandidates

.. autoclass:: localmotion_client.PlanCase

.. autoclass:: localmotion_client.TransferRates

.. autoclass:: localmotion_client.OverlapRates

Handles and resolved state
--------------------------

`ServiceClient.prepare_training` and `ServiceClient.plan_training` return a
`RunFuture`.

.. autoclass:: localmotion_client.preparation.PreparationHandle

.. autoclass:: localmotion_client.protocol.preparation.ResolvedPreparation

.. autoclass:: localmotion_client.preparation.ResolvedTraining
