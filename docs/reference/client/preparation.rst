Preparation
===========

Optional controls for how the service builds, profiles, and plans candidate
layouts before training begins.

Preparation settings
--------------------

Import `Preparation` from ``localmotion_client`` and the advanced tuning
records below from ``localmotion_client.preparation``.

.. autoclass:: localmotion_client.Preparation

.. autoclass:: localmotion_client.preparation.BuildCandidates

.. autoclass:: localmotion_client.preparation.Policy

.. autoclass:: localmotion_client.preparation.ProfilingConfig

.. autoclass:: localmotion_client.preparation.PlanningOptions

Handles and resolved state
--------------------------

`ServiceClient.prepare_training` and `ServiceClient.plan_training` return a
`RunFuture`.

.. autoclass:: localmotion_client.preparation.PreparationHandle

.. autoclass:: localmotion_client.protocol.preparation.ResolvedPreparation

.. autoclass:: localmotion_client.preparation.ResolvedTraining
