Service
=======

Run the training service that clients connect to with
`localmotion_client.ServiceClient`. A `Server` serves one `Allocation`;
`ServerLimits` bounds the memory, storage and concurrency of its runs and
workers.

.. autoclass:: localmotion.server.Server

.. autoclass:: localmotion.server.Allocation

.. autoclass:: localmotion.server.ServerLimits

.. autoclass:: localmotion.server.startup.configuration.LocalCreationLimits

.. autoclass:: localmotion.orchestration.capture.files.CollectorLimits

.. autoclass:: localmotion.training.worker.resources.WorkerHost

.. autoclass:: localmotion.training.worker.protocol.WorkerStartup

.. autoclass:: localmotion.training.worker.protocol.WorkerScope

.. autoclass:: localmotion.server.authentication.BearerTokens

.. autoclass:: localmotion.orchestration.nodes.authentication.NodeTokens

.. autoclass:: localmotion.orchestration.nodes.authentication.NodeAccess
