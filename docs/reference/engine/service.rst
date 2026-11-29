Service
=======

Run the training service that `localmotion_client.ServiceClient` connects to.
A `Server` serves one `Allocation`; `ServerLimits` bounds memory, storage, and
concurrency across its runs and workers.

Server and deployment
---------------------

.. autoclass:: localmotion.server.Server

.. autoclass:: localmotion.server.Allocation

.. autoclass:: localmotion.server.ServerLimits

Authentication
--------------

.. autoclass:: localmotion.server.authentication.BearerTokens

.. autoclass:: localmotion.orchestration.nodes.authentication.NodeTokens

.. autoclass:: localmotion.orchestration.nodes.authentication.NodeAccess

Limits and worker records
-------------------------

.. autoclass:: localmotion.server.startup.configuration.LocalCreationLimits

.. autoclass:: localmotion.orchestration.capture.files.CollectorLimits

.. autoclass:: localmotion.training.worker.resources.WorkerHost

.. autoclass:: localmotion.training.worker.protocol.WorkerStartup

.. autoclass:: localmotion.training.worker.protocol.WorkerScope
