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

.. autoclass:: localmotion.server.BearerTokens

.. autoclass:: localmotion.server.NodeTokens

.. autoclass:: localmotion.server.NodeAccess

Limits and worker records
-------------------------

.. autoclass:: localmotion.server.LocalCreationLimits

.. autoclass:: localmotion.server.CollectorLimits

.. autoclass:: localmotion.server.WorkerHost

.. autoclass:: localmotion.server.WorkerStartup

.. autoclass:: localmotion.server.WorkerScope
