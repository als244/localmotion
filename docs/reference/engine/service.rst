Service
=======

Run the training service that `localmotion_client.ServiceClient` connects to.
A `Server` coordinates one local `Allocation` directly or one or more remote
compute nodes via registered `NodeDaemon` instances; `ServerLimits` bounds
memory, storage, and concurrency across its runs and workers. (Low-level worker
and collector limit records are documented under :doc:`../internals/plumbing`.)

Server and deployment
---------------------

.. autofunction:: localmotion.local_client

.. autofunction:: localmotion.export_huggingface

.. autoclass:: localmotion.server.Server

.. autoclass:: localmotion.server.NodeDaemon

.. autoclass:: localmotion.server.Allocation

.. autoclass:: localmotion.server.ServerLimits

Authentication
--------------

.. autoclass:: localmotion.server.BearerTokens

.. autoclass:: localmotion.server.NodeTokens

.. autoclass:: localmotion.server.NodeAccess
