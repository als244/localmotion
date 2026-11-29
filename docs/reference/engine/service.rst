Service
=======

Run the training service that `localmotion_client.ServiceClient` connects to.
A `Server` serves one `Allocation`; `ServerLimits` bounds memory, storage, and
concurrency across its runs and workers. (Low-level worker and collector limit
records are documented under :doc:`../internals/plumbing`.)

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
