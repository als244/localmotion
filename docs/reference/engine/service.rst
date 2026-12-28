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

.. autoclass:: localmotion.server.Server

.. autoclass:: localmotion.server.NodeDaemon

.. autoclass:: localmotion.server.Allocation

.. autoclass:: localmotion.server.ServerLimits

Authentication
--------------

.. autoclass:: localmotion.server.BearerTokens

.. autoclass:: localmotion.server.NodeTokens

.. autoclass:: localmotion.server.NodeAccess

Hugging Face export
-------------------

First call `localmotion_client.TrainingClient.export_weights` to save the
weights on the service. Pass the returned handle or a downloaded
copy to the converter. See the :doc:`client workflow </python/client>` for
the full round trip.

.. autofunction:: localmotion.export_huggingface
