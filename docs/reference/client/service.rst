Service connection
==================

Connect to a running LocalMotion service, inspect its hardware, create training
runs, and transfer stored artifacts.

Connection
----------

.. autoclass:: localmotion_client.ServiceClient

.. autoclass:: localmotion_client.SSH

Artifacts
---------

Accessed through `ServiceClient.artifacts` and returned artifact handles.

.. autoclass:: localmotion_client.artifacts.ArtifactTransfers

.. autoclass:: localmotion_client.artifacts.ArtifactHandle

.. autoclass:: localmotion_client.artifacts.ArtifactRef
