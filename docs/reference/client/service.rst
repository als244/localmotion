Service connection
==================

Connect to a running LocalMotion service, create training runs, inspect
hardware, and transfer stored artifacts.

Connection
----------

.. list-table::
   :header-rows: 1
   :widths: 36 64

   * - Method
     - Role
   * - `ServiceClient.create_training_client`
     - Prepare a run (or load saved Plans/checkpoint) and return a ready `TrainingClient`.
   * - `ServiceClient.close`
     - Close the client connection and any managed SSH tunnel (leaves server runs active).
   * - `ServiceClient.list_hardware`, `ServiceClient.describe_training`
     - Inspect server devices or preview resolved settings before preparing.
   * - `ServiceClient.parameter_summary`
     - Inspect a workload on the service's CPU and return its trainable and frozen parameter inventory.
   * - `ServiceClient.measure_training`
     - Measure a saved build on its target GPUs and save the measurements for CPU planning.
   * - `ServiceClient.prepare_training`, `ServiceClient.plan_training`
     - Run measurement or planning jobs without starting training workers.
   * - `ServiceClient.get_training_client`, `ServiceClient.get_plans`, `ServiceClient.get_metrics`
     - Reattach to an existing run or inspect saved Plans and metrics by ``run_id``.

.. autoclass:: localmotion_client.ServiceClient

.. autoclass:: localmotion_client.SSH

Artifacts
---------

Accessed through `ServiceClient.artifacts` and returned artifact handles.

.. autoclass:: localmotion_client.artifacts.ArtifactTransfers

.. autoclass:: localmotion_client.artifacts.ArtifactHandle

.. autoclass:: localmotion_client.artifacts.ArtifactRef
