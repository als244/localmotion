Training settings
=================

Declare a workload once to use it across the build and measurement allocations.
The same settings can create a training run through the client.

Core run settings
-----------------

Build describes the model, objective, optimizer and physical microbatches.
Plan sets the global batch and per-worker memory budgets. A combined training
client call can supply all of these settings together.

.. autoclass:: localmotion_client.TrainingSetup
   :exclude-members: to_dict, from_dict

.. autoclass:: localmotion_client.Model

.. autoclass:: localmotion_client.Weights

.. autoclass:: localmotion_client.LoRA

.. autoclass:: localmotion_client.Objective

.. autoclass:: localmotion_client.Optimizer

.. autoclass:: localmotion_client.BatchConfig

.. autoclass:: localmotion_client.Memory

Execution and resource controls
-------------------------------

Optional controls for prepared operations, runtime envelopes, and target
hardware selection.

.. autoclass:: localmotion_client.Operation

.. autoclass:: localmotion_client.Execution

.. autoclass:: localmotion_client.Resources

.. autoclass:: localmotion_client.WorkerSettings
