Training settings
=================

Declare a workload once to use it across the build and profiling allocations.
The same settings can create a training run through the client.

Core run settings
-----------------

Every training run specifies its model, objective, optimizer, global batch
limits, and per-worker memory budgets.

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
