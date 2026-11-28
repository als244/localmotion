Training
========

Submit training operations and read their results.

.. autoclass:: localmotion_client.TrainingClient
   :members: step, forward_backward, optim_step, forward, discard_gradients,
      save_checkpoint, load_checkpoint, export_weights, validate_batch,
      get_config, log_metrics, report, nsys, close

.. autoclass:: localmotion_client.creation.TrainingFuture

.. autoclass:: localmotion_client.results.OperationFuture

.. autoclass:: localmotion_client._async.CallFuture

.. autoclass:: localmotion_client.results.TrainingResult

.. autoclass:: localmotion_client.protocol.operations.OperationKey

.. autoclass:: localmotion_client.training.RequestQueries

.. autoclass:: localmotion_client.protocol.results.Failure
