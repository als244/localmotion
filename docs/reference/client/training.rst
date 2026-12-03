Training
========

Submit training operations on a ready `TrainingClient` and read their results.

Training client
---------------

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - Operation
     - Purpose
   * - `TrainingClient.step`
     - Forward, backward, and one optimizer update.
   * - `TrainingClient.forward_backward`, `TrainingClient.optim_step`
     - Accumulate gradients across calls, then apply one update.
   * - `TrainingClient.forward`
     - Evaluate without updating weights or optimizer state.
   * - `TrainingClient.save_checkpoint`, `TrainingClient.export_weights`
     - Save resumable training state or export model weights.
   * - `TrainingClient.validate_batch`, `TrainingClient.close`
     - Check batch packing locally; release server workers when finished.

.. autoclass:: localmotion_client.TrainingClient
   :members: step, forward_backward, optim_step, forward, discard_gradients,
      save_checkpoint, load_checkpoint, export_weights, validate_batch,
      get_config, log_metrics, report, profiler_capture, close

Results
-------

.. autoclass:: localmotion_client.results.TrainingResult

.. autoclass:: localmotion_client.protocol.results.Failure

Futures and request queries
---------------------------

Every remote call returns a future; call ``.result()`` to wait for completion.

.. autoclass:: localmotion_client._async.RunFuture

.. autoclass:: localmotion_client.results.OperationFuture

.. autoclass:: localmotion_client._async.CallFuture

.. autoclass:: localmotion_client.protocol.operations.OperationKey

.. autoclass:: localmotion_client.training.RequestQueries
