Checkpoints and weights
=======================

Use a checkpoint to resume training with the same optimizer and update
count. Use a weights export to start fresh or convert the weights with
`localmotion.export_huggingface`. The :doc:`advanced client guide
</python/advanced/service-client>` covers transferring saved state between
services and previewing how much storage a deletion would reclaim.

.. autoclass:: localmotion_client.checkpoints.CheckpointHandle

.. autoclass:: localmotion_client.weights.WeightsHandle

.. autoclass:: localmotion_client.generations.GenerationHandle
