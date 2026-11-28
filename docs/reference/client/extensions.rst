Writing extensions
==================

An extension package adds components to the catalog: models, objectives and
optimizers the service builds by name. These are the records a component
declares about itself: its inputs, per-call controls, outputs, loss
participation and source. Import them from ``localmotion_client.extensions``.

.. autoclass:: localmotion_client.extensions.InputSchema

.. autoclass:: localmotion_client.extensions.TensorField

.. autoclass:: localmotion_client.extensions.Capacity

.. autoclass:: localmotion_client.extensions.ControlSchema

.. autoclass:: localmotion_client.extensions.ScalarControl

.. autoclass:: localmotion_client.extensions.OutputSet

.. autoclass:: localmotion_client.extensions.TensorOutput

.. autoclass:: localmotion_client.extensions.Participation

.. autoclass:: localmotion_client.extensions.ComponentSource
