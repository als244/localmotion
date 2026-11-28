Build
=====

Capture a model and representative calls as a `Program`. A builder
partitions the model's computation into checkpoint stages, lowers each to
tasks and finalizes their code on a representative device: `build_step`
captures a complete training update, `build_forward_backward` the objective
and backward without an optimizer, and `build_forward` one forward call.

.. autofunction:: localmotion.build_step

.. autofunction:: localmotion.build_forward_backward

.. autofunction:: localmotion.build_forward

.. autoclass:: localmotion.Program
   :show-inheritance:

.. autoclass:: localmotion.artifacts.TaskDefinition

.. autoclass:: localmotion.artifacts.archive.Artifact

.. autoclass:: localmotion.OperatorPreparation

.. autoclass:: localmotion.Resource
