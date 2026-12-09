Build
=====

Capture a PyTorch model and representative calls into a portable `Program`.
Builders partition computation into checkpoint stages, lower each stage to
tasks with save/recompute alternatives, and finalize compiled task code on a
representative device.

For worked examples of ``partition=`` and ``chunking=``, see
:doc:`Stage partitioning <../../examples/custom-partitioning>` and
:doc:`Axis chunking <../../python/advanced/build/chunking>`.

Workload inspection
-------------------

Before choosing a layout or a microbatch, inspect the model on CPU. The remote
equivalent is `ServiceClient.parameter_summary`. Both return a
`ParameterSummary` with the full, unsharded parameter shapes.

.. autofunction:: localmotion.parameter_summary

Builders
--------

.. autofunction:: localmotion.build_step

.. autofunction:: localmotion.build_forward_backward

.. autofunction:: localmotion.build_forward

.. autofunction:: localmotion.build_training

.. py:function:: localmotion.prebuild_training

   Alias for `~localmotion.build_training`.

Pass the resulting ``builds.lm`` to `ServiceClient.measure_training` on the
measurement allocation. It contains the workload and every logical rank's Program.

Program and artifact base
-------------------------

.. autoclass:: localmotion.Program
   :show-inheritance:

.. autoclass:: localmotion.artifacts.archive.Artifact

Operator preparation and resources
----------------------------------

.. autoclass:: localmotion.OperatorPreparation

.. autoclass:: localmotion.Resource
