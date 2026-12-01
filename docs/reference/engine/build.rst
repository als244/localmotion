Build
=====

Capture a PyTorch model and representative calls into a portable `Program`.
Builders partition computation into checkpoint stages, lower each stage to
tasks with save/recompute alternatives, and finalize compiled task code on a
representative device.

Builders
--------

.. autofunction:: localmotion.build_step

.. autofunction:: localmotion.build_forward_backward

.. autofunction:: localmotion.build_forward

.. autofunction:: localmotion.prebuild_training

Pass the resulting ``build.lm`` to ``Server(prebuilt="build.lm")`` on the
profiling allocation. The build file contains the manifest and every logical
rank's Program.

Program and artifact base
-------------------------

.. autoclass:: localmotion.Program
   :show-inheritance:

.. autoclass:: localmotion.artifacts.archive.Artifact

Operator preparation and resources
----------------------------------

.. autoclass:: localmotion.OperatorPreparation

.. autoclass:: localmotion.Resource
