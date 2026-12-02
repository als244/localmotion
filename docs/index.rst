LocalMotion
===========

**High-throughput large model, long-context training under strict memory budgets.**

LocalMotion compiles PyTorch training steps, profiles compute, memory, and
communication costs, and solves for a verified execution plan that jointly
optimizes **microbatch sizing, parallelism, recomputation, task ordering,
and asynchronous collective communication and hierarchical data movement**.

LocalMotion Pipeline
--------------------

Build, Profile, Plan and Execute work with a custom PyTorch model or one from the catalog.

- **Build.** Compile a training step for candidate input shapes and parallelism layouts. Save Programs for all ranks in ``build.lm``.
- **Profile.** Measure candidates from ``build.lm`` on training GPUs. Save compute, memory and communication costs alongside finalized Programs in ``profile.lm``.
- **Plan.** Use those measurements to find a verified schedule within each worker’s GPU and spill budgets. CPU planning writes ``plans.lm`` and an optional ``plans.html`` report.
- **Execute.** Load ``plans.lm``, initialize or restore model weights and submit training batches. Each update returns its loss. A traced update also produces a measured timeline.

:doc:`Install LocalMotion <install>` and follow a complete run in
:doc:`Qwen3-30B-A3B pretraining <examples/qwen-pretraining>`.
For each phase's inputs, outputs and Python API, see the
:doc:`pipeline overview <python/phases>`.

To have LocalMotion coordinate these phases and manage training workers for you,
use the :doc:`training client <python/client-quickstart>`.

.. toctree::
   :hidden:
   :caption: Getting started

   install
   python/data
   examples/qwen-pretraining

.. toctree::
   :hidden:
   :maxdepth: 1
   :caption: LocalMotion Pipeline

   Overview <python/phases>
   Build <reference/engine/build>
   Profile <reference/engine/profiling>
   Plan <reference/engine/planning>
   Execute <reference/engine/execution>

.. toctree::
   :hidden:
   :maxdepth: 1
   :caption: Training client

   Quickstart <python/client-quickstart>
   Client workflow <python/client>
   python/advanced/deployment
   python/advanced/writing-extensions
   python/catalog
   examples/client-training

.. toctree::
   :hidden:
   :maxdepth: 2
   :caption: API reference

   reference/engine/index
   reference/client/index

.. toctree::
   :hidden:
   :maxdepth: 2
   :caption: Advanced & Internals

   python/advanced/build/index
   python/advanced/planning
   Extension API <reference/client/extensions>
   PyTorch frontend <reference/engine/frontend>
   Client records <reference/client/records>
   reference/internals/index
