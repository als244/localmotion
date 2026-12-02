LocalMotion
===========

**High-throughput large model, long-context training under strict memory budgets.**

LocalMotion compiles PyTorch training steps, profiles compute, memory, and
communication costs, and solves for a verified execution plan that jointly
optimizes **microbatch sizing, parallelism, recomputation, task ordering,
and asynchronous collective communication and hierarchical data movement**.

Build, profile, plan, execute
-----------------------------

The same four phases apply to your own PyTorch model and to models in the
catalog. The :doc:`phase guide <python/phases>` shows how to work with a
single Program or save the artifacts for a distributed training run.

- **Build.** Capture the PyTorch model, loss and optimizer for the specified input shapes and parallelism. Save the compiled candidates for all ranks in ``build.lm``.
- **Profile.** Measure the candidates from ``build.lm`` on the target GPUs. Save the finalized programs, task timings, memory measurements and communication costs in ``profile.lm``.
- **Plan.** Use ``profile.lm`` and each worker’s GPU and spill budgets to solve for a verified schedule on CPU. Write the executable ``plans.lm`` and, on request, the predicted timeline in ``plans.html``.
- **Execute.** Load ``plans.lm``, initialize or restore the weights, and run updates on training batches. Each update returns its loss. A traced update also produces a measured timeline you can save as ``traces/runtime.html``.

The :doc:`Qwen3-30B-A3B example <examples/qwen-pretraining>`
walks through a single-GPU build, eight-GPU profiling, CPU planning and eight-GPU execution.

To have LocalMotion coordinate these phases and manage training workers for you,
use the :doc:`training client <python/client-quickstart>`.

.. toctree::
   :maxdepth: 2
   :caption: Getting started

   install
   python/phases
   python/data
   examples/qwen-pretraining

.. toctree::
   :maxdepth: 1
   :caption: The four phases

   Build <reference/engine/build>
   Profile <reference/engine/profiling>
   Plan <reference/engine/planning>
   Execute <reference/engine/execution>

.. toctree::
   :maxdepth: 2
   :caption: Advanced phase guides

   python/advanced/build/index
   python/advanced/planning

.. toctree::
   :maxdepth: 1
   :caption: Training with the client

   python/client-quickstart
   python/client
   python/advanced/deployment
   python/advanced/writing-extensions
   python/catalog
   examples/client-training

.. toctree::
   :maxdepth: 2
   :caption: API reference

   reference/engine/index
   reference/client/index

.. toctree::
   :maxdepth: 2
   :caption: Advanced & internals

   reference/client/extensions
   reference/engine/frontend
   reference/client/records
   reference/internals/index
