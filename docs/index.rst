LocalMotion
===========

**Powers high-throughput large model, long-context training under strict memory budgets**

.. image:: assets/resource-tradeoffs.svg
   :alt: Workload and hardware shape training choices that trade compute, memory, and communication against one another.

LocalMotion compiles PyTorch training steps, measures compute, memory, and
communication costs, and solves for a verified execution plan that jointly
optimizes **microbatch sizing, parallelism, recomputation, task ordering,
and asynchronous collective communication and hierarchical data movement**.

LocalMotion Pipeline
--------------------

Build, Measure, Plan and Execute work with a custom PyTorch model or one from the catalog.

- **Build.** Compile a training step for candidate input shapes and parallelism layouts. Save Programs for all ranks in ``builds.lm``.
- **Measure.** Run candidates from ``builds.lm`` on the target GPUs. Save compute, memory and communication costs alongside finalized Programs in ``measurements.lm``.
- **Plan.** Use those measurements to find a verified schedule within each worker’s GPU and spill budgets. CPU planning writes ``plans.lm`` and an optional ``plans.html`` report.
- **Execute.** Load ``plans.lm``, initialize or restore model weights and submit training batches. Each update returns its loss. A traced update also produces a measured timeline.

:doc:`Build, measure, plan, execute <python/build-measure-plan-execute>` shows
the four Python calls. For the runnable scripts and data setup, follow the
:doc:`Qwen3-30B-A3B pretraining walkthrough <examples/qwen-pretraining>`.

To have LocalMotion coordinate these phases and manage training workers for you,
use the :doc:`training client <python/client>`.

.. toctree::
   :hidden:
   :caption: Getting started

   install
   python/build-measure-plan-execute
   examples/qwen-pretraining

.. toctree::
   :hidden:
   :maxdepth: 1
   :caption: LocalMotion Pipeline

   Overview <python/phases>
   Build <reference/engine/build>
   Measure <reference/engine/measurement>
   Plan <reference/engine/planning>
   Execute <reference/engine/execution>

.. toctree::
   :hidden:
   :maxdepth: 1
   :caption: Training client

   python/client
   python/catalog
   python/data
   examples/client-training
   examples/qwen4-multimodal
   python/advanced/deployment
   python/advanced/writing-extensions

.. toctree::
   :hidden:
   :maxdepth: 2
   :caption: API reference

   reference/engine/index
   reference/client/index

.. toctree::
   :hidden:
   :maxdepth: 3
   :caption: Advanced & Internals

   python/advanced/phase-guide
   Extension API <reference/client/extensions>
   PyTorch frontend <reference/engine/frontend>
   Client records <reference/client/records>
   reference/internals/index
