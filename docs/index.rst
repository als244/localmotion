LocalMotion
===========

.. include:: ../README.md
   :start-after: # LocalMotion
   :end-before: ## Throughput vs. GPU memory

:doc:`Install LocalMotion <install>` · :doc:`Quickstart <quickstart>` · :doc:`Benchmarked workloads <benchmarks>`

.. _throughput-vs-gpu-memory:

Throughput vs. GPU memory
-------------------------

.. include:: ../README.md
   :start-after: ## Throughput vs. GPU memory
   :end-before: [![

.. image:: assets/frontier-qwen3-30b-8xh100.svg
   :alt: Qwen3-30B-A3B pretraining throughput per GPU versus peak GPU memory on eight H100s
   :width: 100%

`Memory sweep <reports/qwen3-30b-8xh100-20gib/memory.html>`__ · `20 GiB plan <reports/qwen3-30b-8xh100-20gib/plans.html>`__ · `20 GiB runtime trace (update 7) <reports/qwen3-30b-8xh100-20gib/runtime.html>`__

The single-GPU plots compare Qwen3.5-9B full fine-tuning and Qwen3.5-35B-A3B LoRA.

.. container:: frontier-grid

   .. container::

      **H100**

      .. image:: assets/frontier-qwen35-9b-h100.svg
         :alt: Qwen3.5-9B full fine-tuning on one H100
         :width: 100%

      .. image:: assets/frontier-qwen35-35b-h100.svg
         :alt: Qwen3.5-35B-A3B LoRA on one H100
         :width: 100%

   .. container::

      **RTX 5090**

      .. image:: assets/frontier-qwen35-9b-rtx5090.svg
         :alt: Qwen3.5-9B full fine-tuning on one RTX 5090
         :width: 100%

      .. image:: assets/frontier-qwen35-35b-rtx5090.svg
         :alt: Qwen3.5-35B-A3B LoRA on one RTX 5090
         :width: 100%

:doc:`Benchmarked workloads <benchmarks>` · :doc:`Run your own sweep <python/advanced/offline-sweeps>`

How LocalMotion works
---------------------

.. include:: ../README.md
   :start-after: ## How LocalMotion works
   :end-before: ![

.. image:: assets/resource-tradeoffs.svg
   :alt: Workload and hardware constraints guide how LocalMotion schedules computation, memory use and communication.
   :width: 100%

LocalMotion Pipeline
--------------------

- **Build.** Compile a training step for candidate input shapes and parallelism layouts. Save Programs for all ranks in ``builds.lm``.
- **Measure.** Run candidates from ``builds.lm`` on the target GPUs. Save compute, memory and communication costs alongside finalized Programs in ``measurements.lm``.
- **Plan.** Use those measurements to find a verified schedule within each worker’s GPU and spill budgets. CPU planning writes ``plans.lm`` and an optional ``plans.html`` report.
- **Execute.** Load ``plans.lm``, initialize or restore model weights and submit training batches. Each update returns its loss. A traced update also produces a measured timeline.

:doc:`Build, measure, plan, execute <python/build-measure-plan-execute>` shows
the four Python calls. For the runnable scripts and data setup, follow the
:doc:`Qwen3-30B-A3B pretraining walkthrough <examples/qwen-pretraining>`.

To have LocalMotion coordinate these phases and manage training workers for you,
use the :doc:`training client <python/client>`.

Models
------

.. include:: ../README.md
   :start-after: ## Models
   :end-before: [Supported models and checkpoints]

:doc:`Supported models and checkpoints <python/catalog>` · :doc:`Custom model guide <python/advanced/writing-extensions>`

.. toctree::
   :hidden:
   :caption: Getting started

   install
   quickstart
   python/build-measure-plan-execute
   examples/qwen-pretraining
   benchmarks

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
   :maxdepth: 4
   :caption: Advanced & Internals

   python/advanced/phase-guide
   Extension API <reference/client/extensions>
   PyTorch frontend <reference/engine/frontend>
   Client records <reference/client/records>
   reference/internals/index
