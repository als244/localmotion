LocalMotion
===========

**High-throughput model training under strict, tight memory budgets.**

LocalMotion compiles PyTorch training steps, profiles their actual compute and
memory costs on hardware, and solves for a verified execution plan that jointly
optimizes **microbatch sizing, task ordering, recomputation, parallelism,
collective communication, and asynchronous GPU ↔ spill data movement**.

Core objects at a glance
------------------------

Most users train through the lightweight **Client** (``localmotion_client``),
which connects to a coordinating **Service** (`~localmotion.server.Server`)
locally, over SSH, or over HTTPS. On a single machine the service drives local
GPUs directly; across multiple (including heterogeneous) machines, a
`~localmotion.server.NodeDaemon` on each compute node registers outbound with
the service while workers run direct GPU collectives. Advanced users and
researchers can also call the **Engine** phase APIs directly with
``import localmotion``.

Service client (``localmotion_client``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``ServiceClient`` → ``create_training_client(...)`` → ``TrainingClient`` → ``.step(...)`` → ``TrainingResult``

.. list-table::
   :header-rows: 1
   :widths: 24 76

   * - Object
     - Role
   * - `~localmotion_client.ServiceClient`
     - Connects to a running service (loopback, `~localmotion_client.SSH`, or HTTPS), prepares runs, and manages artifacts.
   * - `~localmotion_client.TrainingClient`
     - Runs updates (``step``, ``forward_backward``, ``optim_step``), evaluation (``forward``), reports, and checkpoints.
   * - `~localmotion_client.Model`, `~localmotion_client.Objective`, `~localmotion_client.Optimizer`, `~localmotion_client.BatchConfig`, `~localmotion_client.Memory`
     - Declarative run settings passed once at setup.
   * - `~localmotion_client.parallelism.data_parallel`, `~localmotion_client.parallelism.expert_parallel`, `~localmotion_client.WorkerSettings`
     - Distributed parallelism and optional per-worker placement, memory, and batch shares.
   * - `~localmotion_client.Datum`, `~localmotion_client.text.text_batch`
     - Global training batches constructed on the client (NumPy only).
   * - `~localmotion_client.results.TrainingResult`
     - Returned loss, metrics, timings, and optional traced runtime reports (``runtime.html``).

Direct engine (``localmotion``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``build_step`` → ``Program`` → ``measure_program`` → ``ProfiledProgram`` → ``plan_program`` → ``Plan`` → ``Executor`` → ``ExecutionResult``

.. list-table::
   :header-rows: 1
   :widths: 24 76

   * - Object
     - Role
   * - `~localmotion.Program`
     - Captured computation graph, tasks, and save/recompute alternatives (from `~localmotion.build_step`, `~localmotion.build_forward_backward`, or `~localmotion.build_forward`; split-update programs are derived on CPU with `~localmotion.backward_program` and `~localmotion.optimizer_program`).
   * - `~localmotion.Profiles`, `~localmotion.ProfiledProgram`
     - Measured per-task timings and memory evidence attached to a Program (`~localmotion.measure_program` → `~localmotion.apply_profiles`).
   * - `~localmotion.CommunicationInfo`
     - Measured or estimated host-copy and collective transfer costs (`~localmotion.measure_communication`).
   * - `~localmotion.Plan`
     - Verified schedule, residency choices, and physical memory layout within `~localmotion.MemoryBudgets` (`~localmotion.plan_program` / `~localmotion.sweep_programs`).
   * - `~localmotion.Executor`, `~localmotion.ExecutionResult`
     - Executes a saved ``.lm`` Plan in a fresh GPU worker process with bounded execution and spill pools, returning losses, outputs, and optional diagnostics.

.. toctree::
   :maxdepth: 2
   :caption: Getting started

   install
   examples/client-training

.. toctree::
   :maxdepth: 2
   :caption: User guides

   python/client
   python/catalog
   python/phases

.. toctree::
   :maxdepth: 2
   :caption: API reference

   reference/client/index
   reference/engine/index

.. toctree::
   :maxdepth: 2
   :caption: Advanced & internals

   reference/client/extensions
   reference/engine/frontend
   reference/client/records
   reference/internals/index
