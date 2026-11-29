Engine API
==========

``localmotion`` compiles, profiles, plans, and executes PyTorch workloads
within bounded device and spill memory budgets, and runs the training service
that clients connect to.

Each phase returns a self-contained ``.lmp`` artifact (`Artifact.save`,
`Artifact.load`) passed to the next phase:

.. list-table::
   :header-rows: 1
   :widths: 14 34 26 26

   * - Phase
     - Entry points
     - Output
     - Environment
   * - :doc:`build`
     - `build_step`, `build_forward_backward`, `build_forward`
     - `Program`
     - Representative GPU
   * - :doc:`profiling`
     - `measure_program`, `apply_profiles`, `measure_communication`, `measure_overlap`, `measure_pool_memory`
     - `Profiles`, `ProfiledProgram`, `CommunicationInfo`, `PoolMemoryProfile`
     - GPU (applying profiles is CPU-only)
   * - :doc:`planning`
     - `~localmotion.plan_program`, `sweep_programs`
     - `Plan`, `SweepResult`
     - CPU-only (no PyTorch)
   * - :doc:`execution`
     - `Executor`, `~localmotion.save_checkpoint`, `~localmotion.load_checkpoint`
     - `~localmotion.TrainingResult`
     - Fresh GPU worker process

The framework-neutral IR, memory search, simulator, and C runtime bindings
shared across phases live under :doc:`../internals/index`.

.. toctree::
   :maxdepth: 1
   :caption: Core phases

   build
   profiling
   planning
   execution

.. toctree::
   :maxdepth: 1
   :caption: Service, parallelism and frontend

   service
   parallelism
   frontend
   diagnostics
