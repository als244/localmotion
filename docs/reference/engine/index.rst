Engine API
==========

The ``localmotion`` engine builds, measures, plans and executes PyTorch workloads
under device and spill memory budgets. It also runs the training service.

The phase functions below operate on individual Programs. The
:doc:`phase guide </python/phases>` also shows the distributed training
artifacts that carry all ranks between allocations.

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
   * - :doc:`measurement`
     - `measure_computation`, `apply_measurements`, `measure_communication`, `measure_overlap`, `measure_pool_memory`
     - `Measurements`, `MeasuredProgram`, `CommunicationInfo`, `PoolMemoryMeasurement`
     - GPU for measurement, CPU to apply results
   * - :doc:`planning`
     - `~localmotion.plan_program`, `sweep_programs`, `~localmotion.write_memory_report`
     - `Plan`, `SweepResult`, `MemoryReport`, `MemoryBatch`
     - CPU
   * - :doc:`execution`
     - `Executor`, `~localmotion.save_checkpoint`, `~localmotion.load_checkpoint`
     - `ExecutionResult`
     - Fresh GPU worker process

PyTorch capture policies (:doc:`frontend`) and framework-neutral core
subsystems (:doc:`../internals/index`) live under **Advanced & Internals**.

.. toctree::
   :maxdepth: 1
   :caption: Service, parallelism and diagnostics

   service
   parallelism
   diagnostics
