Internals
=========

Framework-neutral core subsystems and supporting plumbing that the engine is
built on. Contributors and research tools use these directly; ordinary training
through ``localmotion_client`` or the top-level ``localmotion`` phase API does
not require them.

.. list-table::
   :header-rows: 1
   :widths: 26 74

   * - Subsystem
     - Responsibility
   * - :doc:`ir`
     - Framework-neutral program, schedule, execution-plan, and indexed IR records.
   * - :doc:`steps-and-tasks`
     - Microbatch orderings, task storage contracts, allocation envelopes, and measurements.
   * - :doc:`store`
     - Content-addressed build and planning artifact stores and store modes.
   * - :doc:`memory-search`
     - ``PressureFit`` residency/schedule search, physical layout admission, and search diagnostics.
   * - :doc:`simulator`
     - Event-based timeline and memory simulator used during planning.
   * - :doc:`runtime`
     - Python bindings to the C runtime, pools, routes, admission replay, and telemetry.
   * - :doc:`plumbing`
     - Supporting engine/service records and low-level checkpoint streaming helpers.

.. toctree::
   :maxdepth: 1

   ir
   steps-and-tasks
   store
   memory-search
   simulator
   runtime
   plumbing
