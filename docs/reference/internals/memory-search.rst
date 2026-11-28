Memory search
=============

The search that places a program's objects within device and spill budgets.
It has two layers:

- `~localmotion.planning.memory_search.plan_program` answers a self-contained
  `LocalMotionPlanningProblem` with an `AnnotatedProgramPlan`, and keeps each
  answer in the plan store, keyed by the question.
- A `SearchAlgorithm`, which it runs, answers one program, its residency
  and a machine with a `ProgramPlanResult`, and stores nothing. The
  search is replaceable: a subclass passed in `SearchOptions` runs in place of
  the shipped `pressurefit`, and the toolkit functions below serve any search.

.. autofunction:: localmotion.planning.memory_search.plan_program

.. autoclass:: localmotion.planning.memory_search.program_inputs.LocalMotionPlanningProblem

.. autoclass:: localmotion.planning.memory_search.program_inputs.TransferBandwidths

.. autoclass:: localmotion.planning.memory_search.annotated_plan.AnnotatedProgramPlan

.. autoclass:: localmotion.planning.memory_search.SearchOptions

.. autoclass:: localmotion.planning.memory_search.GenericPlanningOptions

.. autoclass:: localmotion.planning.memory_search.SearchAlgorithm
   :special-members: __call__

.. autodata:: localmotion.planning.memory_search.algorithms.pressurefit.pressurefit
   :no-value:

.. autoclass:: localmotion.planning.memory_search.algorithms.pressurefit.PressureFit

.. autoclass:: localmotion.planning.memory_search.algorithms.pressurefit.PressureFitOptions

.. autoclass:: localmotion.planning.memory_search.OptionRecord

.. autoclass:: localmotion.planning.memory_search.ProgramPlanResult

.. autoclass:: localmotion.planning.memory_search.result.ResolutionPlan

.. autoclass:: localmotion.planning.memory_search.ResidentSlice

.. autoclass:: localmotion.planning.memory_search.AdmissionFacts

.. autoclass:: localmotion.planning.memory_search.TaskAdmissionSpec

.. autoclass:: localmotion.planning.memory_search.TaskAllocationStep

.. autoclass:: localmotion.planning.memory_search.TaskAllocationStepKind

.. autoclass:: localmotion.planning.memory_search.StorageHandoff

.. autoclass:: localmotion.planning.memory_search.admission.layout.FixedPhysicalLayout

.. autoclass:: localmotion.planning.memory_search.admission.layout.model.FixedLayoutPlacements

.. autoclass:: localmotion.planning.memory_search.admission.layout.FixedLayoutPlacement

.. autoclass:: localmotion.planning.memory_search.admission.layout.model.FixedLayoutReuses

.. autoclass:: localmotion.planning.memory_search.admission.layout.FixedLayoutReuse

.. autoclass:: localmotion.planning.memory_search.admission.layout.model.FixedLayoutTaskAllocations

.. autoclass:: localmotion.planning.memory_search.admission.layout.model.LeaseLifetime

.. autoexception:: localmotion.planning.memory_search.admission.layout.FixedLayoutInfeasibleError

.. autofunction:: localmotion.planning.memory_search.validate_search_inputs

.. autofunction:: localmotion.planning.memory_search.validate_schedule_feasibility

.. autofunction:: localmotion.planning.memory_search.answer_no_worse_than

.. autoclass:: localmotion.planning.memory_search.CostedAlternatives

.. autoclass:: localmotion.planning.memory_search.toolkit.resolution.CostedGroup

.. autoclass:: localmotion.planning.memory_search.toolkit.resolution.CostedOption

.. autodata:: localmotion.planning.memory_search.toolkit.resolution.Resolution

.. autofunction:: localmotion.planning.memory_search.resolutions

.. autodata:: localmotion.planning.memory_search.toolkit.resolution.DEFAULT_RESOLUTION_OPTIONS

.. autodata:: localmotion.planning.memory_search.toolkit.resolution.NAMED_RESOLUTION_OPTIONS

.. autofunction:: localmotion.planning.memory_search.named_resolution_options

.. autofunction:: localmotion.planning.memory_search.validate_resolution_options

.. autofunction:: localmotion.planning.memory_search.validate_tail_save_counts

.. autoclass:: localmotion.planning.memory_search.PlanningDiagnostics

.. autoclass:: localmotion.planning.memory_search.diagnostics.plan_summary.PlanSummary

.. autoclass:: localmotion.planning.memory_search.GraphPairOutcome

.. autoclass:: localmotion.planning.memory_search.ResolvedProgramDiagnostics

.. autoclass:: localmotion.planning.memory_search.CandidateDiagnostic

.. autoclass:: localmotion.planning.memory_search.diagnostics.resolved_programs.IncumbentDiagnostic

.. autoclass:: localmotion.planning.memory_search.TaskAlternativeChoiceDiagnostic

.. autoclass:: localmotion.planning.memory_search.PlanningRepairDiagnostics

.. autoclass:: localmotion.planning.memory_search.PlanningWorkDiagnostics

.. autoclass:: localmotion.planning.memory_search.PlanningSectionTiming

.. autoclass:: localmotion.planning.memory_search.ReductionStep
