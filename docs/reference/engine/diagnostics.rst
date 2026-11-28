Diagnostics and errors
======================

Reports of planned work, what a traced run measured, and the errors the
phases raise. A failure in a live runtime raises `RuntimeExecutionError`
instead.

.. autofunction:: localmotion.write_report

.. autoclass:: localmotion.diagnostics.StepDiagnostics

.. autoclass:: localmotion.diagnostics.StepTimingSummary

.. autoclass:: localmotion.diagnostics.Timelines

.. autoexception:: localmotion.errors.PlanningError
   :show-inheritance:

.. autoexception:: localmotion.errors.CaptureError
   :show-inheritance:

.. autoexception:: localmotion.errors.TaskPhaseError
   :show-inheritance:

.. autoexception:: localmotion.errors.CompilationError
   :show-inheritance:

.. autoexception:: localmotion.errors.ProfilingError
   :show-inheritance:

.. autoexception:: localmotion.errors.AdmissionError
   :show-inheritance:

.. autoexception:: localmotion.errors.PlanInfeasibleError
   :show-inheritance:

.. autoexception:: localmotion.errors.PlanSearchExhaustedError
   :show-inheritance:

.. autoexception:: localmotion.errors.ObjectiveError
   :show-inheritance:

.. autoexception:: localmotion.errors.InputGuardError
   :show-inheritance:
