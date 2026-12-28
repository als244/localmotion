Diagnostics and errors
======================

Offline HTML reports of planned work, traced runtime measurements, and the
typed exceptions raised by build, measurement, planning, and admission phases.
(Live runtime failures raise `RuntimeExecutionError`.)

Native library checks
---------------------

.. autofunction:: localmotion.libraries.verify_libraries

Reports and traced steps
------------------------

.. autofunction:: localmotion.write_report

.. autoclass:: localmotion.diagnostics.StepDiagnostics

.. autoclass:: localmotion.diagnostics.StepTimingSummary

.. autoclass:: localmotion.diagnostics.Timelines

Phase errors
------------

.. autoexception:: localmotion.errors.PlanningError
   :show-inheritance:

.. autoexception:: localmotion.errors.CaptureError
   :show-inheritance:

.. autoexception:: localmotion.errors.TaskPhaseError
   :show-inheritance:

.. autoexception:: localmotion.errors.CompilationError
   :show-inheritance:

.. autoexception:: localmotion.errors.MeasurementError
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
