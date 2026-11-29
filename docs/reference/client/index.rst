Client API
==========

``localmotion_client`` is the lightweight package installed on any client
machine to train against a LocalMotion service. It depends only on Python 3.12+
and NumPy.

Most training scripts interact with four core surfaces:

.. list-table::
   :header-rows: 1
   :widths: 28 72

   * - Surface
     - Primary objects
   * - :doc:`service`
     - `~localmotion_client.ServiceClient`, `~localmotion_client.SSH`
   * - :doc:`settings`
     - `~localmotion_client.Model`, `~localmotion_client.LoRA`, `~localmotion_client.Objective`, `~localmotion_client.Optimizer`, `~localmotion_client.BatchConfig`, `~localmotion_client.Memory`
   * - :doc:`data`
     - `~localmotion_client.Datum`, `~localmotion_client.text.text_batch`
   * - :doc:`training`
     - `~localmotion_client.TrainingClient`, `~localmotion_client.results.TrainingResult`

Extension-author schemas (:doc:`extensions`) and protocol return records
(:doc:`records`) live under **Advanced & internals**.

.. toctree::
   :maxdepth: 1
   :caption: Core workflow

   service
   settings
   data
   training

.. toctree::
   :maxdepth: 1
   :caption: Scaling, plans and checkpoints

   parallelism
   preparation
   schedules
   checkpoints
   diagnostics
   errors
