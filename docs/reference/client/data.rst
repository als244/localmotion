Batches
=======

Build, inspect and validate global training batches on the client. See :doc:`/python/data` for schemas, examples, packing and worker input placement.

Batch records and text helpers
------------------------------

.. autoclass:: localmotion_client.Datum

.. autofunction:: localmotion_client.text.text_batch

.. autofunction:: localmotion_client.text.text_datum

Prepared images and text
------------------------

.. autofunction:: localmotion_client.vision.image_text_batch

.. autofunction:: localmotion_client.vision.image_text_build_candidates

Candidate sizing and live display
---------------------------------

.. autofunction:: localmotion_client.text.text_build_candidates

.. autofunction:: localmotion_client.text.text_batch_statistics

.. autoclass:: localmotion_client.display.CommandTable
