Batches
=======

Build, inspect and validate global training batches on the client. See :doc:`/python/data` for schemas, examples, packing and worker input placement.

Batch records and text helpers
------------------------------

.. autoclass:: localmotion_client.Datum

.. autofunction:: localmotion_client.text.pack_text_batches

.. autofunction:: localmotion_client.text.text_batch

.. autofunction:: localmotion_client.text.text_datum

Ordered messages
----------------

See :doc:`/examples/qwen4-multimodal` for a runnable 8K update and how to count image and video rows.

.. autofunction:: localmotion_client.messages.message_batch

.. autoclass:: localmotion_client.messages.Image
   :members: from_file
   :inherited-members:

.. autoclass:: localmotion_client.messages.Video
   :members: from_file
   :inherited-members:

.. autoclass:: localmotion_client.messages.Audio
   :members: from_file
   :inherited-members:

Prepared images, video and text
-------------------------------

.. autofunction:: localmotion_client.vision.image_text_batch

.. autofunction:: localmotion_client.vision.image_text_build_candidates

Candidate sizing and live display
---------------------------------

For :doc:`context parallelism </python/advanced/build/context-parallelism>`,
``microbatch_tokens`` counts rows across one complete context group.

.. autofunction:: localmotion_client.text.text_build_candidates

.. autofunction:: localmotion_client.text.text_batch_statistics

.. autoclass:: localmotion_client.display.CommandTable
