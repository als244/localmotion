Parallelism
===========

Declare how a model's parameters, gradients, and optimizer state are owned
across ranks (`~localmotion_client.Parallelism`), and how each batch's inputs,
loss, and outputs divide among them (`InputPlacement`).

``Parallelism.to_dict`` and
``Parallelism.from_dict`` convert to
and from the plain dict form described in
:ref:`the parallelism declaration <parallelism-declaration>`. Gradients are
summed across replicas (never averaged), so each rank's objective returns its
share of the global loss.

The engine and service APIs use the same layout declaration. See the
:doc:`parallelism guide </python/advanced/build/parallelism>` to combine
data, expert and context parallelism and choose how to shard training state.

Parameter ownership
-------------------

The engine re-exports the declaration types from ``localmotion_client.parallelism``
under ``localmotion``.

.. py:data:: localmotion.Parallelism

   Re-export of `localmotion_client.Parallelism`.

.. py:data:: localmotion.Replicated

   Re-export of `localmotion_client.parallelism.Replicated`.

.. py:data:: localmotion.Sharded

   Re-export of `localmotion_client.parallelism.Sharded`.

.. py:data:: localmotion.ParameterStorage

   Re-export of `localmotion_client.parallelism.ParameterStorage`.

.. autoclass:: localmotion.GroupRef

Input and output placement
--------------------------

.. autoclass:: localmotion.parallelism.InputPlacement

.. autoclass:: localmotion.parallelism.InputFieldPlacement

.. autoclass:: localmotion.parallelism.OutputPlacement
