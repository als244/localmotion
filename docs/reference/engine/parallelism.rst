Parallelism
===========

Declare how a model's parameters, gradients, and optimizer state are owned
across ranks (`Parallelism`), and how each batch's inputs, loss, and outputs
divide among them (`InputPlacement`).

`Parallelism.to_dict <localmotion.Parallelism.to_dict>` and
`Parallelism.from_dict <localmotion.Parallelism.from_dict>` convert to and from
the plain client dict described in
:ref:`the parallelism declaration <parallelism-declaration>`. Gradients are
summed across replicas (never averaged), so each rank's objective returns its
share of the global loss.

Parameter ownership
-------------------

.. autoclass:: localmotion.Parallelism

.. autoclass:: localmotion.Replicated

.. autoclass:: localmotion.Sharded

.. autoclass:: localmotion.ParameterStorage

.. autoclass:: localmotion.GroupRef

Input and output placement
--------------------------

.. autoclass:: localmotion.parallelism.InputPlacement

.. autoclass:: localmotion.parallelism.InputFieldPlacement

.. autoclass:: localmotion.parallelism.OutputPlacement
