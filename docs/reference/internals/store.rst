Artifact store
==============

Optional caches of captured graphs, measurements and planner results, each
entry keyed by the inputs that affect it. A run says what it may do with each
of the store's trees as a `StoreMode`, which `StorePolicy` turns into what it
may read and write.

.. autoclass:: localmotion.store.ArtifactStore

.. autoclass:: localmotion.store.StorePolicy

.. autotype:: localmotion.store.policy.StoreMode

.. autodata:: localmotion.store.policy.STORE_MODES

.. autodata:: localmotion.store.policy.CONTRIBUTE

.. autoclass:: localmotion.store.PlanningArtifact

.. autoclass:: localmotion.store.ArtifactRecorder

.. autofunction:: localmotion.store.digest_directory
