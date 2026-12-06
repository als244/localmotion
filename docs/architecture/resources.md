# Provider resources

Some custom operators share buffers or backend handles that cannot be saved as
model tensors. Builders accept an optional `resources` mapping for these objects.
It is generic: lookup tables, communication buffers and other provider-owned
resources use the same description. Ordinary models do not need this argument.

```python
from localmotion import Resource, build_step

program = build_step(
    model, optimizer=optimizer, objective=objective,
    example_args=(features,), parallelism=parallelism,
    resources={
        "exchange_buffer": Resource(
            factory="my_backend.resources:initialize",
            options={"capacity": 4096},
            groups={"exchange": parallelism.group("exchange")},
        ),
    },
)
```

Repeated layers can use one named runtime when their calls use the same group,
operator configuration and scratch geometry. Each call must supply its own
weights and carry its saved activations through to backward. The supplied
expert-parallel workloads bind their layers this way, which lets equivalent
stages reuse a compiled executable. Give a layer its own handle when the
provider retains layer-specific state between calls.

`groups` is optional. Its keys are provider argument names, and its values are
typed references from the central parallelism specification. `options` contains
finite JSON values. The factory is an importable function, not a closure or a
live object. Operators refer to stable resource names instead of process-local
handles. Parameter values remain model state, initialized separately by Executor.

The factory has this interface:

```python
def initialize(*, name, device, groups, options):
    # groups contains resolved ProcessGroups; options is ordinary Python data.
    return BackendResource(name, device, groups, options)  # exposes close()
```

The provider owns its internal implementation and must clean up partial factory
failures. Its operator completion on the calling stream must cover private-stream
work and buffer use. LocalMotion does not schedule those private streams. Backend
setup must reproduce the saved task implementation without choosing new kernels.

Build, measurement and execution each recreate resources for their own lifetime.
Build records the factory source digest alongside its descriptions. Measurement
checks this digest before measurement. An executing Plan calls the installed
factory with the saved options and groups and admits the resulting allocations
against the measured budget. Setup uses ordinary allocations
during build/measurement and precedes memory admission in Executor. Measurement counts
retained PyTorch-visible resource allocations as fixed device memory. Allocations
outside PyTorch require the same external-headroom allowance as other libraries.

Resource groups require caller-owned distributed rendezvous and a complete
`rank_map` when ranks are reassigned. Pass that mapping to the builder and
`measure_computation`, as well as Executor. Model tasks that communicate must run
on all participants during finalization/measurement; ordinary DP compute still
needs only one representative GPU. Measurement coordinates iteration counts,
requires symmetric allocation contracts, and retains maximum measured costs.
Communication inside a model task is already included in that task's duration.
No transfer or communication task lists those collectives, so workers meet on
every invocation of a Plan whose resources hold groups, even an admitted
evaluation Plan that would otherwise run on each worker by itself.

Plans contain descriptions and source identities, never live groups or handles.
Archive loading, planning and reporting do not import or initialize the provider.
Identically named resources are shared by admitted training/evaluation Plans;
conflicting descriptions or source identities are rejected. Resources close in
reverse initialization order before their process groups are destroyed.

---

Previous: [The optimizer](optimizer.md) ·
[Architecture index](README.md) ·
Next: [The planning problem](planning-problem.md)
