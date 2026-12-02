# Workloads

`localmotion-workloads` is the optional library of supplied model architectures,
checkpoint readers, input adapters and training components. Custom packages use
the same public extension API and do not need this library.

Start with the [training client](../../../../docs/python/client.md) and
[built-in models and optimizers](../../../../docs/python/catalog.md), or browse
the detailed [architecture catalog](MODELS.md).

## Organization

| Owner | Responsibility |
| --- | --- |
| [models/families/](models/families) | Architectures, configuration, checkpoint mappings and adapter defaults in each family registration |
| [models/decoder/](models/decoder) | Packed inputs, rotary embeddings, norms and output heads |
| [models/moe/](models/moe) | Expert construction and routing |
| [integrations/](integrations) | Worker-side provider resources and operator facts |
| [components/](components) | Shared public registration, preparation and objective hooks |
| [inputs/](inputs) | Input schemas, processors and packing adapters |
| [objectives/](objectives) | Reusable losses and metrics |
| [initialization/](initialization) | Bounded checkpoint loading and parameter initialization |
| [lora/](lora) | Shared adapter selection and application |
| [policies/](policies) | Execution chunking and retention choices |

Each family declares its presets, checkpoint reader, pretrained identifiers and
training hook in its `registration.py`. The catalog derives its
lookups from those declarations. See
[adding a family](../../../../docs/development/workloads.md) for the source
pattern and validation steps.

The engine owns build/profile/plan/execute, worker startup, shared state and
checkpoint orchestration. Model integrations supply computation and declarations;
they do not add another trainer. Shared process infrastructure lives in
[`localmotion.orchestration`](../../../engine/src/localmotion/orchestration/README.md).

## Examples and extension

- [Training examples](../../../../docs/examples/README.md)
- [Component hooks](../../../../docs/python/advanced/components.md)
- [Writing extensions](../../../../docs/python/advanced/writing-extensions.md)
- [preparation settings](../../../../docs/python/advanced/service-client.md)
- [Parallelism reference](../../../../docs/reference/engine/parallelism.rst)
