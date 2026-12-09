# Workload organization and adding a model family

`localmotion_workloads` is the optional built-in model library. The engine runs
installed model components through the same hooks whether they come from this
library or an external package. An external integration can follow the
[component guide](../python/advanced/components.md) without editing this repository.

## Package layout

```text
localmotion_workloads/
  models/
    families/                 # Built-in registrations and concrete architectures
      qwen/                   # Dense Qwen decoders, MoE backbone and DeltaNet
      glm/                    # GLM variants, layers, checkpoint formats and training
      llama3/                 # Config, implementations, checkpoint and registration
      olmoe/
      inkling2_mini/
      regression/
    catalog/                  # Resolve a public family and preset by name
    decoder/                  # Packing, rotary tables, norms, output heads, reference math
    moe/                      # Expert construction and routing
  components/                 # Installed training hooks and ownership declarations
  inputs/                     # Schemas, processors and input adapters
  objectives/                 # Losses and metrics
  initialization/checkpoint/  # Bounded tensor reads and checkpoint ranges
  lora/                       # Adapter selection and routed expert factors
  policies/                   # Chunking, retention and execution choices
  integrations/               # Operator facts and worker-side provider resources
```

Each concrete family owns its configuration, checkpoint key mappings and registration.
Qwen3 and Qwen3.5 mixtures use the same [MoE backbone](../../packages/workloads/src/localmotion_workloads/models/families/qwen/moe/model.py). Qwen4 shares the routed experts and DeltaNet path. Its family owns the indexer, residual mixing, n-gram hashes and checkpoint layout. The model declares its default off-device weights in `mapped_parameters` using ordinary PyTorch parameter names.
The two GLM models share checkpoint and training code. Flash owns its hyper-connections,
forget gate and vision encoder. Cross-family decoder primitives and independent PyTorch
reference operations live in [models/decoder](../../packages/workloads/src/localmotion_workloads/models/decoder).

Expert construction selects local experts, a caller-supplied factory, or a live distributed
group. The provider adapter binds named resources when execution workers start.
[Expert construction](../../packages/workloads/src/localmotion_workloads/models/moe/construction.py) · [Worker resource adapter](../../packages/workloads/src/localmotion_workloads/integrations/expert_parallel.py)

The workload package pins MLOps in `scripts/setup_mlops.sh`. The engine consumes the
registered components. Phase-by-phase workloads belong in `examples/pipeline/`, client recipes in
`examples/client/`, advanced workflows in `examples/advanced/`, and benchmarks in
`tools/planning/`.

## Add a built-in family

1. Create a family package under `models/families/`. Its `config.py` declares architecture dimensions and named shapes in `PRESETS`. Each backend normally exports `implementations.<backend>.Model`. Families that use a common implementation may declare its class in `FAMILY.implementation_paths`. Reuse existing layers where their mathematics
   match, and keep an independent small reference for numerical checks. Configs
   must round-trip through JSON without importing Torch or model implementations;
   store dtype names such as `"bfloat16"` and resolve them in model construction.
2. Add `checkpoint.py` for pretrained weight mappings and bounded copying.
   Declare adapter module globs in `FAMILY.lora_targets` and optional shared-expert globs in `FAMILY.shared_expert_targets`. Set the config’s `model_family` class variable to the registered name so direct constructors and the catalog select the same adapters. Keep parameter
   storage precision explicit. Declare selective defaults in
   `FAMILY.parameter_dtypes` and pass them into the public `ModelComponent`;
   shared setup applies the [dtype policy](../python/advanced/precision.md).
3. Supply a public model-registration hook. Reuse the existing input schema,
   adapter, objectives and preparation hooks when they describe the model's inputs
   correctly. A family-specific `training.py` supplies settings and hooks; it
   does not implement another training loop. The
   [Qwen3 settings](../../packages/workloads/src/localmotion_workloads/models/families/qwen/qwen3/training.py)
   and [OLMoE settings](../../packages/workloads/src/localmotion_workloads/models/families/olmoe/training.py)
   reuse [shared decoder hooks](../../packages/workloads/src/localmotion_workloads/components/decoder).
   They supply the family, catalog and architecture-specific checks. A different
   constructor can be supplied directly, as in
   [Llama](../../packages/workloads/src/localmotion_workloads/models/families/llama3/training.py).
   Use the public component hooks for architectures with different input or
   initialization requirements; do not force them into decoder-specific settings.
4. Declare `FAMILY` in `registration.py`. The
   [Qwen3 declaration](../../packages/workloads/src/localmotion_workloads/models/families/qwen/qwen3/registration.py)
   shows preset descriptions, checkpoint reader, pretrained identifiers,
   initialization choices and the installed registration hook in one place.
   Add the package name once in
   [models/families/__init__.py](../../packages/workloads/src/localmotion_workloads/models/families/__init__.py).
   Catalog lookups, pretrained identification and component loading derive from
   these declarations; do not add another family map elsewhere.
5. Include the family declaration and all code used by its hooks in its
   component source identity. Metadata inspection must not import Torch,
   kernels or model implementations. Import those inside worker hooks.
6. Check configuration resolution, meta construction, checkpoint tensor mappings,
   bounded initialization and losses/gradients against the independent reference.
   Then exercise public `step()`, split `forward_backward()`/`optim_step()` and
   checkpoint continuation. Test trainable selection and LoRA when supplied.

The workload parameter summary constructs the model on PyTorch's meta device.
If execution uses rank-local parameter banks, register `ModelComponent.logical_settings`
to select the full, unsharded constructor settings for inspection. Preserve the
architecture, tied names, adapter configuration, precision and trainable selection.
The shared decoder registration does this for expert-parallel models.

### Output head for a packed training decoder

Expose the final hidden states and the head through `token_features`. For a
decoder with `hidden(tokens, sequence_lengths)` and `lm_head`, the shared
`decoder_token_features` method already does this. Construct the head with
`mlops.modules.LanguageModelHead(hidden_size, vocab_size)`. It supplies
ordinary logits, the chunked scalar objective and the corresponding head LoRA
conversion. Tied embeddings can assign the embedding parameter to the head's
`weight`.

A decoder with a softcap and FP32 projection uses the same module.

```python
from mlops.modules import LanguageModelHead

self.lm_head = LanguageModelHead(
    config.d_model, config.vocab_size,
    fp32_projection=True, logit_softcap=config.logit_cap,
)
```

The projection settings apply to prediction, scalar loss and head LoRA. A
different output transformation needs a matching bounded `objective` method.
Packed decoder construction checks this contract before capture. The scalar
objective must consume each vocabulary block and its derivative before moving
to the next block. Chunking a differentiable list of per-token logprobs alone
can leave every block alive until backward.

The catalog head regression compares the scalar loss with ordinary logits and
inspects saved tensors on each small decoder, with and without head adapters.
On a representative compiled step, inspect the terminal saved-forward outputs.
A frozen head with upstream gradients ordinarily returns a hidden-width
gradient plus the declared metrics. A trainable weight or adapter also adds its
parameter-shaped gradients. Token-by-vocabulary blocks on that boundary merit
investigation. For example, a 200,058-entry vocabulary at 16,384 tokens costs
12.21 GiB if backward keeps one FP32 value per vocabulary entry and token.
Dividing this into 198 output tensors leaves the total unchanged. A frozen
2,304-wide BF16 head needs only 72 MiB for its hidden gradient at that shape.
[Catalog head tests](../../packages/workloads/tests/workload_tests/objectives/test_token_head.py)

## Input modalities and initialization

Input modality is a model/schema concern. The model handles its computation;
processors and input adapters describe tensors, alignment and padding; objectives
define losses and reductions. The service consumes those declarations and does
not choose a separate trainer for text, images or other modalities.

Weight initialization does not consume examples. `ParameterInitialization`
records reusable parameter-distribution choices for the supplied decoder loader;
it is optional family metadata, not an engine requirement. Other architectures
can supply their own bounded initialization hook. A multimodal model can reuse
decoder initialization for its language component and provide the appropriate
initialization or checkpoint mappings for its encoder.

Use text-specific schemas only for actual token inputs. An image/text model also
needs declarations for its image tensors, position metadata and alignment; naming
its checkpoint architecture does not supply those inputs automatically.
