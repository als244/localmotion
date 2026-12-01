# Data, batches and model inputs

Training code submits a global batch of logical examples. The model and objective declare the fields in each example. LocalMotion fits the batch into an admitted plan, packs its microbatches and delivers each worker’s inputs. The data loader works across single-worker and distributed runs.

## Describe the inputs and batch limits

A model component declares its inputs with an `InputSchema`. Each `TensorField` names a field, its dtype, its shape for **one example** and how it batches. The objective declares its own fields, such as labels or weights. A `Capacity` names a quantity and its units and tells LocalMotion how to measure it. Use `count` for examples, `sum` for total length along a field axis, or `max` for the largest such length. A scheduled capacity includes padding when checking a physical layout. [Input schema reference](../reference/client/extensions.rst)

For example, an image classifier can declare fixed-shape grayscale images and count images per update. An objective for this model can declare a scalar class label. These are the records that the installed model and objective supply as their respective `inputs`.

```python
from localmotion_client.extensions import Capacity, InputSchema, TensorField

image_inputs = InputSchema(
    fields=[TensorField(("pixels",), "float32", (1, 2, 2))],
    capacities=[Capacity("max_examples", "examples", "count", scheduled=True)],
)
label_inputs = InputSchema(fields=[TensorField(("class_id",), "int64", minimum=0)])
```

The application sets the global limit using the capacity name from that schema. Build takes candidate microbatch sizes in the units of the installed batching preset. For fixed-shape stacked inputs these sizes count examples per input partition.

```python
from localmotion_client import BatchConfig, BuildCandidates, Datum

batch_limits = BatchConfig(limits={"max_examples": 64})
candidates = BuildCandidates(microbatch_sizes=[8, 16])
example = Datum(
    inputs={"pixels": [[[0.0, 1.0], [1.0, 0.0]]]},
    loss_inputs={"class_id": 1},
)
```

Use `batch_limits` as the workload’s `global_batch`, pass `candidates` to `build_training`, and pass a list of examples to `training.step`. The standard stacked preset handles fixed-size independent tensors. For variable-length or grouped examples, the component can declare symbolic dimensions, grouping rules, physical buffers and an input adapter. The adapter maps packed fields into the tensors the model receives. [Runnable custom component](../../examples/extensions/custom_training) · [Writing extensions](advanced/writing-extensions.md) · [Input adapters](advanced/components.md#input-adapters)

## Prepare text for language models

Tokenize the corpus with the model’s tokenizer. The Qwen pretraining example prepares FineWeb-Edu into token files ahead of training. The chat example also applies the model’s chat template and stores a mask identifying supervised tokens. Build and Profile can use representative inputs before the training corpus is ready. [Prepare FineWeb-Edu](../examples/qwen-pretraining.md#prepare-fineweb-edu) · [Prepare UltraChat](../examples/client-training.md#prepare-ultrachat)

The text workload declares `token_capacity` for tokens across the global batch, `max_sequence_length` for one sequence, and `max_sequences` for the number of sequences. Its candidate microbatch sizes count token positions per input partition. Packing preserves sequence boundaries.

- **`text_datum`** takes one tokenized sequence and creates one next-token example. Inputs use all but the last token and targets use all but the first. A supplied loss mask or weights follow the targets.
- **`text_batch`** takes tokenized sequences and optional masks. It weights each supervised target by the reciprocal of the number of supervised targets in the entire batch. This gives a global token mean with the supplied summed cross-entropy objective. For gradient accumulation, form and normalize the whole update first, then submit slices.

```python
from localmotion_client.text import text_batch

batch = text_batch([[10, 20, 30], [40, 50]])
result = training.step(batch, optim={"lr": 1e-5}).result()
```

The example data loaders yield lists of `Datum` records. Each `DocumentBatches` batch groups pretokenized FineWeb documents up to the selected workload’s `token_capacity` and `max_sequences`. The loader checks a candidate batch with `training.validate_batch`. If whole sequences do not fit the prepared buffers, it carries the remaining documents into the next update and normalizes the accepted batch. Long documents are split at `max_sequence_length`; consecutive pieces share one token so every within-document prediction is trained once. Each document's end token is a target. The next document starts a new example. The execution script calls `next(batches)` after submitting the current step and before waiting on its future. [Qwen execution loop](../../examples/pretrain/qwen30b/execute.py)

`TokenBatches` reads fixed contiguous windows when an application wants a fixed sequence count per update. `ConversationBatches` groups whole supervised conversations by token and sequence limits. LocalMotion handles physical microbatch packing for all three. [Example loaders](../../examples/training/text_data.py) · [Text helper reference](../reference/client/data.rst)

## From a global batch to each worker

1. The client snapshots the submitted examples. Their model and loss fields must satisfy the declared shapes, dtypes, value bounds and global batch limits.
2. LocalMotion considers the admitted schedules in predicted-time order and picks one that fits the complete examples or required groups. `training.validate_batch(batch).result()` reports the capacities and chosen candidate before execution. For model-defined grouping, it checks values and limits locally and the service completes grouping and packing.
3. The selected schedule and input placement determine the microbatches each rank receives. In a single-worker run all inputs go to the same GPU. Standard DP8 splits examples across eight input partitions. The supplied EP8 declaration also gives each rank an input partition. Expert placement determines where routed activations travel during computation. Cooperating ranks in a custom input partition can share or shard fields as their placement specifies.
4. The objective determines the loss and its normalization. Packing preserves each example’s targets, masks and weights through routing and padding. The returned step record reports the update’s loss and any metrics declared by the objective.
