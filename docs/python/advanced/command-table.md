# Live command table

`CommandTable` is an optional client display. Add each submitted future to the
table. A terminal shows pending calls and fills in results as they arrive.
It returns the same future and leaves submission order and batching to your loop.

```python
from localmotion_client.display import CommandTable
from localmotion_client.text import text_batch_statistics

table = CommandTable(extra_columns=("LR",))
stats = text_batch_statistics(batch)
pending = training.step(batch, optim={"lr": 0.00001})
table.track("step", pending, batch=stats, extras={"LR": 0.00001})

# Prepare and submit the next batch before waiting when pipelining.
result = pending.result()
```

The table shows command number, operation, submission and completion times, status,
loss, server execution time, estimated time when supplied, real tokens per second,
token/sequence counts and total sequence lengths. For SFT and RL batches with
masked targets, use `CommandTable(show_supervised=True)` to add the
**Supervised** column. It shows the total trained targets in the batch.
**Min**, **Median** and **Max** summarize the input lengths of individual sequences.
Use `extra_columns` for values you know at submission time. Pass printable strings
or finite numbers as `extras` when tracking a call.

Use `metric_columns` for values the server returns on completion. Map each column
title to a key in `result.metrics`. For example, a prepared `accuracy` evaluation
can show the number of correct predictions and the number scored.

```python
table = CommandTable(metric_columns={"Correct": "top1_correct", "Scored": "valid_tokens"})
pending = training.forward(eval_batch, outputs="accuracy")
table.track("forward", pending)
result = pending.result()
```

For a combined objective, use names such as `"hard.loss_sum"` for the term
named `hard`. A dash marks pending calls, failed calls and metrics the operation
did not return. The table only reads metrics already present in the result.

Times in **Submitted** and **Completed** use your laptop's local clock; the timezone
appears above the table. **Actual** comes from `result.execution_seconds`, excluding
client preparation, uploads, queueing, output serialization and runtime-report
generation. It reports the slowest worker’s execution duration. **Tokens/s**
divides logical input tokens by that server duration. It excludes packing padding
and replicated worker copies.

## Split updates and evaluation

Track every command separately. `optim_step()` has no batch information or forward
loss. `forward()` shows loss only if its prepared output set returns it.

```python
backward = training.forward_backward(batch)
table.track("forward_backward", backward, batch=text_batch_statistics(batch))

update = training.optim_step(optim={"lr": 0.00001})
table.track("optim_step", update)

evaluation = training.forward(eval_batch)
table.track("forward", evaluation, batch=text_batch_statistics(eval_batch))
evaluation.result()
```

Prepare these operations during setup before using them; see the
[training workflow](training-workflow.md). The display does not prepare or submit
additional operations. Split losses remain the contributions returned by each
call, with your original weighting; the table does not renormalize them.

## Optional statistics and predictions

`text_batch_statistics` reads the aligned `tokens`, `target_tokens` and optional
`loss_mask` fields. It counts unmasked targets independently of objective weights.
Input-only evaluation has no supervised lengths. For other input formats, supply
`BatchStatistics.from_lengths(lengths, supervised=supervised_lengths)` or omit
batch statistics. No input tensors are retained by the display.

To show the prediction for the selected layout, validate the batch locally first:

```python
validation = training.validate_batch(batch, operation="forward_backward").result()
pending = training.forward_backward(batch)
table.track(
    "forward_backward", pending, batch=text_batch_statistics(batch),
    planned_seconds=validation.estimated_seconds,
)
```

`estimated_seconds` comes from the matching candidate's saved simulation. It is
absent when packing requires a server-side grouping callback. An optimizer-only
call should use its own saved Plan estimate, if supplied, rather than a whole-step
prediction. Omission displays a dash.

Terminals update recent rows in place; `max_rows=20` bounds retained display rows.
Redirected output prints a single row when each call completes or fails.
Set `show_pending=True` to also log submissions. Set it to `False` to hide
pending calls on a terminal. A broken output stream disables rendering
and sets `table.error`; it does not cancel or retry training. Results and failures
still belong to the original futures.
