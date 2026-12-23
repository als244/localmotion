# LocalMotion Pipeline

LocalMotion compiles candidate implementations of a PyTorch training step and
uses measured costs to choose a schedule within your memory budget. Custom
models and catalog models use the same training APIs.

| Phase | Inputs | Outputs |
| --- | --- | --- |
| **Build** · `build_training` | Workload, microbatch sizes and limits per input partition, parallelism layouts including [context parallelism](advanced/build/context-parallelism.md) | `builds.lm` with compiled Programs for each candidate and rank |
| **Measure** · `ServiceClient.measure_training` | `builds.lm` and target GPUs | `measurements.lm` with finalized Programs, task timings, memory measurements and communication costs |
| **Plan** · `plan_training` | `measurements.lm`, global batch size, GPU and spill memory budgets per worker, and any search options | `plans.lm` with runnable schedules and, on request, `plans.html` |
| **Execute** · `ServiceClient.create_training_client`, then `TrainingClient.step` | `plans.lm`, initial or restored model weights, and training batches | Loss and timing for each update, plus optional runtime traces |

With default paths, `build_training` writes `builds.lm`. `service.measure_training().result()`
uploads local `builds.lm`, downloads `measurements.lm` and returns its path.
`plan_training(global_batch=batch, report="plans.html", workers=8)` reads `measurements.lm`, compares
candidates on CPU and writes `plans.lm` plus a report. Reuse both GPU phases when changing the global batch size or memory budgets.

See [Build, measure, plan, execute](build-measure-plan-execute.md) for the Python
calls and [Qwen3-30B-A3B pretraining](../examples/qwen-pretraining.md) for a
complete run. [Advanced Build](advanced/build/index.md) covers parallelism,
stage policies and trainable parameters. [Advanced Plan](advanced/planning.md)
covers budgets, custom transfer rates, recomputation and named plans.

To have LocalMotion coordinate these phases and manage training workers for you,
use the [training client](client.md). To register a custom model with a service,
see [Writing extensions](advanced/writing-extensions.md).

## Saved artifacts

`builds.lm` and `measurements.lm` each contain all ranks and candidates. Both archives
store identical parts once and verify reconstructed files by SHA-256.
`plans.lm` stores selected plans, shared metadata and one copy of each distinct
executable. You can move artifacts between machines as phases finish. Earlier
releases wrote `build.lm` and `profile.lm`. Pass their paths explicitly to
`service.measure_training` or `plan_training` to reuse those artifacts.
[Deployment requirements](advanced/deployment.md#hardware-for-each-phase)

## Working with individual Programs

| Phase | Public API | Result | Hardware |
| --- | --- | --- | --- |
| Build | `build_step` (or `build_forward` / `build_forward_backward`) | `Program` with captured calls and finalized task code | Representative GPU |
| Measure tasks | `measure_computation` → `apply_measurements` | `Measurements` and a `MeasuredProgram` with measured task costs and memory | GPU for measurement, CPU to apply results |
| Measure communication | `measure_communication`, optionally `measure_overlap` | `CommunicationInfo` and overlap measurements | GPU for local transfers, participating ranks for collectives |
| Plan | `plan_program` or `sweep_programs` | `Plan` with selected variants, schedule and memory layout | CPU |
| Execute | `Executor` | `ExecutionResult` and optional checkpoints | GPU in a fresh worker process |

For separate gradient accumulation and optimizer steps in one `Executor`,
call `backward_program(step)` and `optimizer_program(step)` on a `build_step`
`Program`. Both reuse its compiled tasks and measurement keys. Apply existing
measurements on CPU with `apply_measurements(derived, step_measurements)`.

Each artifact can be saved and loaded independently. A Plan includes task code
and planning evidence; model values come from initialization or a checkpoint.
Compatible runtime/operator libraries must be installed in the execution worker.

## Minimal phase calls

Prepare with a representative GPU. The application defines the model, objective,
optimizer and example inputs:

```python
import localmotion

program = localmotion.build_step(
    model, optimizer=optimizer, objective=objective,
    example_args=(inputs, targets), num_examples=4,
)
measurements = localmotion.measure_computation(program)
localmotion.apply_measurements(program, measurements).save("measured.lm")
localmotion.measure_communication(program=program).save("communication.lm")
```

`num_examples=4` means four complete rank-local microbatch calls per update.
If each input batch has 16 samples, the update has 64 samples per rank. The
objective supplies the corresponding loss normalization. Build accepts model state on CPU or the PyTorch
meta device and uses a GPU to finalize code. Execute allocates the device and
spill pools.

Plan on CPU, reusing those artifacts:

```python
plan = localmotion.plan_program(
    localmotion.MeasuredProgram.load("measured.lm"),
    memory_budgets=localmotion.MemoryBudgets(execution_bytes=24 << 30, spill_bytes=128 << 30),
    communication_info=localmotion.CommunicationInfo.load("communication.lm"),
)
plan.save("training.lm")
localmotion.write_report(plan, "report")
```

Execute in a **fresh process**, before another device allocator initializes:

```python
import localmotion

executor = localmotion.Executor(localmotion.Plan.load("training.lm"))
executor.initialize(fill_tensor)
for batch in training_batches():
    result = executor.run(**batch).result()
    print([float(loss) for loss in result.losses])
    del result  # Release output views before the next invocation or shutdown.
executor.close()
```

`fill_tensor` fills bounded CPU views. Each item yielded by `training_batches()`
supplies one update's inputs, matching the Plan's example inputs. The caller owns
its iteration count, schedule and data cursor. The [Executor reference](../reference/engine/execution.rst)
explains state loading, bounded checkpoints and sharing training/evaluation state.
Its default pinned-host pool uses the required spill peak plus 5%, capped by the
planned budget.
