# LocalMotion Pipeline

LocalMotion compiles candidate implementations of a PyTorch training step and
uses measured costs to choose a schedule within your memory budget. Custom
models and catalog models use the same training APIs.

| Phase | Inputs | Outputs |
| --- | --- | --- |
| **Build** · `build_training` | Workload, candidate microbatch shapes and parallelism layouts | `build.lm` with compiled Programs for each candidate and rank |
| **Profile** · `ServiceClient.profile_training` | `build.lm` and target GPUs | `profile.lm` with finalized Programs, task timings, memory measurements and communication costs |
| **Plan** · `plan_training` | `profile.lm`, GPU and spill memory budgets per worker, and any search options | `plans.lm` with runnable schedules and, on request, `plans.html` |
| **Execute** · `ServiceClient.create_training_client`, then `TrainingClient.step` | `plans.lm`, initial or restored model weights, and training batches | Loss and timing for each update, plus optional runtime traces |

With default paths, `build_training` writes `build.lm`. `service.profile_training().result()`
uploads local `build.lm`, downloads `profile.lm` and returns its path.
`plan_training(report="plans.html", workers=8)` reads `profile.lm`, compares
candidates on CPU and writes `plans.lm` plus a report. You can try new GPU and
spill budgets with the same `profile.lm`.

Follow [Qwen3-30B-A3B pretraining](../examples/qwen-pretraining.md) for a
complete run. [Advanced Build](advanced/build/index.md) covers parallelism,
stage policies and trainable parameters. [Advanced Plan](advanced/planning.md)
covers budgets, custom transfer rates, recomputation and named plans.

To have LocalMotion coordinate these phases and manage training workers for you,
use the [training client](client.md). To register a custom model with a service,
see [Writing extensions](advanced/writing-extensions.md).

## Saved artifacts

`build.lm` and `profile.lm` each contain all ranks and candidates. Both archives
store identical parts once and verify reconstructed files by SHA-256.
`plans.lm` stores selected plans, shared metadata and one copy of each distinct
executable. You can move artifacts between machines as phases finish.
[Deployment requirements](advanced/deployment.md#hardware-for-each-phase)

## Working with individual Programs

| Phase | Public API | Result | Needs GPU? |
| --- | --- | --- | --- |
| Build | `build_step` (or `build_forward` / `build_forward_backward`) | `Program`: captured calls and finalized task code | Yes |
| Profile tasks | `measure_program` → `apply_profiles` | `Profiles` → `ProfiledProgram`: measured tasks and memory | Measurement does; applying profiles is CPU-only |
| Measure communication | `measure_communication`, optionally `measure_overlap` | `CommunicationInfo` and overlap profiles | Yes, with the required participants |
| Plan | `plan_program` or `sweep_programs` | `Plan`: selected variants, schedule and memory layout | No |
| Execute | `Executor` | `ExecutionResult` and optional checkpoints | Yes, in a fresh worker |

For separate gradient accumulation and optimizer steps in one `Executor`,
call `backward_program(step)` and `optimizer_program(step)` on a `build_step`
`Program`. Both reuse its compiled tasks and profile keys. Apply existing
measurements on CPU with `apply_profiles(derived, step_profiles)`.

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
profiles = localmotion.measure_program(program)
localmotion.apply_profiles(program, profiles).save("profiled.lm")
localmotion.measure_communication(program=program).save("communication.lm")
```

`num_examples=4` means four complete rank-local microbatch calls per update.
If each input batch has 16 samples, the update has 64 samples per rank. The
objective supplies the corresponding loss normalization. Build accepts CPU/meta
model state but still uses a GPU to finalize code; there is no separate CPU-only
prepare phase. Neither build nor compute profiling opens execution/spill pools.

Plan on CPU, reusing those artifacts:

```python
plan = localmotion.plan_program(
    localmotion.ProfiledProgram.load("profiled.lm"),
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

## Where options belong

| Change | Control | Work needed |
| --- | --- | --- |
| Model/objective/optimizer, precision or input shapes | [Build arguments](../reference/engine/build.rst) | Build and profile affected implementations, then plan |
| Microbatch count using already saved forms | `instantiate_examples` in [planning](../reference/engine/planning.rst) | Instantiate on CPU, reuse compatible profiles, then plan and admit |
| Split forward/backward and optimizer updates | `backward_program`, `optimizer_program` in [planning](../reference/engine/planning.rst) | Derive on CPU from a `build_step` Program, reuse profiles, then plan |
| Checkpoint boundaries, split axes/chunk sizes or retained intermediates | `partition`, `chunking`, `graph_pair_policy` in [frontend policies](../reference/engine/frontend.rst) | Build/profile each candidate, then compare Plans |
| Timing windows, sample caps or external-memory headroom | [Profiling options](../reference/engine/profiling.rst) | Measure with the requested settings, apply profiles, then plan |
| Transfer backend, collective layout or communication costs | [Communication measurement](../reference/engine/profiling.rst) | Obtain compatible measurements, then plan; changed ownership can also require build |
| Device/spill budget, microbatch traversal, save-tail choices or search effort | [Planning options](../reference/engine/planning.rst) | Replan existing compatible profiles on CPU |
| Input values, captured learning-rate controls, logging or checkpoints | [Executor controls](../reference/engine/execution.rst) | Execute the chosen Plan |

Changing a retention policy changes **what each graph saves**. Planning separately
chooses **which graph runs** and **where saved values live**. Selecting a save
variant does not force GPU residency.

`sweep_programs` compares supplied `ProfiledProgram` objects and budgets.
For training artifacts, `BuildCandidates` describes microbatch, chunk and
retention choices. `PlanCandidates` supplies budgets and scheduling choices
for `plan_training`.

For multi-worker runs, declare [parallelism](../reference/engine/parallelism.rst)
at build, and measure communication and overlap on every worker. Check
`plan.simulation_only_reasons` before execution: estimated workspace alone
cannot establish a safe physical layout. Worker startup also checks
dependencies and available memory.

[Artifact reuse](advanced/artifact-store.md), [pool calibration](../reference/engine/profiling.rst),
[Plan reports](advanced/plan-report.md), [runtime diagnostics](advanced/step-diagnostics.md) and
[failure handling](advanced/failures.md) cover inspection and troubleshooting.
