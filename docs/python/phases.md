# Build, profile, plan and execute

LocalMotion builds candidate implementations of a PyTorch training step,
profiles them on the target hardware, plans on CPU and executes the selected
schedule on the training GPUs. You can call the phase functions in
`localmotion` with your own model and example inputs.

## Training across allocations

The training APIs pass three self-contained files between machines. All ranks
and candidates for a phase travel together.

| Phase | Input | Output | Where it runs |
| --- | --- | --- | --- |
| Build with `build_training` | Model, objective, optimizer, batch limits, rank layout and candidate microbatch sizes | `build.lm` with unfinalized rank Programs | A build device with the target compute capability and toolchain |
| Profile with `ServiceClient.profile_training` | `build.lm`, including its workload settings | `profile.lm` with finalized Programs and measurements | The full training GPU topology |
| Plan with `plan_training("profile.lm", "plans.lm", report="plans.html")` | `profile.lm` and per-worker execution budgets | `plans.lm` and the optional `plans.html` schedule report | CPU |
| Execute with `client.create_training_client(plans=uploaded)` | Upload `plans.lm` and supply training batches | Step records and any requested traces | Matching training GPUs |

`build.lm` and `profile.lm` are ZIP containers. Each stores identical parts once
and records how to recover each original rank file and verify its SHA-256.
`profile.lm` carries the finalized Programs, task profiles, memory calibration,
collective measurements and candidate descriptions. This lets a CPU planner
evaluate the measured candidates on another machine. `plans.lm` retains the
selected Plans and their executables, with shared metadata and one copy of
each distinct binary payload.

Batch limits describe the inputs Build must capture. GPU and spill budgets constrain the CPU search. Pass a different `memory=Memory(...)` to Plan to reuse the same profile for another budget.

The builder defaults to `build.lm`. `service.profile_training().result()`
uploads the local build, waits for profiling to finish, downloads `profile.lm`
and returns its local path. The CPU planner defaults to `profile.lm`
as input and `plans.lm` as output. Pass `report="plans.html"` to write the
HTML report and `workers=` to set the CPU search parallelism. For a complete example, see
[Qwen DP8 in separate allocations](../examples/qwen-pretraining.md).

### Save and recompute choices

Set the search space on the CPU planning call. This example tries three
recompute fractions with two saved-tail lengths.

```python
from localmotion import plan_training
from localmotion_client import Memory

plan_training(
    "profile.lm", "plans.lm",
    memory=Memory(device_gib=20, spill_gib=96),
    recompute_fractions=[0, 0.5, 1],
    tail_save_counts=[0, 2],
    report="plans.html",
)
```

With a tail of two, PressureFit saves the last two eligible forward
invocations in each pass. The fraction applies to the remaining flexible
groups. A fraction of zero saves all of them and one recomputes all of them.
Small search spaces are enumerated exhaustively. The default search tries
quarters from zero to one with a tail of zero. Build's `graph_pair_policy`
determines which saved and recomputed implementations are available.

To have LocalMotion coordinate these phases and manage training workers for you,
use the [training client](client.md). To make a custom model available through
the client, see [Writing extensions](advanced/writing-extensions.md).

## Working with individual Programs

| Phase | Public API | Result | Needs GPU? |
| --- | --- | --- | --- |
| Build | `build_step` (or `build_forward` / `build_forward_backward`) | `Program`: captured calls and finalized task code | Yes |
| Profile tasks | `measure_program` → `apply_profiles` | `Profiles` → `ProfiledProgram`: measured tasks and memory | Measurement does; applying profiles is CPU-only |
| Measure communication | `measure_communication`, optionally `measure_overlap` | `CommunicationInfo` and overlap profiles | Yes, with the required participants |
| Plan | `plan_program` or `sweep_programs` | `Plan`: selected variants, schedule and memory layout | No |
| Execute | `Executor` | `ExecutionResult` and optional checkpoints | Yes, in a fresh worker |

For split-update loops (separate gradient accumulation and optimizer steps in
one `Executor`), derive both programs on CPU from a `build_step` `Program` with
`backward_program(step)` and `optimizer_program(step)` (there is no separate
`build_optim_step`). Both reuse the step's compiled tasks and profile keys, so
`apply_profiles(derived, step_profiles)` requires no rebuilding or re-profiling.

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

`sweep_programs` compares supplied ProfiledPrograms and budgets; it does not
create or profile candidates. Public-client [preparation settings](advanced/service-client.md)
expose microbatch, chunk and retention candidates. The generic phase APIs accept supported custom
models directly.

For multi-worker runs, declare [parallelism](../reference/engine/parallelism.rst)
at build, and measure communication and overlap on every worker. Check
`plan.simulation_only_reasons` before execution: estimated workspace alone
cannot establish a safe physical layout. Worker startup also checks
dependencies and available memory.

[Artifact reuse](advanced/artifact-store.md), [pool calibration](../reference/engine/profiling.rst),
[Plan reports](advanced/plan-report.md), [runtime diagnostics](advanced/step-diagnostics.md) and
[failure handling](advanced/failures.md) cover inspection and troubleshooting.
