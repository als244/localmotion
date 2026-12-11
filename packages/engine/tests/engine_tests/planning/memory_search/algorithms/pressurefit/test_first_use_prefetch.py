"""First-use prefetch must improve a placed schedule and survive trace replay."""

import json
from dataclasses import replace

from engine_tests.planning.memory_search._examples import (
    training_chain_config,
    training_chain_initial,
    training_chain_program,
)
from localmotion.ir import MemoryActionKind
from localmotion.planning.memory_search import (
    AdmissionFacts,
    GenericPlanningOptions,
    SearchOptions,
    TaskAdmissionSpec,
    TaskAllocationStep,
    TaskAllocationStepKind,
)
from localmotion.planning.memory_search.admission.layout.build import (
    build_fixed_layout_admission,
)
from localmotion.planning.memory_search.algorithms.pressurefit import (
    PressureFit,
    PressureFitOptions,
)


def test_first_use_advances_only_the_initial_fetch_and_records_its_layout(tmp_path):
    program = training_chain_program(5)
    sizes = {obj.object_id: obj.size_bytes for obj in program.objects}
    facts = AdmissionFacts(
        "cuda_0",
        256,
        256,
        1,
        tuple(
            TaskAdmissionSpec(
                task.task_id,
                fresh_output_aliases=task.outputs,
                allocation_steps=tuple(
                    TaskAllocationStep(
                        i, TaskAllocationStepKind.ALLOCATE, sizes[name], name
                    )
                    for i, name in enumerate(task.outputs)
                ),
            )
            for task in program.tasks
        ),
    )
    generic = GenericPlanningOptions(
        minimum_object_bytes_evict_eligible=0, deterministic=True
    )
    args = dict(
        initial_residency=training_chain_initial(5),
        config=training_chain_config(256),
        workers=1,
        generic=generic,
        placement=facts,
        keep_resolutions=True,
    )
    original = PressureFit(PressureFitOptions(first_use_prefetch_trials=0))(
        program, **args
    )
    search = PressureFit()
    improved = search(program, **args)
    before, after = (
        build_fixed_layout_admission(item, facts) for item in (original, improved)
    )
    assert before.simulation.makespan_ns == 304000
    assert after.simulation.makespan_ns == 280000
    assert after.layout.required_bytes <= facts.pool_capacity_bytes
    assert after.simulation.capacity_violation_count == 0
    assert any(r.schedule == improved.schedule for r in improved.resolutions)

    def fetches(result):
        return [
            action.trigger_task_id
            for action in result.schedule.actions
            if action.alias_group_id == "W_1" and action.kind == MemoryActionKind.FETCH
        ]

    assert fetches(original) == ["f_0", "b_2"]
    assert fetches(improved) == ["start", "b_2"]
    options = replace(
        SearchOptions(algorithm=search, generic=generic), trace_directory=str(tmp_path)
    )
    search.record_trace(improved, options=options, placement=facts)
    manifest = json.loads(next(tmp_path.glob("*/manifest.json")).read_bytes())
    assert manifest["status"] == "complete"
    assert manifest["first_use_prefetch"]["schedule"] == improved.schedule.to_dict()
    assert manifest["candidates"][0]["verified_against_original"]
    assert (
        manifest["candidates"][0]["candidate_id"]
        == original.diagnostics.selected_candidate_id
    )


def test_older_pressurefit_options_keep_original_fetch_policy():
    data = PressureFitOptions().to_dict()
    del data["first_use_prefetch_trials"]
    restored = PressureFitOptions.from_dict(data)
    assert restored.first_use_prefetch_trials is None
    assert restored.to_dict() == data
    disabled = PressureFitOptions(first_use_prefetch_trials=0)
    assert PressureFitOptions.from_dict(disabled.to_dict()) == disabled
