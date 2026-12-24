"""One capture per physical computation, with explicit saved count/operation uses."""

import subprocess
import sys
from dataclasses import replace

import pytest

from engine_tests.offline.test_example_instances import captured
from engine_tests.training.test_setup_resolution import arguments, installed
from localmotion.parallelism import (
    GroupRef,
    InputFieldPlacement,
    InputPlacement,
    OutputPlacement,
    Parallelism,
)
from localmotion.schema import MEASUREMENT_SCENARIO
from localmotion.training.components import (
    PreparationComponent,
    RepresentativePattern,
    RepresentativeSample,
)
from localmotion.training.preparation.capture.templates import (
    TemplateUse,
    capture_inventory,
    instantiate_program,
    instantiate_template,
)
from localmotion.training.preparation.configuration.layouts import prepare_layouts
from localmotion.training.preparation.planning.requests import PlanningRequest
from localmotion.training.preparation.setup import resolve_training
from localmotion_client import BatchConfig
from localmotion_client.config.preparation import PresetDefaults
from localmotion_client.inputs.shapes import BufferShape
from localmotion_client.preparation import BuildCandidates, PlanningOptions
from localmotion_client.protocol.operations import OperationKey


def inventory(**overrides):
    return capture_inventory(
        prepare_layouts(
            resolve_training(
                installed(),
                **{
                    **arguments(),
                    "operations": {
                        "step": ["metrics"],
                        "forward_backward": ["metrics"],
                        "forward": ["predictions"],
                    },
                    **overrides,
                },
            )
        )
    )


def test_step_backward_counts_share_captures_and_forward_is_explicit():
    training = inventory(operations={"step": ["metrics"]})
    assert len(training.templates) == 3
    assert {template.kind for template in training.templates.values()} == {"step"}
    result = inventory()
    assert len(result.templates) == 6  # Three sizes, training and explicit evaluation.
    step = result.families[OperationKey("step", "metrics")]
    backward = result.families[OperationKey("forward_backward", "metrics")]
    assert len(step) == len(backward) == 5
    for complete, split in zip(step, backward, strict=True):
        a, b = complete.workers[0], split.workers[0]
        assert a.main.template == b.main.template
        assert a.main.kind == "step" and b.main.kind == "forward_backward"
        assert a.optimizer is None and b.optimizer.kind == "optim_step"
        assert b.optimizer.template == b.main.template
        assert b.main.count == split.layout.candidate.count
        for use in (b.main,):
            template = result.templates[use.template]
            assert template.binding.outputs.schedule.name == "capture"
            assert len(template.binding.outputs.schedule.buffers) == 1
    assert step[0].workers[0].main.template == step[1].workers[0].main.template
    assert step[0].workers[0].main.count != step[1].workers[0].main.count
    # Input/output declarations remain selective, and immutable identities are
    # unaffected by edits to an inspection result.
    evaluation = result.families[OperationKey("forward", "predictions", "evaluation")]
    ref = evaluation[0].workers[0]
    assert ref.optimizer is None
    template = result.templates[ref.main.template]
    assert template.binding.inputs.shapes.keys() == {("inputs", "pixels")}
    signature = template.signature()
    signature["binding"]["operation"]["mode"] = "training"
    assert template.signature()["binding"]["operation"]["mode"] == "evaluation"
    assert list(inventory().templates) == list(result.templates)
    with pytest.raises(TypeError):
        result.templates["changed"] = template


def test_optimizer_free_backward_and_rank_ownership_are_not_conflated():
    result = inventory(optimizer=None, operations={"forward_backward": ["metrics"]})
    assert len(result.templates) == 3
    assert {t.kind for t in result.templates.values()} == {"forward_backward"}
    assert all(
        row.workers[0].optimizer is None
        for rows in result.families.values()
        for row in rows
    )
    base = result.layouts.setup
    placement = InputPlacement(
        GroupRef("cooperators", ((2, 0), (3, 1))),
        outputs={"prediction": OutputPlacement()},
        fields=[InputFieldPlacement(tuple(f.path)) for f in base.config.inputs.fields],
    )
    distributed = inventory(
        build_candidates=BuildCandidates(
            parallelism=[Parallelism(ranks_per_replica=4, inputs=placement)]
        )
    )
    for rows in distributed.families.values():
        for row in rows:
            assert row.workers.keys() == {0, 1, 2, 3}
            assert len({w.main.template for w in row.workers.values()}) == 4
            for rank, worker in row.workers.items():
                template = distributed.templates[worker.main.template]
                assert template.binding.logical_rank == rank
                assert template.binding.buffer == placement.partition_index(rank)
                assert template.binding.contributes_loss == (rank in (2, 3))
                assert len(template.binding.outputs.schedule.buffers) == 2


def test_same_geometry_with_distinct_timing_scenarios_keeps_distinct_templates():
    registry = installed()
    source = next(iter(inventory().layouts.setup.config.component_sources.values()))
    preset = PreparationComponent(
        "external/scenarios@1",
        lambda context: PresetDefaults(
            candidates=BuildCandidates(microbatch_sizes=[4]),
            planning=PlanningOptions(microbatch_counts=[1]),
        ),
        lambda context, batch, paths, case: [
            BufferShape(
                case.microbatch_size,
                {
                    tuple(f.path): (case.microbatch_size, *f.shape)
                    for f in context.schema.fields
                    if tuple(f.path) in paths
                },
            )
        ],
        lambda context, batch, physical: RepresentativePattern(
            "custom",
            [
                RepresentativeSample(
                    dict.fromkeys(physical.fields, 1), count=physical.max_datums
                )
            ],
        ),
    )
    registry.add_preparation(preset, source=source)
    result = capture_inventory(
        prepare_layouts(
            resolve_training(
                registry,
                **{
                    **arguments(),
                    "global_batch": [
                        BatchConfig(limits={"max_examples": 4}, typical={"pattern": n})
                        for n in (1, 2)
                    ],
                    "preparation_preset": preset.id,
                },
            )
        )
    )
    assert len(result.templates) == 2
    assert {
        t.signature()["scenario"]["typical"]["pattern"]
        for t in result.templates.values()
    } == {1, 2}


def test_saved_template_identity_is_checked_before_cpu_derivation(tmp_path):
    result = inventory()
    use = result.families[OperationKey("forward_backward", "metrics")][1].workers[0]
    template = result.templates[use.main.template]
    original = captured()
    program = replace(
        original,
        bindings={
            **original.bindings,
            "preparation_template": template.signature(),
            MEASUREMENT_SCENARIO: template.signature()["scenario"],
        },
    )
    backward = instantiate_template(template, use.main, program)
    optimizer = instantiate_template(template, use.optimizer, program)
    assert backward.bindings["kind"] == "forward_backward"
    assert backward.bindings["num_examples"] == 2
    assert optimizer.bindings["kind"] == "optim_step"
    assert (
        backward.bindings["gradient_geometry"]
        == optimizer.bindings["gradient_geometry"]
    )
    assert {d.measurement_key for d in backward.task_definitions} <= {
        d.measurement_key for d in program.task_definitions
    }
    for bad_use, bad_program in (
        (use.main, original),
        (replace(use.main, template="wrong"), program),
        (replace(use.main, count=0), program),
        (replace(use.main, count=True), program),
        (
            use.main,
            replace(
                program,
                bindings={
                    **program.bindings,
                    "component_layouts": [
                        {
                            "parameter": "weight",
                            "component_path": ["payload"],
                            "axes": [0, 1],
                            "encoding": "changed@1",
                        }
                    ],
                },
            ),
        ),
    ):
        with pytest.raises(ValueError, match="differs"):
            instantiate_template(template, bad_use, bad_program)
    with pytest.raises(ValueError, match="cannot supply"):
        instantiate_template(template, TemplateUse(template.id, "forward", 1), program)
    with pytest.raises(ValueError, match="optimizer requires"):
        instantiate_template(template, replace(use.optimizer, count=2), program)


def test_optimizer_shares_multi_frame_lease_with_backward(monkeypatch):
    from localmotion.training.components.registry import ResolvedModel
    from localmotion.training.inputs.adapters import InputBinding, RowLookup

    bind = ResolvedModel.bind_inputs

    def mapped(model, layout):
        binding = bind(model, layout)
        return InputBinding(
            layout,
            replace(binding.adapter, row_lookups={"table": RowLookup(4, lambda _: ())}),
        )

    monkeypatch.setattr(ResolvedModel, "bind_inputs", mapped)
    result = inventory()
    rows = result.families[OperationKey("forward_backward", "metrics")]
    assert any(row.workers[0].main.count > 1 for row in rows)
    for row in rows:
        worker = row.workers[0]
        assert worker.optimizer.count == 1
        assert worker.optimizer.prefetch_width == worker.main.prefetch_width == 2


@pytest.mark.parametrize(
    "kind, count", [("step", 2), ("forward_backward", 2), ("optim_step", 1)]
)
def test_prefetch_width_is_part_of_plan_identity_and_spill_size(kind, count):
    from localmotion.ir import SharedResidencyPolicy

    source = captured()
    table = next(
        o.alias_group_id for o in source.objects if o.object_id == "linear.weight"
    )
    program = replace(
        source,
        bindings={
            **source.bindings,
            "preparation_template": {"id": "test"},
            "mapped_prefetch": [table],
        },
        alias_groups=tuple(
            replace(
                alias,
                shared_residency=SharedResidencyPolicy.SHARED_READ_ONLY,
                mapped_backing="ssd",
                mapped_cache_bytes=48,
            )
            if alias.alias_group_id == table
            else alias
            for alias in source.alias_groups
        ),
    )
    one = PlanningRequest(0, TemplateUse("test", kind, count), None)
    two = replace(one, use=replace(one.use, prefetch_width=2))
    assert "prefetch_width" not in one.to_dict()["use"]
    assert one.id != two.id
    for request, expected in ((one, 48), (two, 96)):
        restored = PlanningRequest.from_dict(request.to_dict())
        assert restored == request
        expanded = instantiate_program(restored.use, program)
        assert [
            a.mapped_cache_bytes for a in expanded.alias_groups if a.mapped_backing
        ] == [expected]
        assert (
            expanded.bindings.get("mapped_prefetch_width", 1)
            == request.use.prefetch_width
        )
    invalid = two.to_dict()
    invalid["use"]["prefetch_width"] = 3
    with pytest.raises(ValueError, match="prefetch width"):
        PlanningRequest.from_dict(invalid)


def test_capture_inventory_is_available_without_framework_or_catalog():
    run = subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
for name in ('torch', 'triton', 'mlops', 'localmotion_workloads'):
    sys.modules[name] = None
from engine_tests.training.test_setup_resolution import arguments, installed
from localmotion.training.preparation.setup import resolve_training
from localmotion.training.preparation.configuration.layouts import prepare_layouts
from localmotion.training.preparation.capture.templates import capture_inventory
setup = resolve_training(installed(), **arguments())
result = capture_inventory(prepare_layouts(setup))
assert len(result.templates) == 3
assert 'torch' not in [n for n, v in sys.modules.items() if v is not None]
""",
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert run.returncode == 0, run.stdout + run.stderr
