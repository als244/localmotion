"""Equivalent rank captures share frozen binaries while retaining local bindings."""

from contextlib import nullcontext
from dataclasses import replace
from types import SimpleNamespace

import pytest

from engine_tests.offline._example import program as example
from localmotion import Measurements, TaskMeasurement
from localmotion.artifacts._values import digest
from localmotion.artifacts.program import Program
from localmotion.measurement.distributed import combine_measurements
from localmotion.training.preparation.capture import build as capture
from localmotion.training.preparation.capture.compiled_reuse import (
    reuse_compiled_tasks,
)
from localmotion.training.preparation.phases import operations as job_phases


def fixture(tile, *, rank=0, contract=None):
    identity = {
        "task": "graph-layout-dependencies-resources",
        "triton_choices": {},
        "inductor_kernels": {"pointwise": f"selected-tile-{tile}"},
        "output_devices": ["cuda"],
        **(contract or {}),
    }
    source = example()
    return replace(
        source,
        executables={"update_impl": f"frozen-{tile}".encode()},
        task_definitions=tuple(
            replace(row, compatibility_digest=digest(identity))
            if row.measurement_key == "update_impl"
            else row
            for row in source.task_definitions
        ),
        bindings={
            "compiled_device_index": 0,
            "finalized_tasks": {"update_impl": identity},
            "inductor_kernels": {"update_impl": identity["inductor_kernels"]},
            "compiler_memory": {"update_impl": {"known_workspace_bytes": 16}},
            "task_inputs": {"update_impl": {"shape": [512]}},
            "operator_dependencies": {"update_impl": []},
            "preparation_template": {"logical_rank": rank, "buffer": rank},
            "training_operation": {"logical_rank": rank, "buffer": rank},
            "parameter_ownership": [{"names": [f"rank-{rank}"]}],
        },
    )


def measurements(source):
    return Measurements(
        tasks={
            row.measurement_key: TaskMeasurement(1.0, 16, row.compatibility_digest)
            for row in source.task_definitions
        },
        fixed_device_bytes=32,
    )


def combine(first, second):
    values = [measurements(first), measurements(second)]
    return combine_measurements(
        values[1],
        SimpleNamespace(gather=lambda _: [value.to_dict() for value in values]),
    )


def test_shared_binaries_restore_strict_measurement_agreement_and_keep_rank_metadata(
    tmp_path,
):
    canonical, local = fixture(256), fixture(128, rank=1)
    with pytest.raises(ValueError, match="different implementations"):
        combine(canonical, local)
    shared = reuse_compiled_tasks(local, canonical)
    assert shared.executables == canonical.executables
    assert shared.task_definitions == canonical.task_definitions
    for name in ("preparation_template", "training_operation", "parameter_ownership"):
        assert shared.bindings[name] == local.bindings[name]
        assert shared.bindings[name] != canonical.bindings[name]
    assert shared.tasks == local.tasks and shared.objects == local.objects
    shared.save(tmp_path / "rank1.lm")
    restored = Program.load(tmp_path / "rank1.lm")
    combine(canonical, restored)
    assert restored.executables == canonical.executables
    assert reuse_compiled_tasks(restored, canonical) is restored
    assert local.executables != canonical.executables  # Immutable input artifacts.


@pytest.mark.parametrize(
    "contract",
    [
        {"task": "different-graph-or-resource"},
        {"triton_choices": {"custom_operator": "different_choice"}},
        {"output_devices": ["cpu"]},
        {"operator_preparation": {"providers": ["different-binary"]}},
        {"inductor_kernels": {"different_kernel": "binary"}},
    ],
)
def test_different_computations_or_provider_choices_are_not_replaced(contract):
    canonical, local = fixture(256), fixture(128, rank=1, contract=contract)
    assert reuse_compiled_tasks(local, canonical) is local
    with pytest.raises(ValueError, match="different implementations"):
        combine(canonical, local)


@pytest.mark.parametrize("encoding", ["value", "value_bytes"])
def test_context_kernel_reuse_preserves_rank_local_samples_and_checks_abi(encoding):
    from localmotion.training.preparation.planning.sharing import computation_identity
    from localmotion_client.parallelism import context_parallel, data_parallel

    def captured(tile, rank, width=3):
        program = fixture(tile, rank=rank)
        return replace(
            program,
            parallelism=context_parallel(data_parallel(2), size=2),
            bindings={
                **program.bindings,
                "preparation_template": {
                    "id": str(rank),
                    "binding": {"logical_rank": rank},
                },
                "parameter_ownership": [],
                "task_inputs": {
                    "update_impl": {
                        "tensor_geometry": [{"shape": [width]}],
                        "provenance": [
                            {
                                "role": "control",
                                "source": "input_1",
                                encoding: (
                                    [0, 128, 256] if not rank else [-128, 0, 128]
                                )
                                if encoding == "value"
                                else ("AQ==" if not rank else "Ag=="),
                            }
                        ],
                    }
                },
            },
        )

    canonical, local = captured(256, 0), captured(128, 1)
    assert computation_identity(local) != computation_identity(canonical)
    shared = reuse_compiled_tasks(local, canonical)
    assert shared.executables == canonical.executables
    assert shared.bindings["task_inputs"] == local.bindings["task_inputs"]
    assert shared.bindings["task_inputs"] != canonical.bindings["task_inputs"]
    combine(canonical, shared)
    different = captured(128, 1, width=5)
    assert reuse_compiled_tasks(different, canonical) is different


def test_equivalent_complete_templates_share_provider_and_inductor_choices():
    def captured(tile, rank):
        program = fixture(
            tile,
            rank=rank,
            contract={"triton_choices": {"provider": f"tile-{tile}"}},
        )
        return replace(
            program,
            bindings={
                **program.bindings,
                "preparation_template": {
                    "id": str(rank),
                    "binding": {
                        "logical_rank": rank,
                        "buffer": rank,
                        "contributes_loss": True,
                    },
                    "model_build": {"config": "same model and provider declarations"},
                },
                "parameter_ownership": [{"names": ["same logical weight"]}],
            },
        )

    canonical, local = captured(256, 0), captured(128, 1)
    shared = reuse_compiled_tasks(local, canonical)
    assert shared.executables == canonical.executables
    assert shared.task_definitions == canonical.task_definitions
    assert shared.bindings["finalized_tasks"] == canonical.bindings["finalized_tasks"]
    assert (
        shared.bindings["preparation_template"]
        == local.bindings["preparation_template"]
    )
    assert shared.bindings["training_operation"] == local.bindings["training_operation"]
    combine(canonical, shared)
    assert reuse_compiled_tasks(shared, canonical) is shared


@pytest.mark.parametrize(
    "field", ["compiler_memory", "task_inputs", "operator_dependencies"]
)
def test_different_physical_inputs_and_requirements_are_not_replaced(field):
    local = fixture(128, rank=1)
    local = replace(
        local, bindings={**local.bindings, field: {"update_impl": "different"}}
    )
    assert reuse_compiled_tasks(local, fixture(256)) is local


@pytest.mark.parametrize("change", ["target", "device", "unknown", "unproved"])
def test_heterogeneous_and_unproved_captures_keep_their_own_implementations(change):
    local = fixture(128, rank=1)
    if change == "target":
        local = replace(local, setup={"target": "different"})
    elif change == "device":
        local = replace(local, bindings={**local.bindings, "compiled_device_index": 1})
    elif change == "unknown":
        canonical = replace(fixture(256), executables={})
        assert reuse_compiled_tasks(local, canonical) is local
        return
    else:
        local = replace(local, bindings={**local.bindings, "finalized_tasks": {}})
    assert reuse_compiled_tasks(local, fixture(256)) is local


@pytest.mark.parametrize("field", ["finalized_tasks", "inductor_kernels"])
def test_modified_identity_is_rejected_before_a_binary_is_reused(field):
    local = fixture(128, rank=1)
    saved = local.to_dict()["bindings"]
    if field == "finalized_tasks":
        saved[field]["update_impl"]["task"] = "tampered"
    else:
        saved[field]["update_impl"]["pointwise"] = "tampered"
    local = replace(local, bindings=saved)
    with pytest.raises(ValueError, match="invalid finalized"):
        reuse_compiled_tasks(local, fixture(256))


@pytest.mark.parametrize("resume", [False, True])
def test_build_shares_frozen_binaries_only_when_resuming_finalized_programs(
    monkeypatch, tmp_path, resume
):
    canonical, local = fixture(256), fixture(128, rank=1)
    canonical.save(tmp_path / "programs" / "rank0.lm")
    local_path = tmp_path / "programs" / "rank1.lm"
    if resume:
        local.save(local_path)
    group = SimpleNamespace(
        count=2, logical_rank=1, rank_map=(1, 0), gather=lambda value: [value, value]
    )
    inventory = SimpleNamespace(
        layouts=SimpleNamespace(
            setup=SimpleNamespace(context=SimpleNamespace(parallelism=group))
        ),
        templates={"rank1": "local-template"},
    )
    group.world_size = 2
    monkeypatch.setattr(job_phases, "load_job", lambda _: (tmp_path, None, inventory))
    monkeypatch.setattr(job_phases, "workers", lambda _: nullcontext(group))
    monkeypatch.setattr(job_phases, "capture_groups", lambda _: (("rank0", "rank1"),))
    monkeypatch.setattr(job_phases, "admitted_inventory", lambda *args: None)
    monkeypatch.setattr(
        job_phases, "program_at", lambda *args: Program.load(local_path)
    )
    monkeypatch.setattr(job_phases, "candidate_title", lambda *args: "Candidate")
    monkeypatch.setattr(job_phases, "describe_candidate", lambda *args: None)
    captures = []

    def build(*args, rank_map, finalize=True):
        assert args == (None, inventory, "rank1") and rank_map == (1, 0)
        assert finalize is False
        captures.append(True)
        return replace(local, bindings={**local.bindings, "unfinalized": True})

    def coverage(template, program):
        assert template == "local-template"
        assert program.executables == canonical.executables
        assert program.bindings["preparation_template"]["logical_rank"] == 1
        return {
            "executables": digest(
                {key: value.hex() for key, value in program.executables.items()}
            )
        }

    monkeypatch.setattr(capture, "build_template", build)
    monkeypatch.setattr(job_phases, "allocation_coverage", coverage)
    job_phases.build(tmp_path)
    saved = Program.load(local_path)
    assert len(captures) == (0 if resume else 1)
    if resume:
        assert saved.executables == canonical.executables
        assert saved.bindings["allocation_coverage"] == coverage(
            "local-template", saved
        )
    else:
        assert saved.executables == local.executables
        assert saved.bindings["unfinalized"] is True
    assert (
        saved.bindings["parameter_ownership"] == local.bindings["parameter_ownership"]
    )


def test_measurement_finalizes_unfinalized_program_and_shares_frozen_binaries(
    monkeypatch, tmp_path
):
    from localmotion.training.preparation.phases import measure as measure_phase

    canonical, local_final = fixture(256), fixture(128, rank=1)
    unfinalized = replace(
        local_final,
        bindings={
            **{k: v for k, v in local_final.bindings.items() if k != "finalized_tasks"},
            "unfinalized": True,
        },
    )
    canonical.save(tmp_path / "programs" / "rank0.lm")
    local_path = tmp_path / "programs" / "rank1.lm"
    unfinalized.save(local_path)

    group = SimpleNamespace(
        count=2, logical_rank=1, rank_map=(1, 0), gather=lambda value: [value, value]
    )
    group.world_size = 2
    inventory = SimpleNamespace(
        layouts=SimpleNamespace(
            setup=SimpleNamespace(context=SimpleNamespace(parallelism=group))
        ),
        templates={"rank1": "local-template"},
    )
    monkeypatch.setattr(job_phases, "load_job", lambda _: (tmp_path, None, inventory))
    monkeypatch.setattr(job_phases, "admitted_inventory", lambda *args: (inventory, ()))
    monkeypatch.setattr(job_phases, "workers", lambda _: nullcontext(group))
    monkeypatch.setattr(job_phases, "capture_groups", lambda _: (("rank0", "rank1"),))
    monkeypatch.setattr(
        job_phases, "program_at", lambda *args: Program.load(local_path)
    )
    monkeypatch.setattr(job_phases, "candidate_title", lambda *args: "Candidate")
    monkeypatch.setattr(job_phases, "describe_candidate", lambda *args: None)

    finalized_calls = []
    measured_programs = []

    def fake_finalize(inv, key, prog, *, rank_map):
        assert inv is inventory and key == "rank1" and rank_map == (1, 0)
        assert prog.bindings.get("unfinalized") is True
        finalized_calls.append(key)
        return local_final

    class FakeMeasured:
        def save(self, path):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"measured")

    def fake_measurement(inv, key, prog, *, rank_map, cache):
        measured_programs.append(prog)
        return FakeMeasured()

    def coverage(template, program):
        return {
            "executables": digest(
                {key: value.hex() for key, value in program.executables.items()}
            )
        }

    monkeypatch.setattr(measure_phase, "finalize_template_program", fake_finalize)
    monkeypatch.setattr(measure_phase, "measure_template", fake_measurement)
    monkeypatch.setattr(job_phases, "allocation_coverage", coverage)
    job_phases.measure(tmp_path)

    assert finalized_calls == ["rank1"]
    assert len(measured_programs) == 1
    assert measured_programs[0].executables == canonical.executables
    saved = Program.load(local_path)
    assert saved.executables == canonical.executables
    assert "unfinalized" not in saved.bindings
