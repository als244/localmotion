"""Tests for the reusable model-correctness matrix launcher."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from qualification.numerical.cases import DEFAULT_DEVICE_BUDGETS
from qualification.numerical.kernel_selection import selection_path
from qualification.numerical.matrix.arguments import (
    DEFAULT_IMPLEMENTATIONS,
    parse_budget_overrides,
    parse_bytes,
)
from qualification.numerical.references import (
    DEFAULT_REFERENCE_DIRECTORY,
    canonical_reference_path,
    reference_artifact_exists,
    reference_inputs_path,
    reference_model_state,
)
from qualification.numerical.request import CaseRequest


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("1024", 1024),
        ("2_KiB", 2 << 10),
        ("10MiB", 10 << 20),
        ("16GiB", 16 << 30),
    ],
)
def test_parse_bytes(value: str, expected: int) -> None:
    assert parse_bytes(value) == expected


@pytest.mark.parametrize("value", ["", "0", "-1", "1GB", "1.5GiB"])
def test_parse_bytes_rejects_invalid_values(value: str) -> None:
    with pytest.raises(argparse.ArgumentTypeError):
        parse_bytes(value)


def test_family_budget_overrides_are_independent() -> None:
    assert parse_budget_overrides(
        ["llama3=10GiB", "qwen35=12GiB"],
        valid_models={"llama3", "qwen35"},
    ) == {
        "llama3": 10 << 30,
        "qwen35": 12 << 30,
    }


def test_default_gate_is_five_cells_with_olmoe_under_pressure() -> None:
    assert sum(len(values) for values in DEFAULT_IMPLEMENTATIONS.values()) == 5
    assert DEFAULT_IMPLEMENTATIONS["olmoe"] == ("mlops",)
    assert DEFAULT_DEVICE_BUDGETS["olmoe"] == 8 << 30


def test_default_gate_reads_the_repo_local_reference_set() -> None:
    assert (
        Path("qualification/reference/numerical/approximately_1b")
        == DEFAULT_REFERENCE_DIRECTORY
    )


def test_budget_override_rejects_unknown_family() -> None:
    with pytest.raises(argparse.ArgumentTypeError):
        parse_budget_overrides(["unknown=10GiB"], valid_models={"llama3"})


def test_case_identity_covers_model_and_data_configuration() -> None:
    request = CaseRequest(
        family="llama3",
        model_implementation="pytorch",
        seed=7,
        model_config={"n_layers": 2},
        data_geometry=[{"token_shape": [1, 16]}],
        case_factory=None,
        case_options={},
    )
    other = replace(request, data_geometry=[{"token_shape": [1, 32]}])

    assert request.identity() != other.identity()
    assert request.identity() != replace(request, model_dtype="float16").identity()


def test_canonical_reference_path_is_grouped_by_model_and_provider(
    tmp_path: Path,
) -> None:
    assert (
        canonical_reference_path(
            tmp_path,
            model_name="qwen35",
            implementation="mlops",
        )
        == tmp_path / "qwen35" / "mlops" / "reference.pt"
    )


def test_archived_expert_reference_keeps_its_tensors_and_rejects_ambiguous_names():
    case = CaseRequest(
        family="olmoe",
        model_implementation="mlops",
        seed=7,
        model_config={},
        data_geometry=None,
        case_factory=None,
        case_options={},
    )
    old = "blocks.0.moe.w13_experts"
    new = "blocks.0.moe.experts.gate_up_weight"
    router = "blocks.0.moe.router.weight"
    saved = {old: torch.ones(1), router: torch.zeros(1)}
    current = reference_model_state(case, saved)
    assert set(current) == {new, router}
    assert current[new] is saved[old] and current[router] is saved[router]
    assert (
        reference_model_state(replace(case, case_factory="custom.make"), saved) is saved
    )
    with pytest.raises(ValueError, match="two entries"):
        reference_model_state(case, {**saved, new: saved[old]})


def test_reference_artifact_requires_state_and_exact_inputs(tmp_path: Path) -> None:
    reference = tmp_path / "reference.pt"
    reference.touch()
    assert not reference_artifact_exists(reference)
    reference_inputs_path(reference).touch()
    assert not reference_artifact_exists(reference)
    selection_path(reference).touch()
    assert reference_artifact_exists(reference)
