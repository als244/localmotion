"""Workload inspection follows ordinary PyTorch parameters on the meta device."""

from dataclasses import replace

import pytest
import torch

from engine_tests.fixtures import external_component
from localmotion import parameter_summary
from localmotion.training.components import Registry
from localmotion_client import Model, Objective, ParameterSummary, TrainingSetup


def test_tied_names_scalars_and_noncontiguous_trainable_groups(monkeypatch):
    def create(config):
        model = torch.nn.Module()
        model.primary = torch.nn.Parameter(torch.empty(2, 3))
        assert model.primary.is_meta
        model.alias = model.primary
        model.scalar = torch.nn.Parameter(torch.empty(()))
        model.empty = torch.nn.Parameter(torch.empty(0, 4))
        model.register_buffer("buffer", torch.empty(41))
        model.blocks = torch.nn.ModuleList(
            torch.nn.Linear(3, 2, bias=False) for _ in range(4)
        )
        return model

    registry = Registry()
    external_component.register(registry)
    component = registry.resolve_model("image_classifier").component
    registry.add_model(
        replace(component, id="external/tied@1", create=create),
        source=external_component.SOURCE,
    )
    monkeypatch.setattr(
        "localmotion.training.parameters.load_registry", lambda _: registry
    )
    model = Model(
        "tied",
        trainable=["alias", "blocks.0.weight", "blocks.3.weight"],
        precision={"parameter_dtypes": {"alias": "float64"}},
    )
    workload = TrainingSetup(model=model, objective=Objective("cross_entropy"))
    summary = parameter_summary(workload)
    assert (
        summary.total_parameters,
        summary.trainable_parameters,
        summary.frozen_parameters,
    ) == (31, 18, 13)
    rows = {row.name: row for row in summary.parameters}
    assert len(rows) == 7
    assert rows["primary"].aliases == ("alias",)
    assert rows["primary"].dtype == "float64" and rows["primary"].trainable
    assert rows["empty"].numel == 0 and rows["scalar"].numel == 1
    assert "blocks.[0,3].weight" in str(summary) and "blocks.[1-2].weight" in str(
        summary
    )
    assert "primary = alias" in str(summary)
    assert ParameterSummary.from_dict(summary.to_dict()) == summary
    assert summary.optimizer is None and summary.compute_dtype is None
    empty = parameter_summary(replace(workload, model=replace(model, trainable=[])))
    assert empty.trainable_parameters == 0 and "Trainable (0 tensors)" in str(empty)
    with pytest.raises(ValueError, match="match"):
        parameter_summary(replace(workload, model=replace(model, trainable=["typo"])))
