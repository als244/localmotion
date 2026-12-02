"""A resume uses the saved plans and the original data cursor."""

import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from examples.advanced.checkpoint_resume import resume_training, save_progress
from localmotion_client.artifacts import ArtifactRef


@pytest.mark.parametrize("change", [None, "data", "next_update"])
def test_resume_validates_data_before_starting_workers(tmp_path, change):
    data = {"generator": "custom", "seed": 17}
    reference = ArtifactRef("checkpoint", "a" * 64, 1)
    plans = ArtifactRef("plans", "b" * 64, 1)
    path = tmp_path / "checkpoint.json"
    path.write_text(json.dumps(reference.to_dict()))
    metadata = {"data": data, "next_update": 2}
    if change:
        metadata[change] = {} if change == "data" else 3
    service = Mock(spec=["artifact", "create_training_client"])
    checkpoint = service.artifact.return_value
    checkpoint.manifest.return_value.result.return_value.info = SimpleNamespace(
        to_dict=lambda: {"metadata": metadata},
        completed_updates=2,
        plans=plans,
    )
    if change:
        with pytest.raises(ValueError, match="checkpoint data or progress differs"):
            resume_training(service, path, data=data)
        service.create_training_client.assert_not_called()
    else:
        training, cursor = resume_training(service, path, data=data)
        assert (
            cursor == 2
            and training
            is service.create_training_client.return_value.result.return_value
        )
        service.create_training_client.assert_called_once_with(
            plans=plans, checkpoint=checkpoint
        )
    service.artifact.assert_called_once_with(reference)


@pytest.mark.parametrize("fail", [False, True])
def test_save_writes_reference_after_commit(tmp_path, fail):
    path = tmp_path / "checkpoint.json"
    path.write_text("previous")
    training = Mock()
    save = training.save_checkpoint.return_value.result
    ref = ArtifactRef("saved", "a" * 64, 128)
    save.return_value.reference = ref
    if fail:
        save.side_effect = OSError("commit failed")
        with pytest.raises(OSError, match="commit failed"):
            save_progress(training, path, next_update=2, data={"seed": 7})
        assert path.read_text() == "previous"
    else:
        assert (
            save_progress(training, path, next_update=2, data={"seed": 7})
            is save.return_value
        )
        assert json.loads(path.read_text()) == ref.to_dict()
    training.save_checkpoint.assert_called_once_with(
        name="after-2", metadata={"data": {"seed": 7}, "next_update": 2}
    )
