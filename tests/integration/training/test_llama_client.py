"""Fixed-window corpus reading and the Llama checkpoint example."""

import json

import numpy as np
import pytest

from examples.advanced.checkpoint_resume import llama_workload
from examples.data.text import TokenBatches
from localmotion.training.components import load_registry
from localmotion.training.preparation.configuration.layouts import prepare_layouts
from localmotion.training.preparation.setup import resolve_training
from localmotion_client import BuildCandidates, Memory
from localmotion_client.preparation import PlanningOptions


def corpus(path):
    path.mkdir()
    values = np.arange(97, dtype=np.uint32) % 32
    values.tofile(path / "train.bin")
    ((values + 1) % 32).tofile(path / "val.bin")
    (path / "meta.json").write_text(json.dumps({"vocab_size": 32}))
    return path


def test_global_windows_preserve_previous_shift_and_update_normalization(tmp_path):
    data = corpus(tmp_path / "data")
    batches = TokenBatches(data, 4, 3)
    assert len(batches) == 8
    first, following = batches[0], batches[1]
    for index, datum in enumerate(first):
        np.testing.assert_array_equal(
            datum.inputs["tokens"], np.arange(4 * index, 4 * index + 4)
        )
        np.testing.assert_array_equal(
            datum.loss_inputs["target_tokens"], datum.inputs["tokens"] + 1
        )
        np.testing.assert_allclose(datum.loss_inputs["weights"], 1 / 12)
    assert following[0].inputs["tokens"].tolist() == [12, 13, 14, 15]
    assert sum(float(d.loss_inputs["weights"].sum()) for d in first) == pytest.approx(1)
    first[0].inputs["tokens"][0] = 9
    assert batches[0][0].inputs["tokens"][0] == 0  # Caller-owned int64 windows.
    assert TokenBatches(data, 4, 3, split="val")[0][0].inputs["tokens"][0] == 1
    with pytest.raises(IndexError):
        batches[len(batches)]


def test_corpus_masks_use_one_global_supervised_target_denominator(tmp_path):
    data = corpus(tmp_path / "masked")
    masks = np.zeros(97, dtype=np.uint8)
    masks[[0, 1, 3, 8, 12]] = 1
    masks.tofile(data / "train.mask.bin")
    batch = TokenBatches(data, 4, 3)[0]
    assert sum(np.count_nonzero(d.loss_inputs["loss_mask"]) for d in batch) == 4
    assert all(np.allclose(d.loss_inputs["weights"], 1 / 4) for d in batch)
    assert sum(
        float((d.loss_inputs["weights"] * d.loss_inputs["loss_mask"]).sum())
        for d in batch
    ) == pytest.approx(1)
    unnormalized = TokenBatches(data, 4, 3, normalize=False)[0]
    assert all(np.all(d.loss_inputs["weights"] == 1) for d in unnormalized)
    (data / "train.mask.bin").write_bytes(b"\x00")
    with pytest.raises(ValueError, match="one byte per token"):
        TokenBatches(data, 4, 3)


def test_llama_split_update_fits_global_capacity():
    workload = llama_workload(
        preset="tiny", sequence_length=4, sequences_per_step=3, memory=Memory(2, 0.125)
    )
    resolved = resolve_training(
        load_registry(["localmotion-workloads"]),
        workload,
        build_candidates=BuildCandidates(microbatch_sizes=[4, 12]),
        planning=PlanningOptions(microbatch_counts=[1, 3]),
    )
    assert resolved.config.optimizer.precision["master_dtype"] == "float32"
    layouts = prepare_layouts(resolved)
    assert {key.operation for key in layouts.families} == {
        "forward_backward",
        "forward",
    }
    for rows in layouts.families.values():
        for row in rows:
            assert (
                sum(
                    buffer.fields["inputs", "tokens"][0]
                    for buffer in row.candidate.schedule.buffers
                )
                <= 12
            )
