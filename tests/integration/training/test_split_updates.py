"""Whole and split updates preserve caller controls and objective scaling."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from examples.advanced.checkpoint_resume import update
from examples.data.text import TokenBatches


def future(value):
    return SimpleNamespace(result=lambda: value)


@pytest.mark.parametrize("pieces", [1, 2, 3])
@pytest.mark.parametrize("grad_scale", [None, 0, 0.25, -0.5])
@pytest.mark.parametrize("optim", [None, {"lr": 0.25}])
def test_shared_update_matches_a_weighted_linear_oracle(pieces, grad_scale, optim):
    inputs = np.array([1, 2, -3, 0.5, 4.0])
    targets = np.array([2, -1, 0.5, 4, -2.0])
    weights = np.array([0, 0.5, 1, 2, 0.25])
    batch = list(zip(inputs, targets, weights, strict=True))
    theta, gradient, updates = 0.5, 0.0, 0
    received = []

    def backward(rows):
        nonlocal gradient
        loss = 0.0
        for x, y, weight in rows:
            residual = theta * x - y
            gradient += weight * residual * x
            loss += 0.5 * weight * residual**2
        return future(SimpleNamespace(loss=loss, execution_seconds=2.0))

    def optimize(**controls):
        nonlocal theta, updates
        received.append(controls)
        theta -= (
            controls.get("optim", {}).get("lr", 0.125)
            * gradient
            * controls.get("grad_scale", 1)
        )
        updates += 1
        return future(SimpleNamespace(weight=theta, execution_seconds=0.5))

    def step(rows, **controls):
        loss = backward(rows).result().loss
        result = optimize(**controls).result()
        result.loss = loss
        result.execution_seconds = 2.5
        return future(result)

    training = SimpleNamespace(
        step=step, forward_backward=backward, optim_step=optimize
    )
    result, loss, seconds = update(
        training, batch, pieces=pieces, optim=optim, grad_scale=grad_scale
    )
    scale = 1 if grad_scale is None else grad_scale
    residuals = 0.5 * inputs - targets
    expected_gradient = np.dot(weights * inputs, residuals)
    rate = 0.125 if optim is None else optim["lr"]
    assert result.weight == pytest.approx(0.5 - rate * expected_gradient * scale)
    assert loss == pytest.approx(0.5 * np.dot(weights, residuals**2) * scale)
    assert updates == 1
    assert seconds == (2.5 if pieces == 1 else 2 * pieces + 0.5)
    expected_controls = {}
    if optim is not None:
        expected_controls["optim"] = optim
    if grad_scale is not None:
        expected_controls["grad_scale"] = grad_scale
    assert received == [expected_controls]


@pytest.mark.parametrize("pieces", [1, 2, 3])
def test_complete_composed_objective_is_normalized_once(tmp_path, pieces):
    np.arange(97, dtype=np.uint32).tofile(tmp_path / "train.bin")
    (tmp_path / "meta.json").write_text(json.dumps({"vocab_size": 128}))
    source = TokenBatches(tmp_path, 4, 3, normalize=False)
    accumulated = 0.0
    scales = []

    def backward(batch):
        nonlocal accumulated
        # Derivative of theta * (2 * weighted_tokens + 3 * valid_tokens).
        # The secondary objective deliberately ignores primary loss weights.
        weights = sum(float(row.loss_inputs["weights"].sum()) for row in batch)
        positions = sum(len(row.inputs["tokens"]) for row in batch)
        loss = 2 * weights + 3 * positions
        accumulated += loss
        return future(SimpleNamespace(loss=loss, execution_seconds=None))

    def optimize(*, optim, grad_scale):
        scales.append(grad_scale)
        assert optim == {"lr": 0.25}
        return future(
            SimpleNamespace(
                delta=-optim["lr"] * accumulated * grad_scale, execution_seconds=None
            )
        )

    def step(batch, **options):
        loss = backward(batch).result().loss
        result = optimize(**options).result()
        result.loss = loss
        return future(result)

    training = SimpleNamespace(
        step=step, forward_backward=backward, optim_step=optimize
    )
    result, loss, seconds = update(
        training, source[0], pieces=pieces, optim={"lr": 0.25}, grad_scale=1 / 12
    )
    assert seconds is None
    assert loss == 5 and result.delta == -1.25
    assert scales == [1 / 12]
