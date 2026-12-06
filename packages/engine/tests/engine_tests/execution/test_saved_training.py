"""Numerical training/resume through the public phases and independent workers."""

import copy
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from engine_tests.build.test_training import Network, objective
from engine_tests.execution._oracle import optimizer_values
from engine_tests.execution.test_chunked_saved_plan import _verify_saved
from localmotion import (
    CommunicationInfo,
    MemoryBudgets,
    apply_measurements,
    build_forward_backward,
    build_step,
    measure_computation,
    plan_program,
)
from localmotion.pytorch.trainable import select_trainable


class _LoopLayer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.randn(8, 8) / 4)

    def forward(self, x):
        return (x @ self.weight).tanh()


class _LoopedModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.frozen = _LoopLayer()
        self.cell = _LoopLayer()
        self.cell.tied = self.cell.weight
        select_trainable(self, ["cell.tied"])

    def forward(self, x):
        for _ in range(3):
            x = self.cell(self.frozen(x))
        return x


@pytest.mark.cuda
@pytest.mark.parametrize("kind", ["forward_backward", "step"])
def test_looped_shared_weight_with_interleaved_frozen_stages_matches_eager(
    tmp_path, kind
):
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    torch.manual_seed(812)
    model = _LoopedModel()
    with torch.device("meta"):
        template = _LoopedModel()
    examples = [((torch.randn(4, 8),), {"labels": torch.randn(4, 8)}) for _ in range(2)]
    if kind == "step":
        program = build_step(
            template,
            optimizer=torch.optim.AdamW(template.parameters(), foreach=False),
            objective=objective,
            example_calls=examples,
        )
        assert {
            row["name"]
            for row in program.bindings["optimizer_bindings"]
            if row["role"] == "state"
        } == {
            f"optimizer.cell.weight.{name}"
            for name in ("exp_avg", "exp_avg_sq", "step")
        }
    else:
        program = build_forward_backward(
            template, objective=objective, example_calls=examples
        )
    registrations = {row["name"]: row for row in program.bindings["registrations"]}
    tied_id = registrations["cell.weight"]["object_id"]
    assert registrations["cell.tied"]["object_id"] == tied_id
    assert not registrations["frozen.weight"]["trainable"]
    (gradient,) = program.bindings["gradients"]
    assert gradient["parameter_object_id"] == tied_id
    for stages in program.bindings["training_templates"]:
        assert len(stages) == 6
        (prefix,) = stages[0]
        assert prefix["variant"] == "forward" and not prefix["saved_aliases"]
        assert "backward" not in prefix
        for index in (2, 4):
            assert {form["variant"] for form in stages[index]} == {"save", "recompute"}
        for index, forms in enumerate(stages[1:], 1):
            for form in forms:
                destinations = {
                    slot["object_id"] for slot in form["backward"]["contributions"]
                }
                assert (gradient["gradient_object_id"] in destinations) == (
                    index in (1, 3, 5)
                )

    # The cold worker compares the traced tasks with the Plan and each result
    # with eager PyTorch, including accumulated gradients or three AdamW updates.
    _verify_saved(program, model, examples, kind, tmp_path)


@pytest.mark.cuda
def test_saved_updates_and_cold_resume_match_independent_eager_loop(tmp_path):
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    torch.manual_seed(91)
    model = Network(tied=True)
    initial = copy.deepcopy(model.state_dict())
    examples = [
        [((torch.randn(4, 8),), {"labels": torch.randn(4, 8)}) for _ in range(2)]
        for _ in range(6)
    ]
    rates = [0.001 / (1 + index) for index in range(6)]
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=torch.tensor(rates[0]), foreach=False
    )
    losses = []
    for rate, inputs in zip(rates, examples, strict=True):
        optimizer.param_groups[0]["lr"].fill_(rate)
        optimizer.zero_grad(set_to_none=True)
        outputs = [objective(model, *args, **kwargs)[0] for args, kwargs in inputs]
        losses.append([loss.item() for loss in outputs])
        for loss in outputs:
            loss.backward()
        optimizer.step()
    final = {
        **dict(model.named_parameters()),
        **optimizer_values(model, optimizer),
        "optimizer_group.0.lr": optimizer.param_groups[0]["lr"].clone(),
    }
    torch.save(
        dict(
            initial=initial,
            examples=examples,
            rates=rates,
            losses=losses,
            final={name: value.detach().clone() for name, value in final.items()},
        ),
        tmp_path / "oracle.pt",
    )
    with torch.device("meta"):
        template = Network(tied=True)
    program = build_step(
        template,
        optimizer=torch.optim.AdamW(
            template.parameters(), lr=torch.tensor(rates[0]), foreach=False
        ),
        objective=objective,
        example_args=examples[0][0][0],
        example_kwargs=examples[0][0][1],
        num_examples=2,
    )
    measurements = measure_computation(
        program, warmup_seconds=0.001, measure_seconds=0.002
    )
    plan = plan_program(
        apply_measurements(program, measurements),
        memory_budgets=MemoryBudgets(2 << 30, 64 << 20),
        communication_info=CommunicationInfo(
            fetch_bytes_per_second=1e10, evict_bytes_per_second=1e10
        ),
    )
    plan.save(tmp_path / "plan.lm")
    for mode in ("whole", "part", "resume"):
        worker = subprocess.run(
            [
                sys.executable,
                *(["-S"] if sys.flags.no_site else []),
                str(Path(__file__).with_name("_training_resume.py")),
                str(tmp_path),
                mode,
            ],
            env={
                **os.environ,
                "TORCHINDUCTOR_CACHE_DIR": str(tmp_path / "empty-inductor"),
                "TRITON_CACHE_DIR": str(tmp_path / "empty-triton"),
            },
            capture_output=True,
            text=True,
            timeout=180,
        )
        assert worker.returncode == 0, worker.stdout + worker.stderr
        assert "Qualified saved training " + mode in worker.stdout
