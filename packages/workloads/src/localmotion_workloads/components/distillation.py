"""Sparse teacher targets aligned to the student's next-token positions."""

from dataclasses import dataclass
from functools import partial
from math import isfinite

from localmotion.training.components import ObjectiveComponent
from localmotion_client.protocol.components import OutputSet, Participation
from localmotion_client.protocol.inputs import InputSchema, TensorField

from . import token
from .source import component_source
from .token_evaluation import evaluation


@dataclass(frozen=True)
class Config(token.TokenConfig):
    top_k: int
    temperature: float = 1.0
    mode: str = "forward_kl"

    def __post_init__(self):
        super().__post_init__()
        if type(self.top_k) is not int or not 1 <= self.top_k <= self.vocab_size:
            raise ValueError("top_k must be between 1 and the vocabulary size")
        if (
            type(self.temperature) not in (int, float)
            or not isfinite(self.temperature)
            or self.temperature <= 0
        ):
            raise ValueError("temperature must be positive and finite")
        if self.mode not in ("forward_kl", "soft_ce"):
            raise ValueError("mode must be forward_kl or soft_ce")


def fields(config):
    _, mask, weights = token.fields(config, policy=False).fields
    geometry = dict(
        shape=(config.alignment, config.top_k),
        batching=config.batching,
        pack_axis=mask.pack_axis,
    )
    return InputSchema(
        [
            TensorField(
                ("target_ids",),
                "int32",
                minimum=0,
                maximum=config.vocab_size - 1,
                **geometry,
            ),
            TensorField(("target_probs",), "float32", minimum=0, maximum=1, **geometry),
            mask,
            weights,
        ]
    )


def outputs(config):
    return {
        "metrics": OutputSet(
            model_inputs=config.model_inputs,
            loss_inputs=tuple(f.path for f in fields(config).fields),
            metrics={"loss_sum": "sum", "valid_tokens": "sum"},
        )
    }


def compute(evaluated, inputs, loss_inputs, loss_params, *, config):
    from localmotion.pytorch.contracts import ObjectiveResult
    from localmotion_workloads.objectives.distillation import distill

    if "head" not in evaluated:
        raise ValueError("kl_distill needs a decoder exposing its vocabulary head")
    mask = loss_inputs["loss_mask"] & (loss_inputs["target_probs"].sum(-1) > 0)
    loss = distill(
        evaluated["head_hidden"],
        evaluated["head"],
        loss_inputs["target_ids"],
        loss_inputs["target_probs"],
        mask,
        loss_inputs["weights"],
        config.temperature,
        config.mode,
    )
    return ObjectiveResult(
        loss, {"loss_sum": loss.detach(), "valid_tokens": mask.sum()}
    )


def bind(config, key):
    return partial(compute, config=config)


def evaluate(config, key):
    return evaluation({})


def register(registry):
    registry.add_objective(
        ObjectiveComponent(
            "localmotion/kl_distill@1",
            compute,
            fields,
            config=Config,
            configure=token.configure,
            outputs=outputs,
            bind=bind,
            evaluate=evaluate,
            requires=("target_logprobs",),
            participation=Participation(("loss_mask",)),
            rank_independent_capture=True,
            padding_safe=True,
            # Chunk size, temporary geometry and gradient outputs are all fixed by
            # shapes and build options. No tensor values select paths or allocations.
            allocation_invariants={
                "torch.ops.localmotion_models.sparse_teacher_head.default": (
                    "localmotion/sparse-teacher-head@1"
                )
            },
        ),
        source=component_source(
            (
                "components/distillation.py",
                "components/token.py",
                "components/token_evaluation.py",
                "objectives/distillation.py",
            ),
            providers=("mlops",),
        ),
    )
