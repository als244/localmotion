"""The spill each Plan leaves for persistent state its run's other operations keep."""

from dataclasses import replace
from types import SimpleNamespace

from engine_tests.offline.test_shared_plans import registered
from localmotion.artifacts.state import StateId
from localmotion.ir import MemoryLocation, ResidencySpec
from localmotion.training.preparation.capture.templates import TemplateUse
from localmotion.training.preparation.planning import reservations as module
from localmotion.training.preparation.planning.reservations import spill_reservations

WEIGHT = StateId("parameter", "weight")
MASTER = StateId("master", "weight")
MOMENT = StateId("optimizer", "weight.exp_avg")
GRADIENT = StateId("gradient", "weight")


def test_reservations_use_local_widths_for_sharded_and_replicated_state():
    source = registered(tied=False)
    source = replace(
        source,
        final_residency=tuple(
            ResidencySpec(a.alias_group_id, MemoryLocation.SPILL)
            for a in source.alias_groups
        ),
        bindings={
            **source.bindings,
            "weight_shards": {"0": {"shard_bytes": 16}},
        },
    )
    assert module._persistent(source, 0).shared == {
        StateId("parameter", "linear.weight"): 16,
        StateId("parameter", "head.weight"): 64,
    }


def test_each_plan_leaves_room_for_what_the_others_keep(monkeypatch):
    held = {
        "step": ({WEIGHT: 10, MASTER: 20, MOMENT: 20}, 0),
        "backward": ({WEIGHT: 10, GRADIENT: 5}, 0),
        "update": ({WEIGHT: 10, GRADIENT: 5, MASTER: 20, MOMENT: 20}, 0),
        "eval-small": ({WEIGHT: 10}, 3),
        "eval-large": ({WEIGHT: 10}, 7),
    }
    monkeypatch.setattr(
        module,
        "_persistent",
        lambda program, rank: module._Persistent(
            held[program][0],
            held[program][1],
            frozenset(key for key in held[program][0] if key.role == "gradient"),
        ),
    )
    kinds = {"step": "step", "backward": "forward_backward", "update": "optim_step"}
    requests = {
        key: SimpleNamespace(rank=0, use=TemplateUse(key, kinds.get(key, "forward"), 1))
        for key in held
    }
    candidates = {
        "step": ("step",),
        "split": ("backward", "update"),
        "small": ("eval-small",),
        "large": ("eval-large",),
    }
    descriptions = {
        "step": {"operation": "step", "batch": 0},
        "split": {"operation": "forward_backward", "batch": 0},
        "small": {"operation": "forward", "batch": 1},
        "large": {"operation": "forward", "batch": 1},
    }
    reserved = spill_reservations(
        requests, candidates, descriptions, lambda use: use.template
    )
    assert reserved == {
        # Gradients are never held while a step runs; the larger evaluation's
        # private 7 bytes are.
        "step": 7,
        # Masters and moments the update keeps, beside the evaluation.
        "backward": 20 + 20 + 7,
        "update": 7,
        # Everything but the weights it holds, gradients included.
        "eval-small": 20 + 20 + 5,
        "eval-large": 20 + 20 + 5,
    }


def test_ranks_reserve_only_for_their_own_plans(monkeypatch):
    monkeypatch.setattr(
        module,
        "_persistent",
        lambda program, rank: module._Persistent(
            {StateId("parameter", program): 8}, 0, frozenset()
        ),
    )
    requests = {
        key: SimpleNamespace(rank=rank, use=TemplateUse(key, "forward", 1))
        for key, rank in (("a0", 0), ("b0", 0), ("a1", 1))
    }
    reserved = spill_reservations(
        requests,
        {"a": ("a0", "a1"), "b": ("b0",)},
        {"a": {"operation": "a", "batch": 0}, "b": {"operation": "b", "batch": 0}},
        lambda use: use.template,
    )
    assert reserved == {"a0": 8, "b0": 8, "a1": 0}


def test_standalone_alternatives_need_no_instantiated_programs():
    use = TemplateUse("capture", "step", 2)
    requests = {key: SimpleNamespace(rank=0, use=use) for key in ("wide", "deep")}

    def unexpected(_):
        raise AssertionError(
            "an alternative of the same operation needs no reservation"
        )

    assert spill_reservations(
        requests,
        {key: (key,) for key in requests},
        {key: {"operation": "step", "batch": 0} for key in requests},
        unexpected,
    ) == {"wide": 0, "deep": 0}


def test_orderings_share_only_their_rank_and_template_persistent_summary(monkeypatch):
    monkeypatch.setattr(
        module,
        "_persistent",
        lambda program, rank: module._Persistent(
            {}, 5 if program == "main" else 9, frozenset()
        ),
    )
    main = TemplateUse("main", "step", 4)
    other = TemplateUse("companion", "forward", 1)
    requests = {
        key: SimpleNamespace(rank=0, use=use)
        for key, use in (("first", main), ("second", main), ("eval", other))
    }
    built = []

    def program(use):
        built.append(use)
        return use.template

    reserved = spill_reservations(
        requests,
        {key: (key,) for key in requests},
        {key: {"operation": req.use.kind, "batch": 0} for key, req in requests.items()},
        program,
    )
    assert reserved == {"first": 9, "second": 9, "eval": 5}
    assert len(built) == 2
    assert set(built) == {main, other}
