"""Logical expert names, historical RNG keys, and loading pre-rename state."""

from functools import cache, partial

# These were the local PyTorch names (and RNG keys) before DP and EP agreed.
_LOCAL_BANKS = {
    "qwen3moe": ("moe", "w13", "w2"),
    "qwen35moe": ("moe", "w13", "w2"),
    "olmoe": ("moe", "w13_experts", "w2_experts"),
    "glm": ("mlp", "w13", "w2"),
}


@cache
def _fields(family, *, old_to_new):
    _, gate_up, down = _LOCAL_BANKS[family]
    local = {
        gate_up: "experts.gate_up_weight",
        down: "experts.down_weight",
        **{
            f"lora_{factor}": f"experts.lora_{factor}"
            for factor in ("gate_up_a", "gate_up_b", "down_a", "down_b")
        },
    }
    if old_to_new:
        if family != "glm":
            local["experts.router_weight"] = "router.weight"
        return local
    return {current: previous for previous, current in local.items()}


def _translate(family, name, *, old_to_new):
    if family not in _LOCAL_BANKS:
        return name
    prefix, marker, leaf = name.partition(f".{_LOCAL_BANKS[family][0]}.")
    if not marker:
        return name
    # A tensor subclass's physical component follows its logical parameter.
    leaf, dot, component = leaf.partition("._")
    field = _fields(family, old_to_new=old_to_new).get(leaf, leaf)
    return prefix + marker + field + dot + component


def current_name(family, name):
    return _translate(family, name, old_to_new=True)


def seed_name(family, name):
    return _translate(family, name, old_to_new=False)


def accept_legacy_state(module, family):
    """Accept older PyTorch state dicts without publishing duplicate parameters."""
    if family in _LOCAL_BANKS:
        module.register_load_state_dict_pre_hook(partial(_load_legacy_fields, family))


def _load_legacy_fields(family, module, state, prefix, *args):
    for old, new in _fields(family, old_to_new=True).items():
        if prefix + old in state and prefix + new not in state:
            state[prefix + new] = state.pop(prefix + old)
