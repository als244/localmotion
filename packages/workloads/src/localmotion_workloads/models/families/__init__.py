"""The single list of supplied families; metadata stays beside each model."""

from importlib import import_module

from localmotion_workloads.models.registration import Family

_PACKAGES = {
    "llama3": "llama3",
    "qwen3": "qwen.qwen3",
    "qwen35": "qwen.qwen35",
    "olmoe": "olmoe",
    "qwen3moe": "qwen.qwen3moe",
    "qwen35moe": "qwen.qwen35moe",
    "qwen4moe": "qwen.qwen4moe",
    "glm53": "glm.glm53",
    "glm53_flash": "glm.glm53_flash",
    "inkling2_mini": "inkling2_mini",
    "regression": "regression",
}

BUILTINS = tuple(_PACKAGES)


def package_name(name: str) -> str:
    """Python package that owns a registered family."""
    try:
        return f"{__name__}.{_PACKAGES[name]}"
    except KeyError as error:
        raise ValueError(f"unknown model family: {name!r}") from error


def source_directory(name: str) -> str:
    return package_name(name).removeprefix("localmotion_workloads.").replace(".", "/")


def family_module(name: str, module: str):
    return import_module(f"{package_name(name)}.{module}")


def family(name: str) -> Family:
    result = family_module(name, "registration").FAMILY
    if result.name != name:
        raise ValueError(f"family registration name differs from its package: {name}")
    return result


def families() -> tuple[Family, ...]:
    return tuple(family(name) for name in BUILTINS)


def checkpoint_families(*, training: bool = False) -> dict[str, Family]:
    result = {}
    for item in families():
        if training and item.training is None:
            continue
        for kind in item.checkpoint_types:
            if kind in result:
                raise ValueError(f"checkpoint model_type registered twice: {kind!r}")
            result[kind] = item
    return result
