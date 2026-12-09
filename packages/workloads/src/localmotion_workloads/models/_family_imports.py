"""Resolve earlier public family import paths to the same classes as the catalog."""

import sys
from importlib import import_module
from importlib.machinery import ModuleSpec, PathFinder
from importlib.util import find_spec

from .families import BUILTINS, family, package_name


class _FamilyAlias:
    def __init__(self, target=None, backend=None):
        self.target = target
        self.backend = backend

    def create_module(self, spec):
        return None

    def exec_module(self, module):
        if self.target is not None:
            sys.modules[module.__name__] = import_module(self.target)
        elif self.backend is not None:
            module.Model = family(self.backend).model_class("mlops")


class _FamilyImports:
    """Only previous family packages participate. Backend imports stay lazy."""

    prefix = "localmotion_workloads.models."

    def find_spec(self, fullname, path=None, target=None):
        if path is None or not fullname.startswith(self.prefix):
            return None
        name, _, child = fullname[len(self.prefix) :].partition(".")
        if name not in BUILTINS:
            return None
        if name in {"glm53", "glm53_flash", "inkling2_mini"}:
            if child == "implementations":
                return ModuleSpec(fullname, _FamilyAlias(), is_package=True)
            if child == "implementations.mlops" or child.startswith(
                "implementations.mlops."
            ):
                child = "model" + child.removeprefix("implementations.mlops")
        if name in {"qwen3moe", "qwen35moe", "qwen4moe"}:
            # Each Qwen MoE family declares its backend class in the catalog.
            if child == "implementations":
                return ModuleSpec(fullname, _FamilyAlias(), is_package=True)
            if child == "implementations.mlops":
                return ModuleSpec(fullname, _FamilyAlias(backend=name))
        canonical = ".".join(filter(None, (package_name(name), child)))
        spec = find_spec(canonical)
        if spec is None:
            return None
        return ModuleSpec(
            fullname,
            _FamilyAlias(canonical),
            is_package=spec.submodule_search_locations is not None,
        )


def install():
    # Leave other import finders, including worker import guards, in front.
    sys.meta_path.insert(sys.meta_path.index(PathFinder), _FamilyImports())
