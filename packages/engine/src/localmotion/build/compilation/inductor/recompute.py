"""Attach forward provenance to the actual launches after Inductor fusion."""

from __future__ import annotations

import operator
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any
from unittest.mock import patch

import torch
from torch._inductor.codegen import wrapper
from torch._inductor.virtualized import V

from localmotion.pytorch.capture.source import replay_of

_EXTERNAL = (
    wrapper.ExternKernelAllocLine,
    wrapper.ExternKernelOutLine,
    wrapper.ExternKernelMultiOutLine,
)
_LAUNCH = (
    *_EXTERNAL,
    wrapper.KernelCallLine,
    wrapper.IndexPutFallbackLine,
    wrapper.ScatterFallbackLine,
)


def _classification(line: Any) -> str:
    # Extern calls may inherit the origins of *already materialized* operands
    # (e.g. a matmul reading a recomputed activation). Only its actual call
    # counts. A generated kernel, on the other hand, can fuse many operations.
    if isinstance(line, _EXTERNAL):
        # FallbackKernel often leaves get_origin_node() unset. Inductor
        # records the calling FX node separately when it creates the kernel.
        nodes = [getattr(line.node, "fx_node", None) or line.node.get_origin_node()]
    else:
        current = getattr(V.graph.scheduler, "current_node", None)
        nodes = [
            node
            for sched in (current.get_nodes() if current is not None else ())
            if sched.node is not None
            for node in sched.node.get_origins()
        ]
    phases = {
        # AOT can insert destination writes after tracing the derivative.
        # They may fuse with a replay but are never themselves replay.
        False
        if node.meta.get("partitioner_tag") == "must_be_in_backward"
        else replay_of(node)
        for node in nodes
        if node is not None
        and node.op == "call_function"
        and node.target is not operator.getitem
        and not (
            isinstance(node.target, torch._ops.OpOverload)
            and not node.target._schema.is_mutable
            and any(ret.alias_info is not None for ret in node.target._schema.returns)
        )
    }
    if True in phases and False in phases:
        return "mixed"
    if not phases or None in phases:
        return "unknown"
    return "recompute" if True in phases else "backward"


@contextmanager
def annotate_launches(enabled: bool) -> Iterator[None]:
    """Bracket consecutive calls of one kind without introducing graph breaks.

    The caller holds the lowering lock. Observe the active scheduler node
    while emitting each line, then add markers *after* memory planning. The
    generated wrapper has one context lookup and no events outside tracing.
    """
    if not enabled:
        yield
        return
    owner = threading.get_ident()
    cls = wrapper.PythonWrapperCodegen
    write: Any = cls.writeline
    passes = cls.run_wrapper_ir_passes
    kinds: dict[int, str] = {}
    originals: list[tuple[Any, list[Any]]] = []

    def remember(self: Any, line: Any) -> None:
        if threading.get_ident() == owner and isinstance(line, _LAUNCH):
            kinds[id(line)] = _classification(line)
        write(self, line)

    def annotate(self: Any, is_inference: bool) -> None:
        passes(self, is_inference)
        if threading.get_ident() != owner:
            return
        launches = [
            (i, kinds.get(id(line), "unknown"))
            for i, line in enumerate(self.lines)
            if isinstance(line, _LAUNCH)
        ]
        if not launches:
            return
        self.imports.writeline(
            "from localmotion.diagnostics.recompute import active as _lm_trace"
        )
        changes: dict[int, str] = {}
        previous = ""
        for i, phase in launches:
            if phase != previous:
                changes[i] = phase
                previous = phase
        if previous != "backward":
            changes[launches[-1][0] + 1] = "backward"
        # Keep the scheduled IR intact for allocation certification. Only
        # the generated Python wrapper contains these non-allocating guards.
        originals.append((self, self.lines))
        self.lines = list(self.lines)
        for i, phase in reversed(changes.items()):
            check = (
                "(_lm_work := _lm_trace.get())" if i == launches[0][0] else "_lm_work"
            )
            self.lines.insert(i, f"if {check} is not None: _lm_work({phase!r})")

    with (
        patch.object(cls, "writeline", remember),
        patch.object(cls, "run_wrapper_ir_passes", annotate),
    ):
        try:
            yield
        finally:
            for code, lines in reversed(originals):
                code.lines = lines
