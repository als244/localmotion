"""Bad local input or invocation choices fail on every worker before dispatch."""

from datetime import timedelta
from types import SimpleNamespace


def check_trace_setup_failure(rank, context):
    from unittest.mock import Mock, patch

    import pytest

    from localmotion.execution.executor import Executor

    plan = SimpleNamespace(
        schedule=SimpleNamespace(initial_residency=()),
        program=SimpleNamespace(bindings={"kind": "step", "num_examples": 0}),
    )
    path = SimpleNamespace(
        plan=plan,
        storage=SimpleNamespace(plan=plan),
        controls=Mock(),
        bridge=Mock(),
        numerical_contracts=(),
    )
    executor = SimpleNamespace(
        synchronize=lambda: None,
        parameter_norms=False,
        _independent=set(),
        _distributed=context,
        _initialized=True,
        _paths=(path,),
        _gradients_held=False,
    )
    with patch("localmotion.execution.executor.InvocationTrace", autospec=True) as make:
        trace = make.return_value
        trace.timing = Mock()
        if rank == 1:
            trace.prepare.side_effect = RuntimeError("recorder allocation failed")
        with pytest.raises(RuntimeError, match="worker 1: recorder allocation failed"):
            Executor.run(executor, runtime_trace=True)
        trace.prepare.assert_called_once_with()
        trace.start.assert_not_called()
        trace.timing.release.assert_called_once_with()


def worker(rank, rendezvous):
    import pytest
    import torch.distributed as dist

    from localmotion.communication.binding.groups import GroupBindings
    from localmotion.execution.distributed.checks import check_invocation, coordinated

    dist.init_process_group(
        "gloo",
        init_method=rendezvous,
        world_size=2,
        rank=rank,
        timeout=timedelta(seconds=20),
    )
    groups = None
    try:
        groups = GroupBindings(
            identity="preflight",
            groups=[(1, 0)],
            rank_map={0: 1, 1: 0},
            topology={},
            backend="gloo",
        )
        context = SimpleNamespace(groups=groups)
        with pytest.raises(ValueError, match="different Plans"):
            check_invocation(context, "evaluation" if rank else None, False)
        with pytest.raises(ValueError, match="accumulation modes"):
            check_invocation(context, None, bool(rank))

        def prepare_inputs():
            if rank == 1:
                raise ValueError("incorrect local input shape")
            return "ready"

        with pytest.raises(
            RuntimeError, match="worker 1: incorrect local input shape"
        ) as failure:
            coordinated(context, prepare_inputs)
        if rank == 1:
            assert isinstance(failure.value.__cause__, ValueError)
        # Recoverable validation errors leave the control group usable.
        check_invocation(context, None, False)
        with pytest.raises(ValueError, match="observations"):
            check_invocation(context, None, False, bool(rank))
        assert coordinated(context, lambda: rank) == rank
        check_trace_setup_failure(rank, context)
    finally:
        if groups is not None:
            groups.close()
        dist.destroy_process_group()


def test_preflight_failures_are_coordinated(tmp_path):
    import torch.multiprocessing as mp

    mp.spawn(worker, args=((tmp_path / "rendezvous").as_uri(),), nprocs=2, join=True)
