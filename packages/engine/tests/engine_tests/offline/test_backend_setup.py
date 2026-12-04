"""Workers share a backend setup; what names a node's own network path is its own."""

from types import SimpleNamespace

import pytest

from localmotion.communication.binding import backend as module
from localmotion.communication.requests import CollectiveRequest
from localmotion.execution.distributed import worker as distributed_worker


class Group:
    logical_rank = 0

    def __init__(self, rows):
        self.rows = rows

    def for_members(self, ranks):
        return ranks

    def check(self, failure):
        if failure:
            raise ValueError(failure)

    def gather(self, local):
        return self.rows


def record(**environment):
    return {
        "groups": {"0,1": {"backend": "nccl"}},
        "nccl_version": [2, 29, 7],
        "environment": {"NCCL_PROTO": "simple", **environment},
        "config_files": {},
    }


def test_each_nodes_network_settings_are_its_own(monkeypatch):
    monkeypatch.setattr(
        module, "backend_setup", lambda groups, device_ordinal=None: record()
    )
    requests = (CollectiveRequest("reduce_scatter", (0, 1), 64, "torch.float32"),)
    rows = [
        record(
            NCCL_SOCKET_IFNAME="enp114s0f1np1", NCCL_DEBUG="WARN", NCCL_HOME="/opt/nccl"
        ),
        record(NCCL_SOCKET_IFNAME="enp4s0f0np0", NCCL_DEBUG="WARN"),
    ]
    setup = module.shared_backend_setup(Group(rows), requests, device_ordinal=None)
    assert setup["environment"] == {"NCCL_PROTO": "simple"}
    assert setup["local_environment"] == [
        {
            "NCCL_SOCKET_IFNAME": "enp114s0f1np1",
            "NCCL_DEBUG": "WARN",
            "NCCL_HOME": "/opt/nccl",
        },
        {"NCCL_SOCKET_IFNAME": "enp4s0f0np0", "NCCL_DEBUG": "WARN"},
    ]
    assert setup["groups"] == {"0,1": {"backend": "nccl"}}
    rows[1]["environment"]["NCCL_PROTO"] = "ll"
    with pytest.raises(ValueError, match=r"backend setups: environment: .*simple.*ll"):
        module.shared_backend_setup(Group(rows), requests, device_ordinal=None)


def calibrated(setup):
    return SimpleNamespace(
        program=None,
        communication_info=SimpleNamespace(metadata={"backend_setup": setup}),
    )


def test_a_plan_without_collectives_takes_no_backend_setup(monkeypatch, caplog):
    backend = {"nccl_version": [2, 29, 7], "groups": {"0,1": {"backend": "nccl"}}}
    requests = []
    monkeypatch.setattr(
        distributed_worker, "collective_requests", lambda program, collectives: requests
    )

    groups = SimpleNamespace(logical_rank=0, gather=lambda report: [report])

    def check(expected):
        distributed_worker.check_backend_calibration(
            backend, [calibrated(expected)], groups
        )

    check({})
    requests.append(CollectiveRequest("all_gather", (0, 1), 64, "torch.bfloat16"))
    check(backend)
    for incompatible in (
        {},
        {**backend, "nccl_version": [2, 28, 0]},
        {**backend, "groups": {"1,0": {"backend": "nccl"}}},
        {**backend, "groups": {"0,1": {"backend": "gloo"}}},
        {**backend, "environment": {"TORCH_NCCL_ASYNC_ERROR_HANDLING": "1"}},
    ):
        with pytest.raises(RuntimeError, match="differs from the saved calibration"):
            check(incompatible)
    assert not caplog.records


@pytest.mark.parametrize("rank", [0, 1])
def test_execution_warns_once_for_changed_collective_tuning(rank, caplog):
    saved = record()
    live = record(NCCL_CTA_POLICY="ZERO", NCCL_MIN_CTAS="4")
    live["groups"]["0,1"]["config"] = {"max_ctas": 8}
    # Another named Plan requires this communicator, but this one doesn't.
    live["groups"]["0,2"] = {"backend": "nccl"}
    groups = SimpleNamespace(logical_rank=rank, gather=lambda report: [report, report])
    plans = [calibrated(saved), calibrated(saved)]
    distributed_worker.check_backend_calibration(live, plans, groups)
    assert len(caplog.records) == (1 if rank == 0 else 0)
    if rank == 0:
        message = caplog.records[0].getMessage()
        assert message.count("NCCL_CTA_POLICY (saved <unset>, live ZERO)") == 1
        assert "NCCL_MIN_CTAS" in message and "max_ctas in group 0,1" in message
    assert live["environment"]["NCCL_CTA_POLICY"] == "ZERO"
    assert live["groups"]["0,1"]["config"] == {"max_ctas": 8}
    assert saved == record()


def test_incompatible_peer_rejects_even_with_a_local_tuning_change(caplog):
    groups = SimpleNamespace(logical_rank=0, gather=lambda report: [report, None])
    with pytest.raises(RuntimeError, match=r"saved calibration on workers \[1\]"):
        distributed_worker.check_backend_calibration(
            record(NCCL_CTA_POLICY="ZERO"), [calibrated(record())], groups
        )
    assert not caplog.records
