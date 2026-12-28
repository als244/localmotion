"""Removal is opt-in, ownership-checked and durable across crash windows."""

import io
from dataclasses import replace

import pytest

from engine_tests.server.test_artifacts import reference, store
from engine_tests.server.test_checkpoints import boundary, stream_rank, workers
from engine_tests.server.test_http import TOKEN, endpoint
from engine_tests.server.test_service_client import address
from localmotion.server.checkpoints import publish_checkpoint
from localmotion.server.startup.checkpoint import read_saved_manifest
from localmotion_client import ServiceClient
from localmotion_client.buffers import BufferBudget
from localmotion_client.protocol.codec import encode


def save(artifacts, request="first", *, count=2):
    info = boundary(artifacts, request=request, count=count)
    executors, ranks = workers(info)
    return publish_checkpoint(
        artifacts,
        info,
        ranks,
        lambda rank, sink: stream_rank(executors[rank.rank], info, sink),
        name="latest",
    )


def test_named_128_rank_checkpoint_publishes_and_reclaims_atomically(tmp_path):
    memory = BufferBudget(32 << 20, 10)

    def reopen():
        return store(tmp_path, memory=memory, max_artifacts=256)

    with reopen() as artifacts:
        saved = save(artifacts, count=128)
        before = artifacts.used
        # The manifest and 128 archives cross the store's 128-entry page.
        assert before[1] == 2 + 129
        with pytest.raises(ValueError, match="publication bound"):
            save(artifacts, "too-large", count=129)
        assert artifacts.used == before
    with reopen() as artifacts:
        assert artifacts.resolve_alias("session", "run", "latest") == saved
        preview = artifacts.remove_generation(saved, dry_run=True)
        assert artifacts.used == before
        assert artifacts.remove_generation(saved, dry_run=False) == preview
    with reopen() as recovered:
        assert recovered.used == (before[0] - preview, 2)
        assert recovered.resolve_alias("session", "run", "latest") is None
        assert recovered.remove_generation(saved, dry_run=False) == 0


def test_preview_then_remove_generation_and_recover(tmp_path):
    with store(tmp_path) as artifacts:
        old = save(artifacts)
        new = save(artifacts, "second")
        before = artifacts.used
        size = artifacts.remove_generation(old, dry_run=True)
        assert size > old.size_bytes and artifacts.used == before
        with artifacts.open(old), pytest.raises(RuntimeError):
            artifacts.remove_generation(old, dry_run=False)
        assert artifacts.remove_generation(old, dry_run=False) == size
        assert artifacts.used == (before[0] - size, before[1] - 3)
    with store(tmp_path) as recovered:
        assert recovered.get(old.id) is None
        assert recovered.remove_generation(old, dry_run=False) == 0
        assert recovered.resolve_alias("session", "run", "latest") == new
        assert recovered.get("plans") and recovered.get("configuration")
        with pytest.raises(ValueError, match="different content"):
            recovered.put(reference(b"bad", old.id), lambda _: io.BytesIO(b"bad"))
        recovered.remove_generation(new, dry_run=False)
        assert recovered.resolve_alias("session", "run", "latest") is None


def test_commit_then_crash_before_unlink(tmp_path, monkeypatch):
    with store(tmp_path) as artifacts:
        ref = save(artifacts)

        def interrupt(_):
            raise OSError("interrupt")

        monkeypatch.setattr(artifacts, "_forget", interrupt)
        with pytest.raises(OSError, match="interrupt"):
            artifacts.remove_generation(ref, dry_run=False)
    with store(tmp_path) as recovered:
        assert recovered.used[1] == 2
        assert len(list((tmp_path / "artifacts" / "data").iterdir())) == 2


def test_retained_manifest_shares_rank_payloads(tmp_path):
    with store(tmp_path) as artifacts:
        ref = save(artifacts)
        with artifacts.open(ref) as fd:
            saved = read_saved_manifest(ref, fd)
        data = encode(replace(saved, info=replace(saved.info, request_id="other")))
        other = replace(reference(data, "also"), media_type=ref.media_type)
        artifacts.put(other, lambda _: io.BytesIO(data))
        assert artifacts.remove_generation(ref, dry_run=False) == ref.size_bytes
        assert all(artifacts.get(row.archive.id) == row.archive for row in saved.ranks)
        assert artifacts.remove_generation(other, dry_run=False) > other.size_bytes


def test_handle_delete_requires_exact_reference(tmp_path):
    with (
        endpoint(tmp_path) as http,
        ServiceClient(address(http.client), token=TOKEN) as service,
    ):
        http.service.maintain_artifacts = http.service.artifacts
        ref = save(http.artifacts)
        handle = service.artifact(ref)
        size = handle.delete(dry_run=True).result(5)
        assert size > ref.size_bytes and http.artifacts.get(ref.id) == ref
        assert handle.delete().result(5) == size
        assert handle.delete().result(5) == 0


def test_blocked_by_retained_conversion_and_immutable_retry(tmp_path):
    from localmotion_client.protocol.checkpoints import CheckpointConversion

    with store(tmp_path) as artifacts:
        ref = save(artifacts)
        with artifacts.open(ref) as fd:
            saved = read_saved_manifest(ref, fd)
        info = replace(
            saved.info,
            request_id="second",
            conversion=CheckpointConversion(ref, saved.info.plans, "b" * 64),
        )
        data = encode(replace(saved, info=info))
        other = replace(reference(data, "next"), media_type=ref.media_type)
        artifacts.put(other, lambda _: io.BytesIO(data))
        with pytest.raises(RuntimeError, match="required"):
            artifacts.remove_generation(ref, dry_run=False)
        assert artifacts.get(ref.id) == ref
        with pytest.raises(KeyError):
            artifacts.remove_generation(replace(ref, sha256="1" * 64), dry_run=False)
