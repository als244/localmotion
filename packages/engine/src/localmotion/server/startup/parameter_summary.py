"""Run CPU model inspection in an admitted child and publish its portable result."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

from localmotion.orchestration.launch.admission import ResourceRequest
from localmotion_client.parameters import MAX_SUMMARY_BYTES, SUMMARY_MEDIA_TYPE
from localmotion_client.protocol.codec import decode, encode
from localmotion_client.protocol.requests import ArtifactRef
from localmotion_client.protocol.setup import TrainingSetup
from localmotion_client.protocol.training import ResolvedTraining

from .model_sources import local_model_source

if TYPE_CHECKING:
    from .configuration import LocalCreationFactory


def publish_summary(
    factory: LocalCreationFactory,
    workload: TrainingSetup | ResolvedTraining,
    owner: str,
    timeout: float,
) -> ArtifactRef:
    settings = local_model_source(workload, factory.model_root)
    with (
        factory.node.reserve(
            ResourceRequest({}, factory.limits.preparation_host_bytes)
        ),
        factory.disk.reserve(MAX_SUMMARY_BYTES + 4096, timeout=0),
        TemporaryDirectory(dir=factory.cache) as directory,
    ):
        result = Path(directory) / "parameters.json"
        try:
            child = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    __name__,
                    str(result),
                    str(factory.cache),
                    *factory.packages,
                ],
                input=encode(settings),
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                env={**factory.environment, "CUDA_VISIBLE_DEVICES": ""},
                timeout=timeout,
            )
        except subprocess.TimeoutExpired as error:
            raise TimeoutError("CPU parameter inspection timed out") from error
        if child.returncode:
            error_path = result.with_suffix(".error")
            detail = (
                error_path.read_text()
                if error_path.exists()
                else f"child exited with status {child.returncode}"
            )
            raise ValueError(f"parameter inspection failed: {detail}")
        with result.open("rb") as source:
            digest = hashlib.file_digest(source, "sha256").hexdigest()
        reference = ArtifactRef(
            f"parameters.{digest}", digest, result.stat().st_size, SUMMARY_MEDIA_TYPE
        )
        with factory.storage.artifacts(owner) as store:
            return store.put(reference, lambda _: result.open("rb"))


if __name__ == "__main__":
    from localmotion import parameter_summary
    from localmotion.checkpoint.file_digest import checksum_cache

    target = Path(sys.argv[1])
    try:
        request = decode(sys.stdin.buffer.read())
        if not isinstance(request, (TrainingSetup, ResolvedTraining)):
            raise TypeError("parameter inspection requires workload settings")
        with checksum_cache(Path(sys.argv[2]) / "source-digests"):
            summary = parameter_summary(request, packages=sys.argv[3:])
        data = json.dumps(
            summary.to_dict(), sort_keys=True, separators=(",", ":")
        ).encode()
        if len(data) > MAX_SUMMARY_BYTES:
            raise ValueError("parameter summary exceeds the service transfer limit")
        target.write_bytes(data)
    except Exception as error:
        target.with_suffix(".error").write_text(str(error)[:1024])
        sys.exit(1)
