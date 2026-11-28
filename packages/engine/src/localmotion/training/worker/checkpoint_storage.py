"""Storage dependency supplied by deployment, not imported by training workers."""

from collections.abc import Callable, Sequence
from contextlib import AbstractContextManager
from typing import BinaryIO, Protocol

from localmotion.orchestration.launch.publication import OutputWriter
from localmotion.training.session.checkpoint import ResolvedCheckpoint
from localmotion.training.session.prepared import PreparedCall
from localmotion.training.session.state import Transition
from localmotion_client.protocol.checkpoints import SaveInfo
from localmotion_client.protocol.requests import ArtifactRef

from .checkpoint_records import RankSave, RankSaved


class CheckpointFiles(Protocol):
    @property
    def references(self) -> tuple[ArtifactRef, ...]: ...

    def commit(self) -> tuple[ArtifactRef, ...]: ...

    def close(self) -> None: ...


class CheckpointStorage(Protocol):
    def restored(self, source: ResolvedCheckpoint) -> None: ...

    def open(self, reference: ArtifactRef) -> AbstractContextManager[BinaryIO]: ...

    def describe(
        self, call: PreparedCall, transition: Transition
    ) -> SaveInfo: ...

    def stage(
        self,
        info: SaveInfo,
        ranks: Sequence[RankSave],
        write: Callable[[RankSave, OutputWriter], RankSaved],
        *,
        name: str | None,
    ) -> CheckpointFiles: ...
