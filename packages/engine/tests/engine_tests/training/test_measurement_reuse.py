"""Only exact compatible measurements enter a new preparation job."""

import hashlib
import io
import json
import zipfile
from dataclasses import replace

import pytest

from engine_tests.training.test_measurement_export import measured as measured
from engine_tests.training.test_setup_resolution import installed
from localmotion.artifacts.collection import MEASUREMENT_FORMAT, PhaseCollection
from localmotion.training.preparation.artifacts.measurement_export import (
    export_measurements,
)
from localmotion.training.preparation.artifacts.measurement_reuse import (
    REUSE_NAME,
    require_staged_reuse,
    stage_measurements,
)
from localmotion.training.preparation.capture.templates import capture_inventory
from localmotion.training.preparation.configuration.layouts import prepare_layouts
from localmotion.training.preparation.phases import job
from localmotion.training.preparation.setup import resolve_training
from localmotion_client import Memory
from localmotion_client.protocol.preparation import PREPARATION_MEDIA_TYPE
from localmotion_client.protocol.requests import ArtifactRef

CONTEXT = {"server_incarnation": "current", "devices": ["gpu0"]}
REUSE = {"measurements": {"session_id": "source", "run_id": "measurement"}}


def reference(body):
    return ArtifactRef(
        "measurements",
        hashlib.sha256(body).hexdigest(),
        len(body),
        PREPARATION_MEDIA_TYPE,
    )


@pytest.fixture
def exported(measured, tmp_path):
    root, inv = measured
    path = export_measurements(
        root,
        tmp_path / "original.zip",
        context=CONTEXT,
        max_disk_bytes=8 << 20,
        max_files=128,
    )
    body = path.read_bytes()
    return inv, body, reference(body)


def target(inv, path, *, change=lambda config: config):
    config = change(inv.layouts.setup.config)
    config = replace(config, preparation=replace(config.preparation, reuse=REUSE))
    inv = capture_inventory(
        prepare_layouts(resolve_training(installed(), config=config))
    )
    path.mkdir()
    job.PreparationJob((), config).save(path / job.JOB_NAME)
    return inv


def stage(exported, root, inv, **overrides):
    _, body, ref = exported
    return stage_measurements(
        io.BytesIO(body),
        ref,
        root,
        inv,
        **{
            "context": CONTEXT,
            "max_disk_bytes": 8 << 20,
            "max_files": 128,
            **overrides,
        },
    )


@pytest.mark.parametrize("duplicate", [False, True])
def test_legacy_stage_names_preserve_files_and_reject_ambiguous_exports(
    exported, tmp_path, duplicate
):
    original, body, _ = exported
    with zipfile.ZipFile(io.BytesIO(body)) as archive:
        members = {name: archive.read(name) for name in archive.namelist()}
    manifest = json.loads(members["manifest.json"])
    for key, capture in manifest["captures"].items():
        names = capture["files"]
        current = names["measured"]
        previous = f"profiled/{key}.lm"
        names["profiled"] = previous
        for index in ("files", "parts"):
            manifest[index][previous] = manifest[index][current]
            if not duplicate:
                del manifest[index][current]
        if not duplicate:
            del names["measured"]
    members["manifest.json"] = json.dumps(manifest).encode()
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w") as archive:
        for name, data in members.items():
            archive.writestr(name, data)
    legacy = output.getvalue()
    root = tmp_path / "target"
    inv = target(original, root)
    source = (original, legacy, reference(legacy))
    if duplicate:
        with pytest.raises(ValueError, match="duplicated"):
            stage(source, root, inv)
        assert not (root / REUSE_NAME).exists()
        return
    receipt = stage(source, root, inv)
    assert receipt["calibration_reused"]
    for key in inv.templates:
        path = f"measured/{key}.lm"
        checksum = hashlib.sha256((root / path).read_bytes()).hexdigest()
        assert checksum == manifest["files"][f"profiled/{key}.lm"]["sha256"]
        assert receipt["files"][path]["sha256"] == checksum


def test_budget_changes_reuse_all_measured_cases_with_original_bytes(
    exported, tmp_path
):
    original, body, ref = exported
    root = tmp_path / "target"
    inv = target(original, root, change=lambda c: replace(c, memory=Memory(3, 2)))
    assert inv.templates.keys() == original.templates.keys()
    receipt = stage(exported, root, inv)
    assert receipt["calibration_reused"] and receipt["source"] == ref.to_dict()
    assert len(receipt["files"]) == 4 * len(inv.templates)
    with zipfile.ZipFile(io.BytesIO(body)) as archive:
        logical = PhaseCollection(archive, kind=MEASUREMENT_FORMAT, max_files=128)
        for name in receipt["files"]:
            with logical.open(name) as member:
                assert (root / name).read_bytes() == member.read()
    require_staged_reuse(root, inv.layouts.setup.config)
    _, _, restored = job.load_job(root)
    assert restored.templates.keys() == inv.templates.keys()
    # A chained export preserves the exact reuse provenance and original files.
    export_measurements(
        root, tmp_path / "reexport.zip", max_disk_bytes=8 << 20, max_files=128
    )
    with zipfile.ZipFile(tmp_path / "reexport.zip") as archive:
        logical = PhaseCollection(archive, kind=MEASUREMENT_FORMAT, max_files=128)
        with logical.open(REUSE_NAME) as member:
            assert json.load(member) == receipt


@pytest.mark.parametrize("change", ["measurement", "headroom", "placement", "subset"])
def test_changed_policy_or_assignment_only_reuses_compatible_phases(
    exported, tmp_path, change
):
    original, _, _ = exported
    root = tmp_path / "target"

    def changed(config):
        prep = config.preparation
        if change == "measurement":
            prep = replace(
                prep, measurement=replace(prep.measurement, measurement_seconds=0.5)
            )
        if change == "headroom":
            prep = replace(prep, external_headroom_bytes=768 << 20)
        if change == "subset":
            prep = replace(prep, cases=prep.cases[-1:])
        return replace(config, preparation=prep)

    inv = target(original, root, change=changed)
    receipt = stage(
        exported,
        root,
        inv,
        context={**CONTEXT, "devices": ["gpu1"]} if change == "placement" else CONTEXT,
    )
    assert not receipt["calibration_reused"]
    assert {name.split("/")[0] for name in receipt["files"]} == (
        {"programs"}
        if change in {"measurement", "headroom"}
        else {"programs", "measured"}
    )
    assert {
        name.split("/")[1].removesuffix(".lm") for name in receipt["files"]
    } == inv.templates.keys()
    assert not (root / "calibrated").exists()


@pytest.mark.parametrize(
    "damage", ["checksum", "member", "file_hash", "duplicate", "quota"]
)
def test_invalid_or_unbounded_exports_cannot_complete_staging(
    exported, tmp_path, damage
):
    original, body, ref = exported
    root = tmp_path / "target"
    inv = target(original, root)
    if damage in ("member", "file_hash", "duplicate"):
        with zipfile.ZipFile(io.BytesIO(body)) as archive:
            files = {name: archive.read(name) for name in archive.namelist()}
        manifest = json.loads(files["manifest.json"])
        key = next(iter(manifest["captures"]))
        if damage == "member":
            manifest["captures"][key]["files"]["programs"] = "../unrelated"
        if damage == "file_hash":
            manifest["files"][f"programs/{key}.lm"]["sha256"] = "0" * 64
        files["manifest.json"] = json.dumps(manifest).encode()
        stream = io.BytesIO()
        with zipfile.ZipFile(stream, "w") as archive:
            for name, value in files.items():
                archive.writestr(name, value)
            if damage == "duplicate":
                with pytest.warns(UserWarning, match="Duplicate"):
                    archive.writestr("manifest.json", files["manifest.json"])
        body = stream.getvalue()
        ref = reference(body)
    if damage == "checksum":
        ref = replace(ref, sha256="0" * 64)
    with pytest.raises(ValueError):
        stage(
            (original, body, ref),
            root,
            inv,
            max_disk_bytes=1 if damage == "quota" else 8 << 20,
        )
    assert not (root / REUSE_NAME).exists()
    with pytest.raises(ValueError, match="staged by service"):
        job.load_job(root)
    assert not (tmp_path / "unrelated").exists()


def test_reference_alone_never_launches_or_changes_unrelated_directory(
    exported, tmp_path
):
    original, _, _ = exported
    config = original.layouts.setup.config
    config = replace(config, preparation=replace(config.preparation, reuse=REUSE))
    root = tmp_path / "missing"
    with pytest.raises(ValueError, match="staged by service"):
        job.measure_job(root, packages=(), config=config)
    assert not root.exists()
    root.mkdir()
    (root / "keep.txt").write_text("unrelated")
    with pytest.raises(ValueError, match="fresh owned"):
        stage(exported, root, original)
    assert (root / "keep.txt").read_text() == "unrelated"
