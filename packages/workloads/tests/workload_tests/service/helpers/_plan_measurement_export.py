"""Load real exported captures and edit costs using the existing CPU planner."""

import hashlib
import importlib.abc
import json
import sys
import zipfile
from dataclasses import replace
from pathlib import Path


class Block(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, *args):
        if fullname.split(".")[0] in {
            "torch",
            "triton",
            "localmotion_workloads",
            "mlops",
        } or fullname.startswith(("localmotion.pytorch", "localmotion.runtime")):
            raise AssertionError("framework/model import in CPU planner: " + fullname)


sys.meta_path.insert(0, Block())

from localmotion import (  # noqa: E402
    CommunicationInfo,
    MeasuredProgram,
    MemoryBudgets,
    Plan,
    apply_measurements,
    plan_program,
    write_report,
)
from localmotion.planning.memory_search import SearchOptions  # noqa: E402

root = Path(sys.argv[1])
with zipfile.ZipFile(root / "measurements.lm") as archive:
    manifest = json.loads(archive.read("manifest.json"))
    for name, expected in manifest["files"].items():
        assert not Path(name).is_absolute() and ".." not in Path(name).parts
        body = b"".join(archive.read(f"parts/{key}") for key in manifest["parts"][name])
        assert hashlib.sha256(body).hexdigest() == expected["sha256"]
        assert len(body) == expected["size_bytes"]
        target = root / "original" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(body)
rows = []
for key, capture in manifest["captures"].items():
    paths = capture["files"]
    measured = MeasuredProgram.load(root / "original" / paths["calibrated"])
    communication = CommunicationInfo.load(root / "original" / paths["communication"])
    original_digest = measured.digest
    controls = dict(
        memory_budgets=MemoryBudgets(2 << 30, 64 << 20),
        communication_info=communication,
        search_options=SearchOptions(workers=1),
    )
    planned = plan_program(measured, **controls)
    assert not planned.simulation_only_reasons
    measurements = measured.measurements
    for name, measurement in measurements.tasks.items():
        if measurement.duration_seconds is not None:
            measurements.tasks[name] = replace(
                measurement,
                duration_seconds=measurement.duration_seconds * 2,
                metadata={**measurement.metadata, "timing_kind": "hypothetical"},
            )
    changed = plan_program(
        apply_measurements(measured.program, measurements), **controls
    )
    assert measured.digest == original_digest
    assert changed.timeline.makespan_ns >= planned.timeline.makespan_ns
    assert not changed.simulation_only_reasons
    assert changed.measured_program.fixed_device_bytes == measured.fixed_device_bytes
    changed.save(root / "plans" / f"{key}.lm")
    assert Plan.load(root / "plans" / f"{key}.lm").to_dict() == changed.to_dict()
    rows.append(
        {
            "capture": key,
            "measured_ns": planned.timeline.makespan_ns,
            "hypothetical_ns": changed.timeline.makespan_ns,
            "fixed_device_bytes": measured.fixed_device_bytes,
        }
    )
write_report(changed, root / "report", plots=False)
assert (root / "report").is_dir()
(root / "planning.json").write_text(json.dumps(rows, indent=2) + "\n")
print(json.dumps({"planned_captures": len(rows), "framework_free": True}))
