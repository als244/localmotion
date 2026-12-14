"""Measurement identities include finalized code and representative input lineage."""

from collections.abc import Mapping, Sequence
from typing import Any

from localmotion.artifacts._values import digest, plain
from localmotion.artifacts.program import Program
from localmotion.artifacts.tasks import stage_jobs
from localmotion.schema import MEASUREMENT_SCENARIO, TASK_FORM_KEY
from localmotion.task.inputs import REPRESENTATIVE_VALUE_POLICY
from localmotion.task.measurement_options import MeasurementOptions


def task_identities(
    program: Program,
    jobs: Sequence[Mapping[str, Any]],
    *,
    options: MeasurementOptions | None,
    environment: Mapping[str, Any],
) -> dict[str, dict[str, Any]]:
    definitions = {item.measurement_key: item for item in program.task_definitions}
    inputs = program.bindings["task_inputs"]
    producers: dict[str, tuple[Mapping[str, Any], int]] = {}
    component: Mapping[str, Any]
    job: Mapping[str, Any]
    for job in stage_jobs(program, None):
        if "forward" in job:
            component = job["forward"]
            passed = {slot["object_id"] for slot in component["inputs"]}
            for slot in component["outputs"]:
                if slot["object_id"] not in passed:
                    producers.setdefault(
                        slot["object_id"], (component, slot["leaf_index"])
                    )

    def lineage(component: Mapping[str, Any]) -> str:
        key = component[TASK_FORM_KEY]
        controls = []
        provenance = inputs[key].get("provenance", ())
        for slot in component["inputs"]:
            position, object_id = slot["leaf_index"], slot["object_id"]
            source = provenance[position] if provenance else {}
            if (
                source.get("role") == "control"
                and "value" not in source
                and "value_bytes" not in source
                and object_id in producers
            ):
                producer, leaf = producers[object_id]
                controls.append((position, leaf, lineage(producer)))
        return digest(
            {
                "implementation": definitions[key].compatibility_digest,
                "inputs": inputs[key],
                "controls": controls,
            }
        )

    contexts: dict[str, dict[str, Any] | None] = {}
    for job in jobs:
        if "forward" not in job:
            component = job["optimizer"] if "optimizer" in job else job["gradient"]
            contexts.setdefault(component[TASK_FORM_KEY], None)
            continue
        forward = job["forward"]
        context = lineage(forward)
        contexts.setdefault(forward[TASK_FORM_KEY], {"forward": context})
        if (backward := job.get("backward")) is not None:
            sources = {
                slot["object_id"]: (kind, slot["leaf_index"])
                for kind in ("inputs", "outputs")
                for slot in forward[kind]
            }
            contexts.setdefault(
                backward[TASK_FORM_KEY],
                {
                    "forward": context,
                    # Earlier observations could omit replay timing for a
                    # backward form unused by the initial batch.
                    "backward_work": 1,
                    "bindings": [
                        (slot["leaf_index"], sources[slot["object_id"]])
                        for slot in backward["inputs"]
                        if slot["object_id"] in sources
                    ],
                },
            )
    policy = None if options is None else options.to_dict()
    # A record with more samples can satisfy a smaller requested minimum.
    if policy is not None:
        policy.pop("minimum_samples")
    return {
        key: {
            "schema": "localmotion.task-measurement-request/v1",
            TASK_FORM_KEY: key,
            # Finalization includes selected Inductor/Triton binaries and
            # provider preparation manifests. Serialized Python payload bytes
            # also contain build-local names/paths and are not this identity.
            "implementation": definitions[key].compatibility_digest,
            "setup": plain(program.setup),
            "manifest": {
                name: plain(value)
                for name, value in program.bindings["manifests"][key].items()
                if name != "contract_capture_ns"
            },
            "inputs": plain(inputs[key]),
            "input_context": context,
            "representative_value_policy": REPRESENTATIVE_VALUE_POLICY,
            "measurement_scenario": plain(program.bindings.get(MEASUREMENT_SCENARIO)),
            "numerical_contracts": plain(
                program.bindings.get("task_metadata", {})
                .get(key, {})
                .get("numerical_contracts", ())
            ),
            "resources": {
                name: value.to_dict() for name, value in program.resources.items()
            },
            "resource_sources": plain(program.bindings.get("resource_sources", {})),
            "environment": plain(environment),
            "measurement_options": policy,
        }
        for key, context in contexts.items()
    }
