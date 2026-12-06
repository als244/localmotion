"""Complete observed memory may drive placement; estimates remain simulation-only."""

from localmotion.artifacts.entrypoints import entrypoint
from localmotion.artifacts.measured_program import MeasuredProgram
from localmotion.communication.contracts import collective_measurement
from localmotion.communication.info import CommunicationInfo
from localmotion.ir import LocalMotionProgram, ObjectRole
from localmotion.measurement.records import measured_task
from localmotion.planning.memory_search.admission import AdmissionFacts

from .facts import build_admission_facts
from .outputs import output_bindings_for_entrypoints


def caller_output_aliases(program: LocalMotionProgram) -> frozenset[str]:
    sizes = {item.alias_group_id: item.size_bytes for item in program.alias_groups}
    return frozenset(
        item.alias_group_id
        for item in program.objects
        if item.role is ObjectRole.OUTPUT and sizes[item.alias_group_id]
    )


def program_admission(
    measured: MeasuredProgram,
    costed: LocalMotionProgram,
    usable_bytes: int,
    communication_info: CommunicationInfo | None = None,
) -> AdmissionFacts | None:
    if measured.estimated_memory or not measured.program.executables:
        return None
    evidence = {}
    for definition in measured.program.task_definitions:
        if definition.measurement_key == "invocation_start":
            continue
        if definition.measurement_key in measured.program.bindings.get(
            "collective_tasks", {}
        ):
            if communication_info is None:
                return None
            try:
                measurement = collective_measurement(
                    measured.program, definition.measurement_key, communication_info
                )
            except ValueError:
                # Estimates/totals can simulate, but cannot provide a physical
                # execution layout. The Plan remains inspectably simulation-only.
                return None
            evidence[definition.compatibility_digest] = measurement.allocation_trace
            continue
        record = measured.task_measurements[definition.measurement_key].metadata
        if "allocation_contract" not in record or "compiled_layout" not in record:
            return None
        measurement = measured_task(
            measured.task_measurements[definition.measurement_key],
            measured.program.bindings["manifests"][definition.measurement_key],
        )
        evidence[definition.compatibility_digest] = measurement.allocation_trace
    bindings = output_bindings_for_entrypoints(
        costed.tasks,
        tuple(entrypoint(item) for item in measured.program.bindings["entrypoints"]),
        {item.object_id: item.alias_group_id for item in costed.objects},
    )
    return build_admission_facts(
        costed,
        execution_pool_bytes=usable_bytes,
        object_capacity_bytes=usable_bytes,
        output_bindings=bindings,
        allocation_traces_by_compatibility=evidence,
    )
