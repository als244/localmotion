#include "internal.h"
#include "../failure/internal.h"

#include <pthread.h>
#include <stdio.h>

LocalMotionStatus localmotion_pytorch_physical_admission(
    LocalMotionPytorchPhysicalAdmission *admission
) {
    if (admission == NULL) {
        return LOCALMOTION_STATUS_INVALID_ARGUMENT;
    }
    pthread_mutex_lock(&adapter.mutex);
    if (adapter.runtime == NULL) {
        pthread_mutex_unlock(&adapter.mutex);
        return LOCALMOTION_STATUS_CLOSED;
    }
    *admission = adapter.admission;
    pthread_mutex_unlock(&adapter.mutex);
    return LOCALMOTION_STATUS_OK;
}

LocalMotionStatus localmotion_pytorch_physical_memory(
    LocalMotionBackendPhysicalMemory *memory
) {
    if (memory == NULL) {
        return LOCALMOTION_STATUS_INVALID_ARGUMENT;
    }
    pthread_mutex_lock(&adapter.mutex);
    const LocalMotionBackend backend = adapter.backend.table;
    pthread_mutex_unlock(&adapter.mutex);
    if (backend.state == NULL) {
        return LOCALMOTION_STATUS_CLOSED;
    }
    return backend.physical_memory(backend.state, memory) == 0
        ? LOCALMOTION_STATUS_OK
        : LOCALMOTION_STATUS_BACKEND_FAILURE;
}

LocalMotionStatus localmotion_pytorch_check_physical_budget(void) {
    LocalMotionBackendPhysicalMemory memory = {0};
    pthread_mutex_lock(&adapter.mutex);
    const LocalMotionBackend backend = adapter.backend.table;
    LocalMotionPytorchPhysicalAdmission admission = adapter.admission;
    pthread_mutex_unlock(&adapter.mutex);
    if (backend.state == NULL) {
        return LOCALMOTION_STATUS_CLOSED;
    }
    if (backend.physical_memory(backend.state, &memory) != 0) {
        return LOCALMOTION_STATUS_BACKEND_FAILURE;
    }
    uint64_t base = admission.baseline_bytes + admission.allocator_pool_bytes;
    uint64_t external = memory.process_bytes > base
        ? memory.process_bytes - base
        : 0U;
    const uint64_t allowance = admission.external_headroom_bytes +
        admission.reserved_baseline_bytes - admission.baseline_bytes;
    const uint8_t within_budget =
        memory.process_bytes <= admission.device_budget_bytes &&
        external <= allowance;
    const uint8_t report_only = admission.reject_overbudget == 0U;
    LocalMotionStatus status = within_budget || report_only
        ? LOCALMOTION_STATUS_OK
        : LOCALMOTION_STATUS_PLAN_VIOLATION;
    pthread_mutex_lock(&adapter.mutex);
    const uint8_t report_growth = report_only && !within_budget &&
        (memory.process_bytes > adapter.peak_process_physical_bytes ||
         external > adapter.observed_external_high_water_bytes);
    ++adapter.physical_checks;
    if (memory.process_bytes > adapter.peak_process_physical_bytes) {
        adapter.peak_process_physical_bytes = memory.process_bytes;
    }
    if (external > adapter.observed_external_high_water_bytes) {
        adapter.observed_external_high_water_bytes = external;
    }
    if (status != LOCALMOTION_STATUS_OK) {
        localmotion_pytorch_failure_latch_physical_locked(
            status,
            memory.process_bytes,
            admission.device_budget_bytes > memory.process_bytes
                ? admission.device_budget_bytes - memory.process_bytes
                : 0U
        );
    }
    pthread_mutex_unlock(&adapter.mutex);
    if (report_growth) {
        (void)fprintf(
            stderr,
            "LocalMotion: physical use is %llu bytes against a declared budget "
            "of %llu, with %llu bytes outside the baseline and allocator pool. "
            "reject_overbudget is false, so this is reported and not enforced.\n",
            (unsigned long long)memory.process_bytes,
            (unsigned long long)admission.device_budget_bytes,
            (unsigned long long)external
        );
        (void)fflush(stderr);
    }
    return status;
}

LocalMotionStatus localmotion_pytorch_seal_physical_budget(
    uint64_t required_external_headroom_bytes,
    uint64_t runtime_record_reserve
) {
    pthread_mutex_lock(&adapter.mutex);
    const LocalMotionBackend backend = adapter.backend.table;
    LocalMotionRuntime *runtime = adapter.runtime;
    pthread_mutex_unlock(&adapter.mutex);
    if (backend.state == NULL || runtime == NULL) {
        return LOCALMOTION_STATUS_CLOSED;
    }
    LocalMotionStatus reserve_status =
        localmotion_runtime_reserve_event_leases(runtime, runtime_record_reserve);
    if (reserve_status != LOCALMOTION_STATUS_OK) {
        return reserve_status;
    }
    reserve_status = localmotion_runtime_reserve_retirement_records(
        runtime, runtime_record_reserve
    );
    if (reserve_status != LOCALMOTION_STATUS_OK) {
        return reserve_status;
    }
    for (uint32_t pool_id = 0U;
         pool_id < adapter.admission.pool_count;
         ++pool_id) {
        reserve_status = localmotion_runtime_reserve_memory_lease_records(
            runtime, pool_id, runtime_record_reserve
        );
        if (reserve_status != LOCALMOTION_STATUS_OK) {
            return reserve_status;
        }
    }
    LocalMotionStatus status =
        localmotion_pytorch_check_physical_budget();
    if (status != LOCALMOTION_STATUS_OK) {
        return status;
    }
    pthread_mutex_lock(&adapter.mutex);
    /* The allowance sizes the pool; only this flag controls enforcement. */
    const uint64_t allowance = adapter.admission.external_headroom_bytes +
        adapter.admission.reserved_baseline_bytes - adapter.admission.baseline_bytes;
    const uint64_t reported_requirement = !adapter.admission.reject_overbudget &&
        required_external_headroom_bytes > allowance
        ? required_external_headroom_bytes
        : 0U;
    if (!adapter.admission.reject_overbudget) {
        adapter.physical_budget_sealed = 1U;
    } else if (required_external_headroom_bytes > allowance) {
        status = LOCALMOTION_STATUS_PLAN_VIOLATION;
        localmotion_pytorch_failure_latch_physical_locked(
            status,
            required_external_headroom_bytes,
            allowance
        );
    } else {
        adapter.physical_budget_sealed = 1U;
    }
    pthread_mutex_unlock(&adapter.mutex);
    if (reported_requirement != 0U) {
        (void)fprintf(
            stderr,
            "LocalMotion: measured external memory needs a headroom of %llu "
            "bytes; reject_overbudget is false, so this is reported and not "
            "enforced.\n",
            (unsigned long long)reported_requirement
        );
        (void)fflush(stderr);
    }
    return status;
}
