#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include <localmotion/backend_mock.h>
#include <localmotion/runtime.h>

#include "runtime_test.h"

static int layout_lifecycle_preserves_dynamic_allocations(void) {
    LocalMotionBackend mock = {0};
    const LocalMotionMockBackendConfig mock_config = {0};
    if (localmotion_mock_backend_create(&mock_config, &mock) != 0) {
        return -1;
    }
    LocalMotionRuntime *runtime = NULL;
    LocalMotionBackendStream compute = 0U;
    int failed = localmotion_test_create_runtime(&mock, 256U, 128U, 16U, 1000U, &runtime
        ) !=
            LOCALMOTION_STATUS_OK ||
        mock.create_stream(mock.state, &compute) != 0;

    const LocalMotionObjectDescription object = {
        .object_id = 42U,
        .size_bytes = 64U,
        .initial_pool_id = 1U,
        .initially_resident = 1U,
    };
    failed = failed || localmotion_register_object(runtime, &object) !=
        LOCALMOTION_STATUS_OK;
    const LocalMotionFixedPlacementDescription placements[4] = {
        {
            .task_id = LOCALMOTION_RUNTIME_NO_ID,
            .ordinal = LOCALMOTION_RUNTIME_NO_ID,
            .object_id = object.object_id,
            .bytes = 64U,
            .alignment_bytes = 16U,
            .kind = LOCALMOTION_FIXED_INITIAL_OBJECT,
        },
        {
            .task_id = 7U,
            .ordinal = 0U,
            .object_id = LOCALMOTION_RUNTIME_NO_ID,
            .offset = 64U,
            .bytes = 64U,
            .alignment_bytes = 16U,
            .kind = LOCALMOTION_FIXED_TASK_ALLOCATION,
        },
        {
            .task_id = 9U,
            .ordinal = 0U,
            .object_id = object.object_id,
            .bytes = 64U,
            .alignment_bytes = 16U,
            .kind = LOCALMOTION_FIXED_ACTION_DESTINATION,
        },
        {
            .task_id = 10U,
            .ordinal = 0U,
            .object_id = LOCALMOTION_RUNTIME_NO_ID,
            .offset = LOCALMOTION_RUNTIME_NO_ID,
            .bytes = 32U,
            .alignment_bytes = 16U,
            .kind = LOCALMOTION_DYNAMIC_TASK_ALLOCATION,
        },
    };
    const LocalMotionFixedDependencyDescription dependency = {
        .predecessor_task_id = 8U,
        .predecessor_action_ordinal = 0U,
        .successor_task_id = 9U,
        .successor_ordinal = 0U,
        .successor_kind = LOCALMOTION_FIXED_ACTION_DESTINATION,
    };
    const LocalMotionFixedLayoutDescription layout = {
        .abi_version = LOCALMOTION_ABI_VERSION,
        .slice_bytes = 128U,
        .placements = placements,
        .placement_count = 4U,
        .dependencies = &dependency,
        .dependency_count = 1U,
    };
    const LocalMotionTaskAllocationContractStep allocation_steps[2] = {
        {
            .allocation_ordinal = 0U,
            .requested_bytes = 64U,
            .charged_bytes = 64U,
            .alignment_bytes = 16U,
            .operation = LOCALMOTION_TASK_ALLOCATION_ALLOCATE,
        },
        {
            .allocation_ordinal = 0U,
            .requested_bytes = 64U,
            .charged_bytes = 64U,
            .alignment_bytes = 16U,
            .operation = LOCALMOTION_TASK_ALLOCATION_FREE,
        },
    };
    const LocalMotionTaskDescription execution = {
        .task_id = 7U,
        .allocation_contract_steps = allocation_steps,
        .allocation_contract_step_count = 2U,
        .enforce_allocation_contract = 1U,
    };
    const LocalMotionTaskAllocationContractStep dynamic_steps[2] = {
        {
            .allocation_ordinal = 0U,
            .requested_bytes = 32U,
            .charged_bytes = 32U,
            .alignment_bytes = 16U,
            .operation = LOCALMOTION_TASK_ALLOCATION_ALLOCATE,
        },
        {
            .allocation_ordinal = 0U,
            .requested_bytes = 32U,
            .charged_bytes = 32U,
            .alignment_bytes = 16U,
            .operation = LOCALMOTION_TASK_ALLOCATION_FREE,
        },
    };
    const LocalMotionTaskDescription dynamic_execution = {
        .task_id = 10U,
        .allocation_contract_steps = dynamic_steps,
        .allocation_contract_step_count = 2U,
        .enforce_allocation_contract = 1U,
    };
    const LocalMotionRuntimeAction eviction = {
        .object_id = object.object_id,
        .kind = LOCALMOTION_RUNTIME_EVICT,
    };
    const LocalMotionTaskDescription eviction_task = {
        .task_id = 8U,
        .actions = &eviction,
        .action_count = 1U,
    };
    const LocalMotionRuntimeAction fetch = {
        .object_id = object.object_id,
        .kind = LOCALMOTION_RUNTIME_FETCH,
    };
    const LocalMotionTaskDescription fetch_task = {
        .task_id = 9U,
        .actions = &fetch,
        .action_count = 1U,
    };
    failed = failed || localmotion_test_admit_fixed_layout(runtime, &layout) !=
            LOCALMOTION_STATUS_OK ||
        localmotion_test_admit_task(runtime, &execution) !=
            LOCALMOTION_STATUS_OK ||
        localmotion_test_admit_task(runtime, &dynamic_execution) !=
            LOCALMOTION_STATUS_OK ||
        localmotion_test_admit_task(runtime, &eviction_task) !=
            LOCALMOTION_STATUS_OK ||
        localmotion_test_admit_task(runtime, &fetch_task) !=
            LOCALMOTION_STATUS_OK ||
        localmotion_test_seal_fixed_layout(runtime) != LOCALMOTION_STATUS_OK;

    LocalMotionAllocation caller_owned = {0};
    failed = failed || localmotion_memory_pool_allocate(runtime, 0U, 64U, 16U, compute, &caller_owned
        ) != LOCALMOTION_STATUS_OK;
    failed = failed || localmotion_test_before_task(
            runtime, execution.task_id, compute, NULL, 0U
        ) != LOCALMOTION_STATUS_OK;
    LocalMotionAllocation fixed = {0};
    failed = failed || localmotion_memory_pool_allocate(runtime, 0U, 64U, 16U, compute, &fixed
        ) != LOCALMOTION_STATUS_OK ||
        (uintptr_t)fixed.pointer + 64U != (uintptr_t)caller_owned.pointer ||
        localmotion_memory_pool_free(runtime, 0U, fixed.allocation_id, compute) !=
            LOCALMOTION_STATUS_OK ||
        localmotion_test_after_task(runtime, execution.task_id, compute) !=
            LOCALMOTION_STATUS_OK ||
        localmotion_runtime_wait_idle(runtime) != LOCALMOTION_STATUS_OK;
    failed = failed || localmotion_test_before_task(
            runtime, dynamic_execution.task_id, compute, NULL, 0U
        ) != LOCALMOTION_STATUS_OK;
    LocalMotionAllocation dynamic = {0};
    failed = failed || localmotion_memory_pool_allocate(runtime, 0U, 32U, 16U, compute, &dynamic
        ) != LOCALMOTION_STATUS_OK ||
        (uintptr_t)dynamic.pointer != (uintptr_t)caller_owned.pointer + 64U ||
        localmotion_memory_pool_free(runtime, 0U, dynamic.allocation_id, compute) !=
            LOCALMOTION_STATUS_OK ||
        localmotion_test_after_task(
            runtime, dynamic_execution.task_id, compute
        ) != LOCALMOTION_STATUS_OK ||
        localmotion_runtime_wait_idle(runtime) != LOCALMOTION_STATUS_OK;
    LocalMotionTestStatistics statistics = {0};
    failed = failed || localmotion_test_statistics(runtime, &statistics) !=
            LOCALMOTION_STATUS_OK ||
        statistics.execution.allocated_bytes != 192U;

    failed = failed || localmotion_test_clear_plan(runtime) !=
            LOCALMOTION_STATUS_OK ||
        localmotion_test_statistics(runtime, &statistics) !=
            LOCALMOTION_STATUS_OK ||
        statistics.execution.allocated_bytes != 64U ||
        statistics.execution.largest_free_range_bytes != 128U;

    failed = failed || localmotion_memory_pool_free(runtime, 0U, caller_owned.allocation_id, compute
        ) != LOCALMOTION_STATUS_OK ||
        localmotion_runtime_wait_idle(runtime) != LOCALMOTION_STATUS_OK ||
        localmotion_unregister_object(runtime, object.object_id) !=
            LOCALMOTION_STATUS_OK;
    localmotion_test_destroy_runtime(runtime);
    if (compute != 0U) {
        failed = failed ||
            mock.destroy_stream(mock.state, compute) != 0;
    }
    localmotion_backend_destroy(&mock);
    return failed ? -1 : 0;
}

static int duplicate_placement_is_rejected(void) {
    LocalMotionBackend mock = {0};
    const LocalMotionMockBackendConfig mock_config = {0};
    if (localmotion_mock_backend_create(&mock_config, &mock) != 0) {
        return -1;
    }
    LocalMotionRuntime *runtime = NULL;
    int failed = localmotion_test_create_runtime(&mock, 128U, 0U, 16U, 1000U, &runtime
        ) !=
        LOCALMOTION_STATUS_OK;
    const LocalMotionFixedPlacementDescription placements[2] = {
        {
            .task_id = 5U,
            .ordinal = 0U,
            .object_id = LOCALMOTION_RUNTIME_NO_ID,
            .bytes = 16U,
            .alignment_bytes = 16U,
            .kind = LOCALMOTION_FIXED_TASK_ALLOCATION,
        },
        {
            .task_id = 5U,
            .ordinal = 0U,
            .object_id = LOCALMOTION_RUNTIME_NO_ID,
            .offset = 32U,
            .bytes = 16U,
            .alignment_bytes = 16U,
            .kind = LOCALMOTION_FIXED_TASK_ALLOCATION,
        },
    };
    const LocalMotionFixedLayoutDescription layout = {
        .abi_version = LOCALMOTION_ABI_VERSION,
        .slice_bytes = 64U,
        .placements = placements,
        .placement_count = 2U,
    };
    failed = failed || localmotion_test_admit_fixed_layout(runtime, &layout) !=
        LOCALMOTION_STATUS_INVALID_ARGUMENT;
    localmotion_test_destroy_runtime(runtime);
    localmotion_backend_destroy(&mock);
    return failed ? -1 : 0;
}

static int empty_fixed_slice_allows_dynamic_task(void) {
    LocalMotionBackend mock = {0};
    const LocalMotionMockBackendConfig mock_config = {0};
    if (localmotion_mock_backend_create(&mock_config, &mock) != 0) {
        return -1;
    }
    LocalMotionRuntime *runtime = NULL;
    LocalMotionBackendStream compute = 0U;
    int failed = localmotion_test_create_runtime(&mock, 64U, 0U, 16U, 1000U, &runtime
        ) !=
            LOCALMOTION_STATUS_OK ||
        mock.create_stream(mock.state, &compute) != 0;
    const LocalMotionFixedPlacementDescription placement = {
        .task_id = 15U,
        .ordinal = 0U,
        .object_id = LOCALMOTION_RUNTIME_NO_ID,
        .offset = LOCALMOTION_RUNTIME_NO_ID,
        .bytes = 32U,
        .alignment_bytes = 16U,
        .kind = LOCALMOTION_DYNAMIC_TASK_ALLOCATION,
    };
    const LocalMotionFixedLayoutDescription layout = {
        .abi_version = LOCALMOTION_ABI_VERSION,
        .placements = &placement,
        .placement_count = 1U,
    };
    const LocalMotionTaskAllocationContractStep steps[2] = {
        {
            .allocation_ordinal = 0U,
            .requested_bytes = 32U,
            .charged_bytes = 32U,
            .alignment_bytes = 16U,
            .operation = LOCALMOTION_TASK_ALLOCATION_ALLOCATE,
        },
        {
            .allocation_ordinal = 0U,
            .requested_bytes = 32U,
            .charged_bytes = 32U,
            .alignment_bytes = 16U,
            .operation = LOCALMOTION_TASK_ALLOCATION_FREE,
        },
    };
    const LocalMotionTaskDescription execution = {
        .task_id = 15U,
        .allocation_contract_steps = steps,
        .allocation_contract_step_count = 2U,
        .enforce_allocation_contract = 1U,
    };
    failed = failed || localmotion_test_admit_fixed_layout(runtime, &layout) !=
            LOCALMOTION_STATUS_OK ||
        localmotion_test_admit_task(runtime, &execution) !=
            LOCALMOTION_STATUS_OK ||
        localmotion_test_seal_fixed_layout(runtime) != LOCALMOTION_STATUS_OK ||
        localmotion_test_before_task(
            runtime, execution.task_id, compute, NULL, 0U
        ) != LOCALMOTION_STATUS_OK;
    LocalMotionAllocation allocation = {0};
    failed = failed || localmotion_memory_pool_allocate(runtime, 0U, 32U, 16U, compute, &allocation
        ) != LOCALMOTION_STATUS_OK ||
        localmotion_memory_pool_free(runtime, 0U, allocation.allocation_id, compute) !=
            LOCALMOTION_STATUS_OK ||
        localmotion_test_after_task(runtime, execution.task_id, compute) !=
            LOCALMOTION_STATUS_OK ||
        localmotion_runtime_wait_idle(runtime) != LOCALMOTION_STATUS_OK ||
        localmotion_test_clear_plan(runtime) != LOCALMOTION_STATUS_OK;
    LocalMotionTestStatistics statistics = {0};
    failed = failed || localmotion_test_statistics(runtime, &statistics) !=
            LOCALMOTION_STATUS_OK ||
        statistics.execution.allocated_bytes != 0U ||
        statistics.execution.largest_free_range_bytes != 64U;
    localmotion_test_destroy_runtime(runtime);
    if (compute != 0U) {
        failed = failed ||
            mock.destroy_stream(mock.state, compute) != 0;
    }
    localmotion_backend_destroy(&mock);
    return failed ? -1 : 0;
}

static int empty_fixed_slice_allows_dynamic_fetch(void) {
    LocalMotionBackend mock = {0};
    const LocalMotionMockBackendConfig mock_config = {0};
    if (localmotion_mock_backend_create(&mock_config, &mock) != 0) {
        return -1;
    }
    LocalMotionRuntime *runtime = NULL;
    LocalMotionBackendStream compute = 0U;
    int failed = localmotion_test_create_runtime(&mock, 64U, 64U, 16U, 1000U, &runtime
        ) !=
            LOCALMOTION_STATUS_OK ||
        mock.create_stream(mock.state, &compute) != 0;
    const LocalMotionObjectDescription object = {
        .object_id = 71U,
        .size_bytes = 64U,
        .retain_spill_copy = 1U,
        .initial_pool_id = 1U,
        .initially_resident = 1U,
    };
    failed = failed || localmotion_register_object(runtime, &object) !=
        LOCALMOTION_STATUS_OK;
    const LocalMotionFixedPlacementDescription placement = {
        .task_id = 21U,
        .ordinal = 0U,
        .object_id = object.object_id,
        .offset = LOCALMOTION_RUNTIME_NO_ID,
        .bytes = 64U,
        .alignment_bytes = 16U,
        .kind = LOCALMOTION_DYNAMIC_ACTION_DESTINATION,
    };
    const LocalMotionFixedLayoutDescription layout = {
        .abi_version = LOCALMOTION_ABI_VERSION,
        .placements = &placement,
        .placement_count = 1U,
    };
    const LocalMotionRuntimeAction fetch = {
        .object_id = object.object_id,
        .kind = LOCALMOTION_RUNTIME_FETCH,
    };
    const LocalMotionTaskDescription fetch_task = {
        .task_id = 21U,
        .actions = &fetch,
        .action_count = 1U,
    };
    const LocalMotionRuntimeAction release = {
        .object_id = object.object_id,
        .kind = LOCALMOTION_RUNTIME_RELEASE,
    };
    const LocalMotionTaskDescription release_task = {
        .task_id = 22U,
        .actions = &release,
        .action_count = 1U,
    };
    failed = failed || localmotion_test_admit_fixed_layout(runtime, &layout) !=
            LOCALMOTION_STATUS_OK ||
        localmotion_test_admit_task(runtime, &fetch_task) !=
            LOCALMOTION_STATUS_OK ||
        localmotion_test_admit_task(runtime, &release_task) !=
            LOCALMOTION_STATUS_OK ||
        localmotion_test_seal_fixed_layout(runtime) != LOCALMOTION_STATUS_OK ||
        localmotion_test_before_task(
            runtime, fetch_task.task_id, compute, NULL, 0U
        ) != LOCALMOTION_STATUS_OK ||
        localmotion_test_after_task(runtime, fetch_task.task_id, compute) !=
            LOCALMOTION_STATUS_OK ||
        localmotion_runtime_wait_idle(runtime) != LOCALMOTION_STATUS_OK;
    LocalMotionObjectSnapshot snapshot = {0};
    LocalMotionTestStatistics statistics = {0};
    failed = failed || localmotion_object_snapshot(
            runtime, object.object_id, &snapshot
        ) != LOCALMOTION_STATUS_OK ||
        snapshot.residency != LOCALMOTION_OBJECT_EXECUTION_READY ||
        snapshot.execution_pointer == NULL ||
        localmotion_test_statistics(runtime, &statistics) !=
            LOCALMOTION_STATUS_OK ||
        statistics.execution.allocated_bytes != 64U;
    failed = failed || localmotion_test_before_task(
            runtime, release_task.task_id, compute, NULL, 0U
        ) != LOCALMOTION_STATUS_OK ||
        localmotion_test_after_task(runtime, release_task.task_id, compute) !=
            LOCALMOTION_STATUS_OK ||
        localmotion_runtime_wait_idle(runtime) != LOCALMOTION_STATUS_OK ||
        localmotion_unregister_object(runtime, object.object_id) !=
            LOCALMOTION_STATUS_OK ||
        localmotion_test_clear_plan(runtime) !=
            LOCALMOTION_STATUS_OK;
    localmotion_test_destroy_runtime(runtime);
    if (compute != 0U) {
        failed = failed ||
            mock.destroy_stream(mock.state, compute) != 0;
    }
    localmotion_backend_destroy(&mock);
    return failed ? -1 : 0;
}

static int eviction_completion_orders_fixed_reuse(uint8_t successor_kind) {
    LocalMotionBackend mock = {0};
    const LocalMotionMockBackendConfig mock_config = {
        .evict_delay_nanoseconds = 100000000U,
    };
    if (localmotion_mock_backend_create(&mock_config, &mock) != 0) {
        return -1;
    }
    LocalMotionRuntime *runtime = NULL;
    LocalMotionBackendStream compute = 0U;
    int failed = localmotion_test_create_runtime(&mock, 128U, 128U, 16U, 1000U, &runtime
        ) !=
            LOCALMOTION_STATUS_OK ||
        mock.create_stream(mock.state, &compute) != 0;
    const LocalMotionObjectDescription object = {
        .object_id = 51U,
        .size_bytes = 64U,
        .retain_spill_copy = 1U,
        .initial_pool_id = 1U,
        .initially_resident = 1U,
    };
    failed = failed || localmotion_register_object(runtime, &object) !=
        LOCALMOTION_STATUS_OK;

    const LocalMotionFixedPlacementDescription placements[2] = {
        {
            .task_id = 6U,
            .ordinal = 0U,
            .object_id = object.object_id,
            .bytes = 64U,
            .alignment_bytes = 16U,
            .kind = LOCALMOTION_FIXED_ACTION_DESTINATION,
        },
        {
            .task_id = 7U,
            .ordinal = 0U,
            .object_id = LOCALMOTION_RUNTIME_NO_ID,
            .bytes = 64U,
            .alignment_bytes = 16U,
            .kind = LOCALMOTION_FIXED_TASK_ALLOCATION,
        },
    };
    const LocalMotionFixedDependencyDescription dependency = {
        .predecessor_task_id = 8U,
        .predecessor_action_ordinal = 0U,
        .successor_task_id = 7U,
        .successor_ordinal = successor_kind == LOCALMOTION_FIXED_TASK_START
            ? LOCALMOTION_RUNTIME_NO_ID : 0U,
        .successor_kind = successor_kind,
    };
    const LocalMotionFixedLayoutDescription layout = {
        .abi_version = LOCALMOTION_ABI_VERSION,
        .slice_bytes = 64U,
        .placements = placements,
        .placement_count = 2U,
        .dependencies = &dependency,
        .dependency_count = 1U,
    };
    const LocalMotionRuntimeAction fetch = {
        .object_id = object.object_id,
        .kind = LOCALMOTION_RUNTIME_FETCH,
    };
    const LocalMotionTaskDescription fetch_task = {
        .task_id = 6U,
        .actions = &fetch,
        .action_count = 1U,
    };
    const LocalMotionTaskAllocationContractStep allocation_steps[2] = {
        {
            .allocation_ordinal = 0U,
            .requested_bytes = 64U,
            .charged_bytes = 64U,
            .alignment_bytes = 16U,
            .operation = LOCALMOTION_TASK_ALLOCATION_ALLOCATE,
        },
        {
            .allocation_ordinal = 0U,
            .requested_bytes = 64U,
            .charged_bytes = 64U,
            .alignment_bytes = 16U,
            .operation = LOCALMOTION_TASK_ALLOCATION_FREE,
        },
    };
    const LocalMotionTaskDescription allocation_task = {
        .task_id = 7U,
        .allocation_contract_steps = allocation_steps,
        .allocation_contract_step_count = 2U,
        .enforce_allocation_contract = 1U,
    };
    const LocalMotionRuntimeAction eviction = {
        .object_id = object.object_id,
        .kind = LOCALMOTION_RUNTIME_EVICT,
    };
    const LocalMotionTaskDescription eviction_task = {
        .task_id = 8U,
        .actions = &eviction,
        .action_count = 1U,
    };
    failed = failed || localmotion_test_admit_fixed_layout(runtime, &layout) !=
            LOCALMOTION_STATUS_OK ||
        localmotion_test_admit_task(runtime, &fetch_task) !=
            LOCALMOTION_STATUS_OK ||
        localmotion_test_admit_task(runtime, &allocation_task) !=
            LOCALMOTION_STATUS_OK ||
        localmotion_test_admit_task(runtime, &eviction_task) !=
            LOCALMOTION_STATUS_OK ||
        localmotion_test_seal_fixed_layout(runtime) != LOCALMOTION_STATUS_OK;

    failed = failed || localmotion_test_before_task(
            runtime, fetch_task.task_id, compute, NULL, 0U
        ) != LOCALMOTION_STATUS_OK ||
        localmotion_test_after_task(runtime, fetch_task.task_id, compute) !=
            LOCALMOTION_STATUS_OK ||
        localmotion_runtime_wait_idle(runtime) != LOCALMOTION_STATUS_OK;
    LocalMotionObjectSnapshot snapshot = {0};
    failed = failed || localmotion_object_snapshot(
            runtime, object.object_id, &snapshot
        ) != LOCALMOTION_STATUS_OK ||
        snapshot.residency != LOCALMOTION_OBJECT_EXECUTION_READY;

    failed = failed || localmotion_test_before_task(
            runtime, eviction_task.task_id, compute, NULL, 0U
        ) != LOCALMOTION_STATUS_OK ||
        localmotion_mock_enqueue_compute(&mock, compute, 10000000U) != 0 ||
        localmotion_test_after_task(runtime, eviction_task.task_id, compute) !=
            LOCALMOTION_STATUS_OK ||
        localmotion_test_before_task(
            runtime, allocation_task.task_id, compute, NULL, 0U
        ) != LOCALMOTION_STATUS_OK;
    LocalMotionAllocation reused = {0};
    failed = failed || localmotion_memory_pool_allocate(runtime, 0U, 64U, 16U, compute, &reused
        ) != LOCALMOTION_STATUS_OK ||
        reused.pointer != snapshot.execution_pointer ||
        localmotion_memory_pool_free(runtime, 0U, reused.allocation_id, compute) !=
            LOCALMOTION_STATUS_OK ||
        localmotion_test_after_task(
            runtime, allocation_task.task_id, compute
        ) != LOCALMOTION_STATUS_OK ||
        localmotion_runtime_wait_idle(runtime) != LOCALMOTION_STATUS_OK;
    LocalMotionTestStatistics statistics = {0};
    failed = failed || localmotion_test_statistics(runtime, &statistics) !=
            LOCALMOTION_STATUS_OK ||
        statistics.runtime.wait_events_inserted == 0U ||
        statistics.execution.allocated_bytes != 64U ||
        localmotion_unregister_object(runtime, object.object_id) !=
            LOCALMOTION_STATUS_OK ||
        localmotion_test_clear_plan(runtime) != LOCALMOTION_STATUS_OK;

    localmotion_test_destroy_runtime(runtime);
    if (compute != 0U) {
        failed = failed ||
            mock.destroy_stream(mock.state, compute) != 0;
    }
    localmotion_backend_destroy(&mock);
    return failed ? -1 : 0;
}

/*
 * Two fetches share a FIFO. The first awaits an eviction whose trigger is
 * still running; the second already has a published dependency. Polling the
 * second while it cannot claim the queue must not enqueue that wait again.
 * A later independent task opens the gate for the eviction. If the dispatcher
 * waits for the prefetch batch, that independent task can never launch.
 */
static int queued_fetch_waits_only_when_dispatched(void) {
    LocalMotionBackend mock = {0};
    const LocalMotionMockBackendConfig config = {0};
    if (localmotion_mock_backend_create(&config, &mock) != 0) return -1;
    LocalMotionRuntime *runtime = NULL;
    LocalMotionBackendStream compute = 0U, independent = 0U;
    LocalMotionBackendSignals signals = 0U;
    uint64_t *gate = NULL;
    int failed = localmotion_test_create_runtime(
        &mock, 128U, 128U, 16U, 1000U, &runtime
    ) != LOCALMOTION_STATUS_OK ||
        mock.create_stream(mock.state, &compute) != 0 ||
        mock.create_stream(mock.state, &independent) != 0 ||
        mock.allocate_signals(mock.state, 1U, &signals, &gate) != 0;
    const LocalMotionObjectDescription objects[2] = {
        {.object_id = 71U, .size_bytes = 64U, .retain_spill_copy = 1U,
         .initial_pool_id = 1U, .initially_resident = 1U},
        {.object_id = 72U, .size_bytes = 64U, .retain_spill_copy = 1U,
         .initial_pool_id = 1U, .initially_resident = 1U},
    };
    failed = failed ||
        localmotion_register_object(runtime, &objects[0]) != LOCALMOTION_STATUS_OK ||
        localmotion_register_object(runtime, &objects[1]) != LOCALMOTION_STATUS_OK;
    const LocalMotionFixedPlacementDescription placements[3] = {
        {.task_id = 1U, .ordinal = 0U, .object_id = 71U, .offset = 0U,
         .bytes = 64U, .alignment_bytes = 16U, .kind = LOCALMOTION_FIXED_ACTION_DESTINATION},
        {.task_id = 3U, .ordinal = 0U, .object_id = 71U, .offset = 0U,
         .bytes = 64U, .alignment_bytes = 16U, .kind = LOCALMOTION_FIXED_ACTION_DESTINATION},
        {.task_id = 3U, .ordinal = 1U, .object_id = 72U, .offset = 64U,
         .bytes = 64U, .alignment_bytes = 16U, .kind = LOCALMOTION_FIXED_ACTION_DESTINATION},
    };
    const LocalMotionFixedDependencyDescription dependencies[2] = {
        {.predecessor_task_id = 2U, .predecessor_action_ordinal = 0U,
         .successor_task_id = 3U, .successor_ordinal = 0U,
         .successor_kind = LOCALMOTION_FIXED_ACTION_DESTINATION},
        {.predecessor_task_id = 2U, .predecessor_action_ordinal = LOCALMOTION_RUNTIME_NO_ID,
         .successor_task_id = 3U, .successor_ordinal = 1U,
         .successor_kind = LOCALMOTION_FIXED_ACTION_DESTINATION},
    };
    const LocalMotionFixedLayoutDescription layout = {
        .abi_version = LOCALMOTION_ABI_VERSION, .slice_bytes = 128U,
        .placements = placements, .placement_count = 3U,
        .dependencies = dependencies, .dependency_count = 2U,
    };
    const LocalMotionRuntimeAction fetches[2] = {
        {.object_id = 71U, .kind = LOCALMOTION_RUNTIME_FETCH},
        {.object_id = 72U, .kind = LOCALMOTION_RUNTIME_FETCH},
    };
    const LocalMotionRuntimeAction evict = {
        .object_id = 71U, .kind = LOCALMOTION_RUNTIME_EVICT,
    };
    const LocalMotionObjectUpdate update = {.object_id = 71U, .version_delta = 1U};
    const LocalMotionRuntimeAction releases[2] = {
        {.object_id = 71U, .kind = LOCALMOTION_RUNTIME_RELEASE},
        {.object_id = 72U, .kind = LOCALMOTION_RUNTIME_RELEASE},
    };
    const LocalMotionTaskDescription tasks[] = {
        {.task_id = 1U, .actions = fetches, .action_count = 1U},
        {.task_id = 2U, .actions = &evict, .action_count = 1U,
         .updates = &update, .update_count = 1U},
        {.task_id = 3U, .actions = fetches, .action_count = 2U},
        {.task_id = 4U, .actions = releases, .action_count = 2U},
        {.task_id = 5U},
    };
    failed = failed || localmotion_test_admit_fixed_layout(runtime, &layout) != LOCALMOTION_STATUS_OK;
    for (size_t i = 0U; i < sizeof(tasks) / sizeof(tasks[0]) && !failed; ++i) {
        failed = localmotion_test_admit_task(runtime, &tasks[i]) != LOCALMOTION_STATUS_OK;
    }
    failed = failed || localmotion_test_seal_fixed_layout(runtime) != LOCALMOTION_STATUS_OK;
    for (uint32_t invocation = 0U; invocation < 2U && !failed; ++invocation) {
        LocalMotionTestStatistics before = {0}, after = {0};
        LocalMotionObjectSnapshot first = {0}, second = {0};
        const uint64_t next = invocation + 1U;
        failed = localmotion_test_before_task(runtime, 1U, compute, NULL, 0U) != LOCALMOTION_STATUS_OK ||
            localmotion_test_after_task(runtime, 1U, compute) != LOCALMOTION_STATUS_OK ||
            localmotion_runtime_wait_idle(runtime) != LOCALMOTION_STATUS_OK ||
            localmotion_test_statistics(runtime, &before) != LOCALMOTION_STATUS_OK ||
            localmotion_test_before_task(runtime, 2U, compute, NULL, 0U) != LOCALMOTION_STATUS_OK ||
            mock.wait_value(mock.state, compute, signals, 0U, next) != 0 ||
            localmotion_mock_enqueue_compute(&mock, compute, 30000000U) != 0 ||
            localmotion_test_after_task(runtime, 2U, compute) != LOCALMOTION_STATUS_OK ||
            localmotion_test_before_task(runtime, 3U, compute, NULL, 0U) != LOCALMOTION_STATUS_OK ||
            localmotion_test_after_task(runtime, 3U, compute) != LOCALMOTION_STATUS_OK ||
            localmotion_test_before_task(runtime, 5U, independent, NULL, 0U) != LOCALMOTION_STATUS_OK ||
            mock.write_value(mock.state, independent, signals, 0U, next) != 0 ||
            localmotion_test_after_task(runtime, 5U, independent) != LOCALMOTION_STATUS_OK ||
            localmotion_runtime_wait_idle(runtime) != LOCALMOTION_STATUS_OK ||
            localmotion_object_snapshot(runtime, 71U, &first) != LOCALMOTION_STATUS_OK ||
            localmotion_object_snapshot(runtime, 72U, &second) != LOCALMOTION_STATUS_OK ||
            first.residency != LOCALMOTION_OBJECT_EXECUTION_READY ||
            second.residency != LOCALMOTION_OBJECT_EXECUTION_READY ||
            (uintptr_t)first.execution_pointer + 64U != (uintptr_t)second.execution_pointer ||
            localmotion_test_statistics(runtime, &after) != LOCALMOTION_STATUS_OK;
        const uint64_t waits = after.runtime.wait_events_inserted - before.runtime.wait_events_inserted;
        if (!failed && waits > 2U) {
            fprintf(stderr, "queued fetch inserted %llu waits for two dependencies\n",
                    (unsigned long long)waits);
            failed = 1;
        }
        failed = failed || localmotion_test_before_task(runtime, 4U, compute, NULL, 0U) != LOCALMOTION_STATUS_OK ||
            localmotion_test_after_task(runtime, 4U, compute) != LOCALMOTION_STATUS_OK ||
            localmotion_runtime_wait_idle(runtime) != LOCALMOTION_STATUS_OK;
    }
    if (gate != NULL) {
        atomic_store_explicit((_Atomic uint64_t *)gate, UINT64_MAX, memory_order_release);
    }
    localmotion_test_destroy_runtime(runtime);
    if (signals != 0U) mock.free_signals(mock.state, signals);
    if (independent != 0U) mock.destroy_stream(mock.state, independent);
    if (compute != 0U) mock.destroy_stream(mock.state, compute);
    localmotion_backend_destroy(&mock);
    return failed ? -1 : 0;
}

static int eviction_completion_orders_fixed_fetch_reuse(int same_object) {
    LocalMotionBackend mock = {0};
    const LocalMotionMockBackendConfig mock_config = {
        .fetch_delay_nanoseconds = 1000000U,
        .evict_delay_nanoseconds = same_object ? 1000000U : 100000000U,
    };
    if (localmotion_mock_backend_create(&mock_config, &mock) != 0) {
        return -1;
    }
    LocalMotionRuntime *runtime = NULL;
    LocalMotionBackendStream compute = 0U;
    int failed = localmotion_test_create_runtime(&mock, 64U, 128U, 16U, 1000U, &runtime
        ) !=
            LOCALMOTION_STATUS_OK ||
        mock.create_stream(mock.state, &compute) != 0;
    const LocalMotionObjectDescription objects[2] = {
        {
            .object_id = 61U,
            .size_bytes = 64U,
            .retain_spill_copy = 1U,
            .initial_pool_id = 1U,
            .initially_resident = 1U,
        },
        {
            .object_id = 62U,
            .size_bytes = 64U,
            .retain_spill_copy = 1U,
            .initial_pool_id = 1U,
            .initially_resident = 1U,
        },
    };
    failed = failed || localmotion_register_object(runtime, &objects[0]) !=
            LOCALMOTION_STATUS_OK ||
        localmotion_register_object(runtime, &objects[1]) !=
            LOCALMOTION_STATUS_OK;
    const uint64_t successor_object_id = same_object
        ? objects[0].object_id
        : objects[1].object_id;

    const LocalMotionFixedPlacementDescription placements[2] = {
        {
            .task_id = 11U,
            .ordinal = 0U,
            .object_id = objects[0].object_id,
            .bytes = 64U,
            .alignment_bytes = 16U,
            .kind = LOCALMOTION_FIXED_ACTION_DESTINATION,
        },
        {
            .task_id = 13U,
            .ordinal = 0U,
            .object_id = successor_object_id,
            .bytes = 64U,
            .alignment_bytes = 16U,
            .kind = LOCALMOTION_FIXED_ACTION_DESTINATION,
        },
    };
    const LocalMotionFixedDependencyDescription dependency = {
        .predecessor_task_id = 12U,
        .predecessor_action_ordinal = 0U,
        .successor_task_id = 13U,
        .successor_ordinal = 0U,
        .successor_kind = LOCALMOTION_FIXED_ACTION_DESTINATION,
    };
    const LocalMotionFixedLayoutDescription layout = {
        .abi_version = LOCALMOTION_ABI_VERSION,
        .slice_bytes = 64U,
        .placements = placements,
        .placement_count = 2U,
        .dependencies = &dependency,
        .dependency_count = 1U,
    };
    const LocalMotionRuntimeAction fetch_first = {
        .object_id = objects[0].object_id,
        .kind = LOCALMOTION_RUNTIME_FETCH,
    };
    const LocalMotionTaskDescription first_fetch_task = {
        .task_id = 11U,
        .actions = &fetch_first,
        .action_count = 1U,
    };
    const LocalMotionObjectUpdate mutate_first = {
        .object_id = objects[0].object_id,
        .version_delta = 1U,
    };
    const LocalMotionRuntimeAction evict_first = {
        .object_id = objects[0].object_id,
        .kind = LOCALMOTION_RUNTIME_EVICT,
    };
    const LocalMotionTaskDescription eviction_task = {
        .task_id = 12U,
        .updates = &mutate_first,
        .update_count = 1U,
        .actions = &evict_first,
        .action_count = 1U,
    };
    const LocalMotionRuntimeAction fetch_second = {
        .object_id = successor_object_id,
        .kind = LOCALMOTION_RUNTIME_FETCH,
    };
    const LocalMotionTaskDescription second_fetch_task = {
        .task_id = 13U,
        .actions = &fetch_second,
        .action_count = 1U,
    };
    const LocalMotionRuntimeAction release_second = {
        .object_id = successor_object_id,
        .kind = LOCALMOTION_RUNTIME_RELEASE,
    };
    const LocalMotionTaskDescription release_task = {
        .task_id = 14U,
        .actions = &release_second,
        .action_count = 1U,
    };
    failed = failed || localmotion_test_admit_fixed_layout(runtime, &layout) !=
            LOCALMOTION_STATUS_OK ||
        localmotion_test_admit_task(runtime, &first_fetch_task) !=
            LOCALMOTION_STATUS_OK ||
        localmotion_test_admit_task(runtime, &eviction_task) !=
            LOCALMOTION_STATUS_OK ||
        localmotion_test_admit_task(runtime, &second_fetch_task) !=
            LOCALMOTION_STATUS_OK ||
        localmotion_test_admit_task(runtime, &release_task) !=
            LOCALMOTION_STATUS_OK ||
        localmotion_test_seal_fixed_layout(runtime) != LOCALMOTION_STATUS_OK;

    const uint32_t invocation_count = same_object ? 128U : 1U;
    for (uint32_t invocation = 0U;
         !failed && invocation < invocation_count; ++invocation) {
        failed = localmotion_test_before_task(
                runtime, first_fetch_task.task_id, compute, NULL, 0U
            ) != LOCALMOTION_STATUS_OK ||
            localmotion_test_after_task(
                runtime, first_fetch_task.task_id, compute
            ) != LOCALMOTION_STATUS_OK ||
            localmotion_runtime_wait_idle(runtime) != LOCALMOTION_STATUS_OK;
        LocalMotionObjectSnapshot first = {0};
        failed = failed || localmotion_object_snapshot(
                runtime, objects[0].object_id, &first
            ) != LOCALMOTION_STATUS_OK ||
            first.residency != LOCALMOTION_OBJECT_EXECUTION_READY;

        failed = failed || localmotion_test_before_task(
                runtime, eviction_task.task_id, compute, NULL, 0U
            ) != LOCALMOTION_STATUS_OK ||
            localmotion_test_after_task(
                runtime, eviction_task.task_id, compute
            ) != LOCALMOTION_STATUS_OK ||
            localmotion_test_before_task(
                runtime, second_fetch_task.task_id, compute, NULL, 0U
            ) != LOCALMOTION_STATUS_OK ||
            localmotion_test_after_task(
                runtime, second_fetch_task.task_id, compute
            ) != LOCALMOTION_STATUS_OK ||
            localmotion_runtime_wait_idle(runtime) != LOCALMOTION_STATUS_OK;
        LocalMotionObjectSnapshot second = {0};
        LocalMotionTestStatistics statistics = {0};
        failed = failed || localmotion_object_snapshot(
                runtime, successor_object_id, &second
            ) != LOCALMOTION_STATUS_OK ||
            second.residency != LOCALMOTION_OBJECT_EXECUTION_READY ||
            second.execution_pointer != first.execution_pointer ||
            localmotion_test_statistics(runtime, &statistics) !=
                LOCALMOTION_STATUS_OK ||
            (!same_object && statistics.runtime.wait_events_inserted == 0U);

        failed = failed || localmotion_test_before_task(
                runtime, release_task.task_id, compute, NULL, 0U
            ) != LOCALMOTION_STATUS_OK ||
            localmotion_test_after_task(
                runtime, release_task.task_id, compute
            ) != LOCALMOTION_STATUS_OK ||
            localmotion_runtime_wait_idle(runtime) != LOCALMOTION_STATUS_OK;
    }
    failed = failed ||
        localmotion_unregister_object(runtime, objects[0].object_id) !=
            LOCALMOTION_STATUS_OK ||
        localmotion_unregister_object(runtime, objects[1].object_id) !=
            LOCALMOTION_STATUS_OK ||
        localmotion_test_clear_plan(runtime) != LOCALMOTION_STATUS_OK;

    localmotion_test_destroy_runtime(runtime);
    if (compute != 0U) {
        failed = failed ||
            mock.destroy_stream(mock.state, compute) != 0;
    }
    localmotion_backend_destroy(&mock);
    return failed ? -1 : 0;
}

/*
 * Between calls a plan's layout holds nothing. A placed allocation its task
 * frees leaves the layout empty; one that outlives its task is refused, named
 * by the task that made it, its allocation and its size.
 */
static int layout_holds_nothing_between_calls(void) {
    LocalMotionBackend mock = {0};
    const LocalMotionMockBackendConfig mock_config = {0};
    if (localmotion_mock_backend_create(&mock_config, &mock) != 0) {
        return -1;
    }
    LocalMotionRuntime *runtime = NULL;
    LocalMotionBackendStream compute = 0U;
    int failed = localmotion_test_create_runtime(
            &mock, 256U, 128U, 16U, 1000U, &runtime
        ) != LOCALMOTION_STATUS_OK ||
        mock.create_stream(mock.state, &compute) != 0;

    const LocalMotionFixedPlacementDescription placements[2] = {
        {
            .task_id = 7U,
            .ordinal = 0U,
            .object_id = LOCALMOTION_RUNTIME_NO_ID,
            .offset = 0U,
            .bytes = 64U,
            .alignment_bytes = 16U,
            .kind = LOCALMOTION_FIXED_TASK_ALLOCATION,
        },
        {
            .task_id = 8U,
            .ordinal = 0U,
            .object_id = LOCALMOTION_RUNTIME_NO_ID,
            .offset = 64U,
            .bytes = 64U,
            .alignment_bytes = 16U,
            .kind = LOCALMOTION_FIXED_TASK_ALLOCATION,
        },
    };
    const LocalMotionFixedLayoutDescription layout = {
        .abi_version = LOCALMOTION_ABI_VERSION,
        .slice_bytes = 128U,
        .placements = placements,
        .placement_count = 2U,
    };
    const LocalMotionTaskAllocationContractStep freed_steps[2] = {
        {
            .allocation_ordinal = 0U,
            .requested_bytes = 64U,
            .charged_bytes = 64U,
            .alignment_bytes = 16U,
            .operation = LOCALMOTION_TASK_ALLOCATION_ALLOCATE,
        },
        {
            .allocation_ordinal = 0U,
            .requested_bytes = 64U,
            .charged_bytes = 64U,
            .alignment_bytes = 16U,
            .operation = LOCALMOTION_TASK_ALLOCATION_FREE,
        },
    };
    const LocalMotionTaskDescription freeing = {
        .task_id = 7U,
        .allocation_contract_steps = freed_steps,
        .allocation_contract_step_count = 2U,
        .enforce_allocation_contract = 1U,
    };
    /* Its allocation is what a library keeps past the task. */
    const LocalMotionTaskDescription keeping = {
        .task_id = 8U,
        .allocation_contract_steps = freed_steps,
        .allocation_contract_step_count = 1U,
        .enforce_allocation_contract = 1U,
    };
    failed = failed || localmotion_test_admit_fixed_layout(runtime, &layout) !=
            LOCALMOTION_STATUS_OK ||
        localmotion_test_admit_task(runtime, &freeing) !=
            LOCALMOTION_STATUS_OK ||
        localmotion_test_admit_task(runtime, &keeping) !=
            LOCALMOTION_STATUS_OK ||
        localmotion_test_seal_fixed_layout(runtime) != LOCALMOTION_STATUS_OK ||
        localmotion_test_require_empty_layout(runtime) != LOCALMOTION_STATUS_OK;

    LocalMotionAllocation freed = {0};
    failed = failed || localmotion_test_before_task(
            runtime, freeing.task_id, compute, NULL, 0U
        ) != LOCALMOTION_STATUS_OK ||
        localmotion_memory_pool_allocate(runtime, 0U, 64U, 16U, compute, &freed) !=
            LOCALMOTION_STATUS_OK ||
        localmotion_memory_pool_free(runtime, 0U, freed.allocation_id, compute) !=
            LOCALMOTION_STATUS_OK ||
        localmotion_test_after_task(runtime, freeing.task_id, compute) !=
            LOCALMOTION_STATUS_OK ||
        localmotion_runtime_wait_idle(runtime) != LOCALMOTION_STATUS_OK ||
        localmotion_test_require_empty_layout(runtime) != LOCALMOTION_STATUS_OK;

    LocalMotionAllocation kept = {0};
    failed = failed || localmotion_test_before_task(
            runtime, keeping.task_id, compute, NULL, 0U
        ) != LOCALMOTION_STATUS_OK ||
        localmotion_memory_pool_allocate(runtime, 0U, 64U, 16U, compute, &kept) !=
            LOCALMOTION_STATUS_OK ||
        localmotion_test_after_task(runtime, keeping.task_id, compute) !=
            LOCALMOTION_STATUS_OK ||
        localmotion_runtime_wait_idle(runtime) != LOCALMOTION_STATUS_OK ||
        localmotion_test_require_empty_layout(runtime) !=
            LOCALMOTION_STATUS_PLAN_VIOLATION;
    LocalMotionRuntimeFailure failure = {0};
    failed = failed || localmotion_runtime_failure(runtime, &failure) !=
            LOCALMOTION_STATUS_OK ||
        failure.status != LOCALMOTION_STATUS_PLAN_VIOLATION ||
        failure.reason !=
            LOCALMOTION_FAILURE_REASON_LAYOUT_OCCUPIED_BETWEEN_CALLS ||
        failure.task_id != keeping.task_id ||
        failure.allocation_id != kept.allocation_id ||
        failure.requested_bytes != 64U;

    localmotion_test_destroy_runtime(runtime);
    if (compute != 0U) {
        failed = failed ||
            mock.destroy_stream(mock.state, compute) != 0;
    }
    localmotion_backend_destroy(&mock);
    return failed ? -1 : 0;
}

static uint64_t find_slice(
    const LocalMotionPlanSlice *slices,
    uint64_t count,
    uint64_t plan_id,
    LocalMotionPlanSlice *found
) {
    for (uint64_t index = 0U; index < count; ++index) {
        if (slices[index].plan_id == plan_id) {
            *found = slices[index];
            return 1U;
        }
    }
    return 0U;
}

/*
 * A second plan's layout admitted into the first's slice lies at the same
 * offset and reserves nothing. What does not fit is refused; the plan that
 * reserved the slice cannot be cleared before the one sharing it, and once
 * both are, the bytes are free again.
 */
static int layouts_share_one_slice(void) {
    LocalMotionBackend mock = {0};
    const LocalMotionMockBackendConfig mock_config = {0};
    if (localmotion_mock_backend_create(&mock_config, &mock) != 0) {
        return -1;
    }
    LocalMotionRuntime *runtime = NULL;
    int failed = localmotion_test_create_runtime(
            &mock, 512U, 128U, 16U, 1000U, &runtime
        ) != LOCALMOTION_STATUS_OK;

    const LocalMotionFixedLayoutDescription owner_layout = {
        .abi_version = LOCALMOTION_ABI_VERSION,
        .slice_bytes = 128U,
    };
    const LocalMotionFixedLayoutDescription sharer_layout = {
        .abi_version = LOCALMOTION_ABI_VERSION,
        .slice_bytes = 96U,
    };
    const LocalMotionFixedLayoutDescription oversized_layout = {
        .abi_version = LOCALMOTION_ABI_VERSION,
        .slice_bytes = 160U,
    };
    const LocalMotionPlanDescription roles = {
        .execution_pool_id = 0U,
        .spill_pool_id = 1U,
        .fetch_route_id = 0U,
        .evict_route_id = 1U,
    };
    LocalMotionTestStatistics before = {0};
    LocalMotionTestStatistics shared = {0};
    LocalMotionTestStatistics after = {0};
    LocalMotionPlan *sharer = NULL;
    LocalMotionPlan *oversized = NULL;
    failed = failed || localmotion_test_admit_fixed_layout(runtime, &owner_layout) !=
            LOCALMOTION_STATUS_OK ||
        localmotion_test_seal_fixed_layout(runtime) != LOCALMOTION_STATUS_OK ||
        localmotion_test_statistics(runtime, &before) != LOCALMOTION_STATUS_OK ||
        localmotion_test_plan_create(runtime, &roles, &sharer) !=
            LOCALMOTION_STATUS_OK ||
        localmotion_test_plan_create(runtime, &roles, &oversized) !=
            LOCALMOTION_STATUS_OK;
    LocalMotionTestRuntime *record = localmotion_test_runtime_record(runtime, 0);
    LocalMotionPlan *owner = record == NULL ? NULL : record->plan;
    failed = failed || owner == NULL ||
        localmotion_plan_admit_fixed_layout_in(sharer, &sharer_layout, owner) !=
            LOCALMOTION_STATUS_OK ||
        localmotion_plan_seal_fixed_layout(sharer) != LOCALMOTION_STATUS_OK ||
        localmotion_plan_admit_fixed_layout_in(oversized, &oversized_layout, owner) !=
            LOCALMOTION_STATUS_OUT_OF_MEMORY ||
        localmotion_test_statistics(runtime, &shared) != LOCALMOTION_STATUS_OK ||
        shared.execution.allocated_bytes != before.execution.allocated_bytes;

    LocalMotionPlanSlice slices[4] = {0};
    uint64_t count = 0U;
    LocalMotionPlanSlice owner_slice = {0};
    LocalMotionPlanSlice sharer_slice = {0};
    failed = failed || localmotion_memory_pool_plan_slices(
            runtime, 0U, slices, 4U, &count
        ) != LOCALMOTION_STATUS_OK ||
        count != 2U ||
        !find_slice(slices, count, localmotion_plan_id(owner), &owner_slice) ||
        !find_slice(slices, count, localmotion_plan_id(sharer), &sharer_slice) ||
        owner_slice.bytes != 128U ||
        owner_slice.slab_plan_id != owner_slice.plan_id ||
        sharer_slice.offset != owner_slice.offset ||
        sharer_slice.bytes != 96U ||
        sharer_slice.slab_plan_id != owner_slice.plan_id ||
        sharer_slice.slab_bytes != 128U;

    failed = failed ||
        localmotion_test_clear_plan(runtime) != LOCALMOTION_STATUS_INVALID_STATE ||
        localmotion_plan_clear_tasks(sharer) != LOCALMOTION_STATUS_OK ||
        localmotion_test_clear_plan(runtime) != LOCALMOTION_STATUS_OK ||
        localmotion_test_statistics(runtime, &after) != LOCALMOTION_STATUS_OK ||
        after.execution.allocated_bytes + 128U != before.execution.allocated_bytes ||
        localmotion_memory_pool_plan_slices(runtime, 0U, NULL, 0U, &count) !=
            LOCALMOTION_STATUS_OK ||
        count != 0U;

    localmotion_plan_destroy(oversized);
    localmotion_plan_destroy(sharer);
    localmotion_test_destroy_runtime(runtime);
    localmotion_backend_destroy(&mock);
    return failed ? -1 : 0;
}

/*
 * Between calls, the plan that reserved a slice lends it back to the pool, and
 * an allocation that only fits in those bytes is served there -- planning
 * another plan, say. While the slice is lent, no slice is reserved and no
 * layout admitted into it, and neither plan placing into it finds its layout
 * empty to a call; taking it back is refused while the allocation lies in it,
 * and done at the same offset once it is freed and retired. Only the plan that
 * reserved the slice lends it, once, and clearing a lent slice leaves the pool
 * whole.
 */
static int a_lent_slice_serves_planning_until_taken_back(void) {
    LocalMotionBackend mock = {0};
    const LocalMotionMockBackendConfig mock_config = {0};
    if (localmotion_mock_backend_create(&mock_config, &mock) != 0) {
        return -1;
    }
    LocalMotionRuntime *runtime = NULL;
    LocalMotionBackendStream compute = 0U;
    int failed = localmotion_test_create_runtime(
            &mock, 256U, 128U, 16U, 1000U, &runtime
        ) != LOCALMOTION_STATUS_OK ||
        mock.create_stream(mock.state, &compute) != 0;

    const LocalMotionFixedLayoutDescription owner_layout = {
        .abi_version = LOCALMOTION_ABI_VERSION,
        .slice_bytes = 192U,
    };
    const LocalMotionFixedLayoutDescription sharer_layout = {
        .abi_version = LOCALMOTION_ABI_VERSION,
        .slice_bytes = 64U,
    };
    const LocalMotionPlanDescription roles = {
        .execution_pool_id = 0U,
        .spill_pool_id = 1U,
        .fetch_route_id = 0U,
        .evict_route_id = 1U,
    };
    LocalMotionPlan *sharer = NULL;
    LocalMotionPlan *late = NULL;
    failed = failed ||
        localmotion_test_admit_fixed_layout(runtime, &owner_layout) !=
            LOCALMOTION_STATUS_OK ||
        localmotion_test_seal_fixed_layout(runtime) != LOCALMOTION_STATUS_OK ||
        localmotion_test_plan_create(runtime, &roles, &sharer) !=
            LOCALMOTION_STATUS_OK ||
        localmotion_test_plan_create(runtime, &roles, &late) !=
            LOCALMOTION_STATUS_OK;
    LocalMotionTestRuntime *record = localmotion_test_runtime_record(runtime, 0);
    LocalMotionPlan *owner = record == NULL ? NULL : record->plan;
    LocalMotionPlanSlice slices[4] = {0};
    uint64_t count = 0U;
    LocalMotionPlanSlice reserved = {0};
    LocalMotionPlanSlice taken_back = {0};
    failed = failed || owner == NULL ||
        localmotion_plan_admit_fixed_layout_in(sharer, &sharer_layout, owner) !=
            LOCALMOTION_STATUS_OK ||
        localmotion_plan_seal_fixed_layout(sharer) != LOCALMOTION_STATUS_OK ||
        localmotion_memory_pool_plan_slices(runtime, 0U, slices, 4U, &count) !=
            LOCALMOTION_STATUS_OK ||
        !find_slice(slices, count, localmotion_plan_id(owner), &reserved);

    /* 128 bytes fit only in the 192 the owner reserved of the pool's 256. */
    LocalMotionAllocation planning = {0};
    LocalMotionTestStatistics statistics = {0};
    failed = failed ||
        localmotion_plan_lend_fixed_layout(sharer) != LOCALMOTION_STATUS_INVALID_STATE ||
        localmotion_plan_lend_fixed_layout(owner) != LOCALMOTION_STATUS_OK ||
        localmotion_plan_lend_fixed_layout(owner) != LOCALMOTION_STATUS_INVALID_STATE ||
        localmotion_test_statistics(runtime, &statistics) != LOCALMOTION_STATUS_OK ||
        statistics.execution.allocated_bytes != 0U ||
        localmotion_memory_pool_allocate(runtime, 0U, 128U, 16U, compute, &planning) !=
            LOCALMOTION_STATUS_OK ||
        localmotion_plan_admit_fixed_layout(late, &sharer_layout) !=
            LOCALMOTION_STATUS_INVALID_STATE ||
        localmotion_plan_admit_fixed_layout_in(late, &sharer_layout, owner) !=
            LOCALMOTION_STATUS_INVALID_STATE ||
        localmotion_plan_require_empty_layout(owner) != LOCALMOTION_STATUS_INVALID_STATE ||
        localmotion_plan_require_empty_layout(sharer) != LOCALMOTION_STATUS_INVALID_STATE ||
        localmotion_plan_reclaim_fixed_layout(owner) != LOCALMOTION_STATUS_INVALID_STATE ||
        localmotion_memory_pool_free(runtime, 0U, planning.allocation_id, compute) !=
            LOCALMOTION_STATUS_OK ||
        localmotion_runtime_wait_idle(runtime) != LOCALMOTION_STATUS_OK ||
        localmotion_plan_reclaim_fixed_layout(owner) != LOCALMOTION_STATUS_OK ||
        localmotion_plan_reclaim_fixed_layout(owner) != LOCALMOTION_STATUS_OK ||
        localmotion_plan_require_empty_layout(owner) != LOCALMOTION_STATUS_OK ||
        localmotion_plan_require_empty_layout(sharer) != LOCALMOTION_STATUS_OK ||
        localmotion_test_statistics(runtime, &statistics) != LOCALMOTION_STATUS_OK ||
        statistics.execution.allocated_bytes != 192U ||
        localmotion_memory_pool_plan_slices(runtime, 0U, slices, 4U, &count) !=
            LOCALMOTION_STATUS_OK ||
        !find_slice(slices, count, localmotion_plan_id(owner), &taken_back) ||
        taken_back.offset != reserved.offset || taken_back.bytes != reserved.bytes;

    failed = failed ||
        localmotion_plan_lend_fixed_layout(owner) != LOCALMOTION_STATUS_OK ||
        localmotion_plan_clear_tasks(sharer) != LOCALMOTION_STATUS_OK ||
        localmotion_test_clear_plan(runtime) != LOCALMOTION_STATUS_OK ||
        localmotion_test_statistics(runtime, &statistics) != LOCALMOTION_STATUS_OK ||
        statistics.execution.allocated_bytes != 0U ||
        statistics.execution.largest_free_range_bytes != 256U ||
        localmotion_plan_admit_fixed_layout(late, &owner_layout) != LOCALMOTION_STATUS_OK ||
        localmotion_plan_clear_tasks(late) != LOCALMOTION_STATUS_OK;

    localmotion_plan_destroy(late);
    localmotion_plan_destroy(sharer);
    localmotion_test_destroy_runtime(runtime);
    if (compute != 0U) {
        failed = failed || mock.destroy_stream(mock.state, compute) != 0;
    }
    localmotion_backend_destroy(&mock);
    return failed ? -1 : 0;
}

int main(void) {
    if (layout_lifecycle_preserves_dynamic_allocations() != 0) {
        fprintf(stderr, "fixed layout lifecycle failed\n");
        return EXIT_FAILURE;
    }
    if (duplicate_placement_is_rejected() != 0) {
        fprintf(stderr, "duplicate fixed placement was accepted\n");
        return EXIT_FAILURE;
    }
    if (empty_fixed_slice_allows_dynamic_task() != 0) {
        fprintf(stderr, "empty fixed slice rejected a dynamic task\n");
        return EXIT_FAILURE;
    }
    if (empty_fixed_slice_allows_dynamic_fetch() != 0) {
        fprintf(stderr, "empty fixed slice rejected a dynamic fetch\n");
        return EXIT_FAILURE;
    }
    if (eviction_completion_orders_fixed_reuse(LOCALMOTION_FIXED_TASK_ALLOCATION) != 0 ||
        eviction_completion_orders_fixed_reuse(LOCALMOTION_FIXED_TASK_START) != 0) {
        fprintf(stderr, "fixed eviction dependency failed\n");
        return EXIT_FAILURE;
    }
    if (eviction_completion_orders_fixed_fetch_reuse(0) != 0) {
        fprintf(stderr, "fixed fetch dependency failed\n");
        return EXIT_FAILURE;
    }
    if (eviction_completion_orders_fixed_fetch_reuse(1) != 0) {
        fprintf(stderr, "same-object fixed fetch dependency failed\n");
        return EXIT_FAILURE;
    }
    if (queued_fetch_waits_only_when_dispatched() != 0) {
        fprintf(stderr, "queued fetch repeated its dependency waits\n");
        return EXIT_FAILURE;
    }
    if (layouts_share_one_slice() != 0) {
        fprintf(stderr, "a layout admitted into another plan's slice failed\n");
        return EXIT_FAILURE;
    }
    if (a_lent_slice_serves_planning_until_taken_back() != 0) {
        fprintf(stderr, "a slice lent between calls was not served and taken back\n");
        return EXIT_FAILURE;
    }
    if (layout_holds_nothing_between_calls() != 0) {
        fprintf(stderr, "a survivor in a layout between calls was not refused\n");
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
