
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include <localmotion/backend_mock.h>
#include <localmotion/runtime.h>

#include "internal.h"
#include "runtime_test.h"

typedef struct Fixture {
    LocalMotionBackend mock;
    LocalMotionRuntime *runtime;
    LocalMotionBackendStream compute;
} Fixture;

static int fixture_create(Fixture *fixture) {
    const LocalMotionMockBackendConfig backend_config = {
        .fetch_delay_nanoseconds = 1000U,
        .evict_delay_nanoseconds = 1000U,
    };
    if (localmotion_mock_backend_create(
            &backend_config, &fixture->mock
        ) != 0) {
        return -1;
    }
    if (localmotion_test_create_runtime(
            &fixture->mock, 128U, 256U, 1U, 1000U, &fixture->runtime
        ) != LOCALMOTION_STATUS_OK ||
        fixture->mock.create_stream(fixture->mock.state, &fixture->compute
        ) != 0) {
        return -1;
    }
    return 0;
}

static void fixture_destroy(Fixture *fixture) {
    localmotion_test_destroy_runtime(fixture->runtime);
    if (fixture->compute != 0U) {
        (void)fixture->mock.destroy_stream(fixture->mock.state, fixture->compute
        );
    }
    localmotion_backend_destroy(&fixture->mock);
}

static void sleep_milliseconds(uint64_t milliseconds) {
    const struct timespec delay = {
        .tv_sec = (time_t)(milliseconds / 1000U),
        .tv_nsec = (long)((milliseconds % 1000U) * 1000000U),
    };
    (void)nanosleep(&delay, NULL);
}

static int spill_object_rekey_preserves_authoritative_lease(void) {
    Fixture fixture = {0};
    if (fixture_create(&fixture) != 0) {
        return -1;
    }
    const uint64_t persistent_id = 1001U;
    const uint64_t plan_id = 17U;
    const LocalMotionObjectDescription description = {
        .object_id = persistent_id,
        .size_bytes = 32U,
        .initial_version = 9U,
        .initial_pool_id = 1U,
        .initially_resident = 1U,
        .retain_spill_copy = 1U,
    };
    uint8_t payload[32];
    uint8_t restored[32] = {0};
    for (uint32_t index = 0U; index < sizeof(payload); ++index) {
        payload[index] = (uint8_t)(index * 7U + 3U);
    }
    LocalMotionObjectSnapshot before = {0};
    LocalMotionObjectSnapshot after = {0};
    LocalMotionObjectSnapshot fetched = {0};
    LocalMotionTestStatistics before_statistics = {0};
    LocalMotionTestStatistics after_statistics = {0};
    const LocalMotionRuntimeAction fetch = {
        .object_id = plan_id,
        .kind = LOCALMOTION_RUNTIME_FETCH,
    };
    int failed = localmotion_register_object(fixture.runtime, &description) !=
            LOCALMOTION_STATUS_OK || localmotion_write_object(
            fixture.runtime, persistent_id, 1U, payload, sizeof(payload)
        ) != LOCALMOTION_STATUS_OK || localmotion_object_snapshot(
            fixture.runtime, persistent_id, &before
        ) != LOCALMOTION_STATUS_OK || localmotion_test_statistics(fixture.runtime, &before_statistics) != LOCALMOTION_STATUS_OK || localmotion_rekey_object(
            fixture.runtime, persistent_id, plan_id
        ) != LOCALMOTION_STATUS_OK || localmotion_object_snapshot(
            fixture.runtime, persistent_id, &after
        ) != LOCALMOTION_STATUS_INVALID_STATE || localmotion_object_snapshot(
            fixture.runtime, plan_id, &after
        ) != LOCALMOTION_STATUS_OK || localmotion_test_statistics(fixture.runtime, &after_statistics) != LOCALMOTION_STATUS_OK || after.object_id != plan_id ||
        after.spill_pointer != before.spill_pointer ||
        after.spill_version != before.spill_version ||
        after.authoritative_version != before.authoritative_version ||
        after_statistics.spill.allocated_bytes !=
            before_statistics.spill.allocated_bytes ||
        after_statistics.runtime.registered_objects !=
            before_statistics.runtime.registered_objects || localmotion_read_object(
            fixture.runtime, plan_id, 1U, restored, sizeof(restored)
        ) != LOCALMOTION_STATUS_OK ||
        memcmp(payload, restored, sizeof(payload)) != 0 ||
        localmotion_test_submit_actions(
            fixture.runtime, 1U, fixture.compute, &fetch, 1U
        ) != LOCALMOTION_STATUS_OK || localmotion_runtime_wait_idle(
            fixture.runtime
        ) != LOCALMOTION_STATUS_OK || localmotion_object_snapshot(
            fixture.runtime, plan_id, &fetched
        ) != LOCALMOTION_STATUS_OK ||
        fetched.residency != LOCALMOTION_OBJECT_EXECUTION_READY ||
        fetched.execution_pointer == NULL ||
        memcmp(payload, fetched.execution_pointer, sizeof(payload)) != 0;
    fixture_destroy(&fixture);
    return failed ? -1 : 0;
}

static int fetch_window_is_submitted_without_wire_blocking(void) {
    LocalMotionBackend mock = {0};
    LocalMotionRuntime *runtime = NULL;
    LocalMotionBackendStream compute = 0U;
    const LocalMotionMockBackendConfig backend_config = {
        .fetch_delay_nanoseconds = 100000000U,
        .event_delay_nanoseconds = 50000000U,
    };
    if (localmotion_mock_backend_create(&backend_config, &mock) != 0) {
        return -1;
    }
    if (localmotion_test_create_runtime(&mock, 128U, 128U, 1U, 100000U, &runtime
        ) !=
            LOCALMOTION_STATUS_OK ||
        mock.create_stream(mock.state, &compute) != 0) {
        localmotion_test_destroy_runtime(runtime);
        localmotion_backend_destroy(&mock);
        return -1;
    }
    const LocalMotionObjectDescription objects[] = {
        {
            .object_id = 1U,
            .size_bytes = 32U,
            .initial_pool_id = 1U,
            .initially_resident = 1U,
        },
        {
            .object_id = 2U,
            .size_bytes = 32U,
            .initial_pool_id = 1U,
            .initially_resident = 1U,
        },
    };
    const LocalMotionRuntimeAction actions[] = {
        {.object_id = 1U, .kind = LOCALMOTION_RUNTIME_FETCH},
        {.object_id = 2U, .kind = LOCALMOTION_RUNTIME_FETCH},
    };
    int failed = localmotion_register_object(runtime, &objects[0]) !=
            LOCALMOTION_STATUS_OK ||
        localmotion_register_object(runtime, &objects[1]) !=
            LOCALMOTION_STATUS_OK ||
        localmotion_test_submit_actions(
            runtime, 1U, compute, actions, 2U
        ) != LOCALMOTION_STATUS_OK;
    sleep_milliseconds(5U);
    LocalMotionTestStatistics statistics = {0};
    failed = failed || localmotion_test_statistics(runtime, &statistics) !=
            LOCALMOTION_STATUS_OK ||
        statistics.execution.live_allocations != 2U ||
        statistics.execution.allocated_bytes != 64U ||
        statistics.runtime.fetch_transfers != 2U;
    sleep_milliseconds(60U);
    failed = failed || localmotion_test_statistics(runtime, &statistics) !=
            LOCALMOTION_STATUS_OK ||
        statistics.execution.live_allocations != 2U ||
        statistics.execution.allocated_bytes != 64U ||
        statistics.runtime.fetch_transfers != 2U;
    const uint64_t input = 2U;
    const LocalMotionTaskDescription consumer = {
        .task_id = 2U,
        .input_object_ids = &input,
        .input_count = 1U,
    };
    LocalMotionObjectBinding binding = {0};
    struct timespec started = {0};
    struct timespec finished = {0};
    (void)clock_gettime(CLOCK_MONOTONIC, &started);
    failed = failed || localmotion_test_admit_task(runtime, &consumer) !=
            LOCALMOTION_STATUS_OK || localmotion_test_before_task(
            runtime, consumer.task_id, compute, &binding, 1U
        ) != LOCALMOTION_STATUS_OK;
    (void)clock_gettime(CLOCK_MONOTONIC, &finished);
    const uint64_t elapsed_nanoseconds =
        ((uint64_t)finished.tv_sec - (uint64_t)started.tv_sec) * 1000000000U +
        (uint64_t)finished.tv_nsec - (uint64_t)started.tv_nsec;
    failed = failed || elapsed_nanoseconds > 30000000U ||
        binding.object_id != 2U;
    failed = failed || localmotion_abort_task_handle(
            runtime,
            localmotion_test_task_handle(runtime, consumer.task_id)
        ) != LOCALMOTION_STATUS_OK;
    failed = failed || localmotion_runtime_wait_idle(runtime) !=
            LOCALMOTION_STATUS_OK ||
        localmotion_test_statistics(runtime, &statistics) !=
            LOCALMOTION_STATUS_OK ||
        statistics.execution.live_allocations != 2U ||
        statistics.runtime.fetch_transfers != 2U;
    if (failed) {
        fprintf(
            stderr,
            "fetch window mismatch: live=%llu, allocated=%llu, fetches=%llu\n",
            (unsigned long long)statistics.execution.live_allocations,
            (unsigned long long)statistics.execution.allocated_bytes,
            (unsigned long long)statistics.runtime.fetch_transfers
        );
    }
    localmotion_test_destroy_runtime(runtime);
    (void)mock.destroy_stream(mock.state, compute);
    localmotion_backend_destroy(&mock);
    return failed ? -1 : 0;
}

static int inflight_fetch_transfers_to_caller(void) {
    LocalMotionBackend mock = {0};
    LocalMotionRuntime *runtime = NULL;
    LocalMotionBackendStream compute = 0U;
    const LocalMotionMockBackendConfig backend_config = {
        .fetch_delay_nanoseconds = 100000000U,
        .event_delay_nanoseconds = 50000000U,
    };
    if (localmotion_mock_backend_create(&backend_config, &mock) != 0) {
        return -1;
    }
    if (localmotion_test_create_runtime(&mock, 128U, 128U, 1U, 100000U, &runtime
        ) !=
            LOCALMOTION_STATUS_OK ||
        mock.create_stream(mock.state, &compute) != 0) {
        localmotion_test_destroy_runtime(runtime);
        localmotion_backend_destroy(&mock);
        return -1;
    }
    const LocalMotionObjectDescription object = {
        .object_id = 71U,
        .size_bytes = 32U,
        .initial_pool_id = 1U,
        .initially_resident = 1U,
    };
    const LocalMotionRuntimeAction fetch = {
        .object_id = object.object_id,
        .kind = LOCALMOTION_RUNTIME_FETCH,
    };
    LocalMotionObjectBinding binding = {0};
    LocalMotionAllocation caller = {0};
    LocalMotionObjectSnapshot snapshot = {0};
    LocalMotionTestStatistics statistics = {0};
    struct timespec handoff_started = {0};
    struct timespec handoff_finished = {0};
    const LocalMotionTaskDescription consumer = {
        .task_id = 2U,
        .input_object_ids = &object.object_id,
        .input_count = 1U,
    };
    int failed = localmotion_register_object(runtime, &object) !=
            LOCALMOTION_STATUS_OK ||
        localmotion_test_submit_actions(
            runtime, 1U, compute, &fetch, 1U
        ) != LOCALMOTION_STATUS_OK || localmotion_test_admit_task(
            runtime, &consumer
        ) != LOCALMOTION_STATUS_OK || localmotion_test_before_task(
            runtime, consumer.task_id, compute, &binding, 1U
        ) != LOCALMOTION_STATUS_OK || localmotion_test_after_task(
            runtime, consumer.task_id, compute
        ) != LOCALMOTION_STATUS_OK;
    (void)clock_gettime(CLOCK_MONOTONIC, &handoff_started);
    failed = failed || localmotion_test_transfer_object_to_caller(
            runtime, object.object_id, compute, &caller
        ) != LOCALMOTION_STATUS_OK;
    (void)clock_gettime(CLOCK_MONOTONIC, &handoff_finished);
    const uint64_t handoff_nanoseconds =
        ((uint64_t)handoff_finished.tv_sec -
         (uint64_t)handoff_started.tv_sec) * 1000000000U +
        (uint64_t)handoff_finished.tv_nsec -
        (uint64_t)handoff_started.tv_nsec;
    failed = failed || handoff_nanoseconds > 30000000U ||
        caller.allocation_id != binding.allocation_id ||
        localmotion_object_snapshot(
            runtime, object.object_id, &snapshot
        ) != LOCALMOTION_STATUS_OK ||
        snapshot.residency != LOCALMOTION_OBJECT_RELEASED ||
        snapshot.execution_pointer != NULL ||
        localmotion_memory_pool_free(runtime, 0U, caller.allocation_id, compute) !=
            LOCALMOTION_STATUS_OK ||
        localmotion_runtime_wait_idle(runtime) != LOCALMOTION_STATUS_OK ||
        localmotion_test_statistics(runtime, &statistics) !=
            LOCALMOTION_STATUS_OK ||
        statistics.runtime.fetch_transfers != 1U ||
        statistics.execution.live_allocations != 0U;
    localmotion_test_destroy_runtime(runtime);
    (void)mock.destroy_stream(mock.state, compute);
    localmotion_backend_destroy(&mock);
    return failed ? -1 : 0;
}

static int evict_window_is_enqueued_without_dispatch_serialization(void) {
    LocalMotionBackend mock = {0};
    LocalMotionRuntime *runtime = NULL;
    LocalMotionBackendStream compute = 0U;
    const LocalMotionMockBackendConfig backend_config = {
        .evict_delay_nanoseconds = 100000000U,
        .event_delay_nanoseconds = 50000000U,
    };
    if (localmotion_mock_backend_create(&backend_config, &mock) != 0) {
        return -1;
    }
    if (localmotion_test_create_runtime(&mock, 128U, 128U, 1U, 100000U, &runtime
        ) !=
            LOCALMOTION_STATUS_OK ||
        mock.create_stream(mock.state, &compute) != 0) {
        localmotion_test_destroy_runtime(runtime);
        localmotion_backend_destroy(&mock);
        return -1;
    }
    const LocalMotionObjectDescription objects[] = {
        {.object_id = 1U, .size_bytes = 32U},
        {.object_id = 2U, .size_bytes = 32U},
    };
    LocalMotionAllocation allocations[2] = {{0}};
    const LocalMotionRuntimeAction actions[] = {
        {.object_id = 1U, .kind = LOCALMOTION_RUNTIME_EVICT},
        {.object_id = 2U, .kind = LOCALMOTION_RUNTIME_EVICT},
    };
    int failed = 0;
    for (uint32_t index = 0U; index < 2U; ++index) {
        failed = failed || localmotion_register_object(runtime, &objects[index]) !=
                LOCALMOTION_STATUS_OK ||
            localmotion_memory_pool_allocate(runtime, 0U, 32U, 1U, compute, &allocations[index]
            ) != LOCALMOTION_STATUS_OK ||
            localmotion_test_publish_initial(
                runtime, objects[index].object_id,
                allocations[index].pointer, NULL
            ) != LOCALMOTION_STATUS_OK;
    }
    failed = failed || localmotion_test_submit_actions(
            runtime, 1U, compute, actions, 2U
        ) != LOCALMOTION_STATUS_OK;
    sleep_milliseconds(5U);
    LocalMotionTestStatistics statistics = {0};
    failed = failed || localmotion_test_statistics(runtime, &statistics) !=
            LOCALMOTION_STATUS_OK ||
        statistics.spill.allocated_bytes != 64U ||
        statistics.runtime.evict_transfers != 0U;
    sleep_milliseconds(60U);
    failed = failed || localmotion_test_statistics(runtime, &statistics) !=
            LOCALMOTION_STATUS_OK ||
        statistics.spill.allocated_bytes != 64U ||
        statistics.runtime.evict_transfers != 2U;
    failed = failed || localmotion_runtime_wait_idle(runtime) !=
            LOCALMOTION_STATUS_OK ||
        localmotion_test_statistics(runtime, &statistics) !=
            LOCALMOTION_STATUS_OK ||
        statistics.spill.allocated_bytes != 64U ||
        statistics.runtime.evict_transfers != 2U;
    if (failed) {
        fprintf(
            stderr,
            "evict window mismatch: spill=%llu, evicts=%llu\n",
            (unsigned long long)statistics.spill.allocated_bytes,
            (unsigned long long)statistics.runtime.evict_transfers
        );
    }
    localmotion_test_destroy_runtime(runtime);
    (void)mock.destroy_stream(mock.state, compute);
    localmotion_backend_destroy(&mock);
    return failed ? -1 : 0;
}

static int trigger_reservation_failure_reports_no_progress(void) {
    Fixture fixture = {0};
    if (fixture_create(&fixture) != 0) {
        return -1;
    }
    const LocalMotionObjectDescription objects[] = {
        {
            .object_id = 1U,
            .size_bytes = 80U,
            .initial_pool_id = 1U,
            .initially_resident = 1U,
        },
        {
            .object_id = 2U,
            .size_bytes = 80U,
            .initial_pool_id = 1U,
            .initially_resident = 1U,
        },
    };
    const LocalMotionRuntimeAction actions[] = {
        {.object_id = 1U, .kind = LOCALMOTION_RUNTIME_FETCH},
        {.object_id = 2U, .kind = LOCALMOTION_RUNTIME_FETCH},
    };
    int failed = localmotion_register_object(fixture.runtime, &objects[0]) !=
            LOCALMOTION_STATUS_OK ||
        localmotion_register_object(fixture.runtime, &objects[1]) !=
            LOCALMOTION_STATUS_OK ||
        localmotion_test_submit_actions(
            fixture.runtime, 1U, fixture.compute, actions, 2U
        ) != LOCALMOTION_STATUS_NO_PROGRESS;
    LocalMotionRuntimeFailure failure = {0};
    failed = failed || localmotion_runtime_failure(
            fixture.runtime, &failure
        ) != LOCALMOTION_STATUS_OK ||
        failure.status != LOCALMOTION_STATUS_NO_PROGRESS ||
        failure.object_id != 2U || failure.requested_bytes != 80U ||
        failure.free_bytes != 48U ||
        failure.largest_free_range_bytes != 48U;
    if (failed) {
        fprintf(
            stderr,
            "trigger reservation mismatch: status=%u, object=%llu, requested=%llu, free=%llu, largest=%llu\n",
            (unsigned)failure.status,
            (unsigned long long)failure.object_id,
            (unsigned long long)failure.requested_bytes,
            (unsigned long long)failure.free_bytes,
            (unsigned long long)failure.largest_free_range_bytes
        );
    }
    fixture_destroy(&fixture);
    return failed ? -1 : 0;
}

static int invalid_action(
    uint8_t initially_resident,
    uint8_t action_kind
) {
    Fixture fixture = {0};
    if (fixture_create(&fixture) != 0) {
        return -1;
    }
    const LocalMotionObjectDescription object = {
        .object_id = 1U,
        .size_bytes = 32U,
        .initially_resident = initially_resident,
    };
    const LocalMotionRuntimeAction action = {
        .object_id = object.object_id,
        .kind = action_kind,
    };
    int result = 0;
    if (localmotion_register_object(fixture.runtime, &object) !=
            LOCALMOTION_STATUS_OK ||
        localmotion_test_submit_actions(
            fixture.runtime, 1U, fixture.compute, &action, 1U
        ) != LOCALMOTION_STATUS_PLAN_VIOLATION) {
        result = -1;
    }
    LocalMotionRuntimeFailure failure = {0};
    if (localmotion_runtime_failure(fixture.runtime, &failure) !=
            LOCALMOTION_STATUS_OK ||
        failure.object_id != object.object_id) {
        result = -1;
    }
    fixture_destroy(&fixture);
    return result;
}

static int invalid_before_task(uint8_t initially_resident) {
    Fixture fixture = {0};
    if (fixture_create(&fixture) != 0) {
        return -1;
    }
    const LocalMotionObjectDescription object = {
        .object_id = 1U,
        .size_bytes = 32U,
        .initially_resident = initially_resident,
    };
    const uint64_t input = object.object_id;
    const LocalMotionTaskDescription task = {
        .task_id = 1U,
        .input_object_ids = &input,
        .input_count = 1U,
    };
    LocalMotionObjectBinding binding = {0};
    int result = 0;
    if (localmotion_register_object(fixture.runtime, &object) !=
            LOCALMOTION_STATUS_OK ||
        localmotion_test_admit_task(fixture.runtime, &task) !=
            LOCALMOTION_STATUS_OK || localmotion_test_before_task(
            fixture.runtime, task.task_id, fixture.compute, &binding, 1U
        ) != LOCALMOTION_STATUS_PLAN_VIOLATION) {
        result = -1;
    }
    fixture_destroy(&fixture);
    return result;
}

static int duplicate_action(void) {
    Fixture fixture = {0};
    if (fixture_create(&fixture) != 0) {
        return -1;
    }
    const LocalMotionObjectDescription object = {
        .object_id = 1U,
        .size_bytes = 32U,
        .initial_pool_id = 1U,
        .initially_resident = 1U,
    };
    LocalMotionAllocation allocation = {0};
    const LocalMotionRuntimeAction actions[] = {
        {.object_id = 1U, .kind = LOCALMOTION_RUNTIME_RELEASE},
        {.object_id = 1U, .kind = LOCALMOTION_RUNTIME_EVICT},
    };
    const LocalMotionStatus register_status = localmotion_register_object(
        fixture.runtime, &object
    );
    const LocalMotionStatus allocate_status =
        localmotion_memory_pool_allocate(
            fixture.runtime, 0U, 32U, 1U, fixture.compute, &allocation
        );
    const LocalMotionStatus publish_status = allocate_status ==
            LOCALMOTION_STATUS_OK
        ? localmotion_test_publish_initial(
              fixture.runtime, object.object_id, allocation.pointer, NULL
          )
        : allocate_status;
    const LocalMotionStatus action_status = publish_status ==
            LOCALMOTION_STATUS_OK
        ? localmotion_test_submit_actions(
              fixture.runtime, 1U, fixture.compute, actions, 2U
          )
        : publish_status;
    const int result = register_status != LOCALMOTION_STATUS_OK ||
        allocate_status != LOCALMOTION_STATUS_OK ||
        publish_status != LOCALMOTION_STATUS_OK ||
        action_status != LOCALMOTION_STATUS_PLAN_VIOLATION;
    if (result) {
        fprintf(
            stderr,
            "duplicate action statuses: register=%u allocate=%u publish=%u "
            "action=%u\n",
            (unsigned)register_status,
            (unsigned)allocate_status,
            (unsigned)publish_status,
            (unsigned)action_status
        );
    }
    fixture_destroy(&fixture);
    return result;
}

static int output_allocation_handoff(void) {
    Fixture fixture = {0};
    if (fixture_create(&fixture) != 0) {
        return -1;
    }
    const LocalMotionObjectDescription source = {
        .object_id = 1U,
        .size_bytes = 32U,
    };
    const LocalMotionObjectDescription target = {
        .object_id = 2U,
        .size_bytes = 32U,
    };
    LocalMotionAllocation allocation = {0};
    LocalMotionObjectBinding input = {0};
    const uint64_t input_id = source.object_id;
    const LocalMotionRuntimeAction release = {
        .object_id = source.object_id,
        .kind = LOCALMOTION_RUNTIME_RELEASE,
    };
    const LocalMotionTaskPublicationDescription publication = {
        .object_id = target.object_id,
        .kind = LOCALMOTION_TASK_PUBLICATION_BIND,
    };
    const LocalMotionTaskDescription task = {
        .task_id = 9U,
        .input_object_ids = &input_id,
        .input_count = 1U,
        .actions = &release,
        .action_count = 1U,
        .publications = &publication,
        .publication_count = 1U,
    };
    int result = 0;
    if (localmotion_register_object(fixture.runtime, &source) !=
            LOCALMOTION_STATUS_OK ||
        localmotion_register_object(fixture.runtime, &target) !=
            LOCALMOTION_STATUS_OK ||
        localmotion_memory_pool_allocate(fixture.runtime, 0U, 32U, 1U, fixture.compute, &allocation
        ) != LOCALMOTION_STATUS_OK ||
        localmotion_test_publish_initial(
            fixture.runtime, source.object_id, allocation.pointer, NULL
        ) != LOCALMOTION_STATUS_OK ||
        localmotion_test_admit_task(fixture.runtime, &task) !=
            LOCALMOTION_STATUS_OK || localmotion_test_before_task(
            fixture.runtime, task.task_id, fixture.compute, &input, 1U
        ) != LOCALMOTION_STATUS_OK ||
        localmotion_task_publish_allocation(
            fixture.runtime,
            localmotion_test_task_handle(fixture.runtime, task.task_id),
            0U,
            allocation.pointer,
            &input
        ) != LOCALMOTION_STATUS_OK ||
        localmotion_test_after_task(
            fixture.runtime, task.task_id, fixture.compute
        ) != LOCALMOTION_STATUS_OK ||
        localmotion_runtime_wait_idle(fixture.runtime) !=
            LOCALMOTION_STATUS_OK) {
        result = -1;
        goto done;
    }
    LocalMotionObjectSnapshot source_snapshot = {0};
    LocalMotionObjectSnapshot target_snapshot = {0};
    if (localmotion_object_snapshot(
            fixture.runtime, source.object_id, &source_snapshot
        ) != LOCALMOTION_STATUS_OK ||
        localmotion_object_snapshot(
            fixture.runtime, target.object_id, &target_snapshot
        ) != LOCALMOTION_STATUS_OK ||
        source_snapshot.residency != LOCALMOTION_OBJECT_RELEASED ||
        source_snapshot.execution_pointer != NULL ||
        target_snapshot.residency != LOCALMOTION_OBJECT_EXECUTION_READY ||
        target_snapshot.execution_pointer != allocation.pointer ||
        target_snapshot.allocation_id != allocation.allocation_id) {
        result = -1;
    }

done:
    fixture_destroy(&fixture);
    return result;
}

static int output_handoff_requires_admitted_release(void) {
    Fixture fixture = {0};
    if (fixture_create(&fixture) != 0) {
        return -1;
    }
    const LocalMotionObjectDescription source = {
        .object_id = 11U,
        .size_bytes = 32U,
    };
    const LocalMotionObjectDescription target = {
        .object_id = 12U,
        .size_bytes = 32U,
    };
    const uint64_t input_id = source.object_id;
    const LocalMotionTaskPublicationDescription publication = {
        .object_id = target.object_id,
        .kind = LOCALMOTION_TASK_PUBLICATION_BIND,
    };
    const LocalMotionTaskDescription task = {
        .task_id = 19U,
        .input_object_ids = &input_id,
        .input_count = 1U,
        .publications = &publication,
        .publication_count = 1U,
    };
    LocalMotionAllocation allocation = {0};
    LocalMotionObjectBinding binding = {0};
    int failed = localmotion_register_object(fixture.runtime, &source) !=
            LOCALMOTION_STATUS_OK ||
        localmotion_register_object(fixture.runtime, &target) !=
            LOCALMOTION_STATUS_OK ||
        localmotion_memory_pool_allocate(
            fixture.runtime, 0U, 32U, 1U, fixture.compute, &allocation
        ) != LOCALMOTION_STATUS_OK ||
        localmotion_test_publish_initial(
            fixture.runtime, source.object_id, allocation.pointer, NULL
        ) != LOCALMOTION_STATUS_OK ||
        localmotion_test_admit_task(fixture.runtime, &task) !=
            LOCALMOTION_STATUS_OK ||
        localmotion_test_before_task(
            fixture.runtime, task.task_id, fixture.compute, &binding, 1U
        ) != LOCALMOTION_STATUS_OK ||
        localmotion_task_publish_allocation(
            fixture.runtime,
            localmotion_test_task_handle(fixture.runtime, task.task_id),
            0U,
            allocation.pointer,
            &binding
        ) != LOCALMOTION_STATUS_PLAN_VIOLATION ||
        localmotion_abort_task_handle(
            fixture.runtime,
            localmotion_test_task_handle(fixture.runtime, task.task_id)
        ) != LOCALMOTION_STATUS_OK;
    LocalMotionObjectSnapshot source_snapshot = {0};
    LocalMotionObjectSnapshot target_snapshot = {0};
    failed = failed || localmotion_object_snapshot(
            fixture.runtime, source.object_id, &source_snapshot
        ) != LOCALMOTION_STATUS_OK ||
        localmotion_object_snapshot(
            fixture.runtime, target.object_id, &target_snapshot
        ) != LOCALMOTION_STATUS_OK ||
        source_snapshot.execution_pointer != allocation.pointer ||
        target_snapshot.execution_pointer != NULL;
    fixture_destroy(&fixture);
    return failed ? -1 : 0;
}

static int chained_output_allocation_handoff(void) {
    LocalMotionBackend mock = {0};
    LocalMotionRuntime *runtime = NULL;
    LocalMotionBackendStream compute = 0U;
    const LocalMotionMockBackendConfig backend_config = {
        /* Keep the first release pending while the dispatcher submits the
         * second zero-copy handoff on the same ordered compute stream. */
        .event_delay_nanoseconds = 50000000U,
    };
    if (localmotion_mock_backend_create(&backend_config, &mock) != 0) {
        return -1;
    }
    if (localmotion_test_create_runtime(&mock, 128U, 128U, 1U, 1000U, &runtime
        ) !=
            LOCALMOTION_STATUS_OK ||
        mock.create_stream(mock.state, &compute) != 0) {
        localmotion_test_destroy_runtime(runtime);
        localmotion_backend_destroy(&mock);
        return -1;
    }

    const LocalMotionObjectDescription objects[] = {
        {.object_id = 1U, .size_bytes = 32U},
        {.object_id = 2U, .size_bytes = 32U},
        {.object_id = 3U, .size_bytes = 32U},
    };
    LocalMotionAllocation allocation = {0};
    LocalMotionObjectBinding binding = {0};
    const uint64_t first_input = 1U;
    const uint64_t second_input = 2U;
    const LocalMotionRuntimeAction first_release = {
        .object_id = 1U,
        .kind = LOCALMOTION_RUNTIME_RELEASE,
    };
    const LocalMotionRuntimeAction second_release = {
        .object_id = 2U,
        .kind = LOCALMOTION_RUNTIME_RELEASE,
    };
    const LocalMotionTaskPublicationDescription first_publication = {
        .object_id = 2U,
        .kind = LOCALMOTION_TASK_PUBLICATION_BIND,
    };
    const LocalMotionTaskPublicationDescription second_publication = {
        .object_id = 3U,
        .kind = LOCALMOTION_TASK_PUBLICATION_BIND,
    };
    const LocalMotionTaskDescription first_execution = {
        .task_id = 9U,
        .input_object_ids = &first_input,
        .input_count = 1U,
        .actions = &first_release,
        .action_count = 1U,
        .publications = &first_publication,
        .publication_count = 1U,
    };
    const LocalMotionTaskDescription second_execution = {
        .task_id = 10U,
        .input_object_ids = &second_input,
        .input_count = 1U,
        .actions = &second_release,
        .action_count = 1U,
        .publications = &second_publication,
        .publication_count = 1U,
    };
    int failed = 0;
    for (uint32_t index = 0U; index < 3U; ++index) {
        failed = failed || localmotion_register_object(runtime, &objects[index]) !=
            LOCALMOTION_STATUS_OK;
    }
    failed = failed || localmotion_memory_pool_allocate(runtime, 0U, 32U, 1U, compute, &allocation
        ) != LOCALMOTION_STATUS_OK || localmotion_test_publish_initial(
            runtime, 1U, allocation.pointer, NULL
        ) != LOCALMOTION_STATUS_OK || localmotion_test_admit_task(
            runtime, &first_execution
        ) != LOCALMOTION_STATUS_OK || localmotion_test_admit_task(
            runtime, &second_execution
        ) != LOCALMOTION_STATUS_OK || localmotion_test_before_task(
            runtime, 9U, compute, &binding, 1U
        ) != LOCALMOTION_STATUS_OK || localmotion_task_publish_allocation(
            runtime,
            localmotion_test_task_handle(runtime, 9U),
            0U,
            allocation.pointer,
            &binding
        ) != LOCALMOTION_STATUS_OK || localmotion_test_after_task(
            runtime, 9U, compute
        ) != LOCALMOTION_STATUS_OK || localmotion_test_before_task(
            runtime, 10U, compute, &binding, 1U
        ) != LOCALMOTION_STATUS_OK || localmotion_task_publish_allocation(
            runtime,
            localmotion_test_task_handle(runtime, 10U),
            0U,
            allocation.pointer,
            &binding
        ) != LOCALMOTION_STATUS_OK || localmotion_test_after_task(
            runtime, 10U, compute
        ) != LOCALMOTION_STATUS_OK || localmotion_runtime_wait_idle(runtime) !=
            LOCALMOTION_STATUS_OK;

    LocalMotionObjectSnapshot snapshots[3] = {{0}};
    for (uint32_t index = 0U; index < 3U; ++index) {
        failed = failed || localmotion_object_snapshot(
                runtime, objects[index].object_id, &snapshots[index]
            ) != LOCALMOTION_STATUS_OK;
    }
    failed = failed || snapshots[0].residency != LOCALMOTION_OBJECT_RELEASED ||
        snapshots[1].residency != LOCALMOTION_OBJECT_RELEASED ||
        snapshots[2].residency != LOCALMOTION_OBJECT_EXECUTION_READY ||
        snapshots[2].execution_pointer != allocation.pointer ||
        snapshots[2].allocation_id != allocation.allocation_id;

    localmotion_test_destroy_runtime(runtime);
    if (compute != 0U) {
        (void)mock.destroy_stream(mock.state, compute);
    }
    localmotion_backend_destroy(&mock);
    return failed ? -1 : 0;
}

static int valid_transition_paths(void) {
    Fixture fixture = {0};
    if (fixture_create(&fixture) != 0) {
        return -1;
    }
    const LocalMotionObjectDescription retained = {
        .object_id = 1U,
        .size_bytes = 32U,
        .retain_spill_copy = 1U,
        .initial_pool_id = 1U,
        .initially_resident = 1U,
    };
    const LocalMotionObjectDescription temporary_spill = {
        .object_id = 2U,
        .size_bytes = 32U,
        .initial_pool_id = 1U,
        .initially_resident = 1U,
    };
    const LocalMotionObjectDescription device_created = {
        .object_id = 3U,
        .size_bytes = 32U,
    };
    LocalMotionAllocation first = {0};
    LocalMotionAllocation third = {0};
    int result = 0;
    if (localmotion_register_object(fixture.runtime, &retained) !=
            LOCALMOTION_STATUS_OK ||
        localmotion_register_object(fixture.runtime, &temporary_spill) !=
            LOCALMOTION_STATUS_OK ||
        localmotion_register_object(fixture.runtime, &device_created) !=
            LOCALMOTION_STATUS_OK ||
        localmotion_memory_pool_allocate(fixture.runtime, 0U, 32U, 1U, fixture.compute, &first
        ) != LOCALMOTION_STATUS_OK ||
        localmotion_test_publish_initial(
            fixture.runtime, retained.object_id, first.pointer, NULL
        ) != LOCALMOTION_STATUS_OK) {
        result = -1;
        goto done;
    }
    const LocalMotionRuntimeAction release = {
        .object_id = retained.object_id,
        .kind = LOCALMOTION_RUNTIME_RELEASE,
    };
    if (localmotion_test_submit_actions(
            fixture.runtime, 1U, fixture.compute, &release, 1U
        ) != LOCALMOTION_STATUS_OK ||
        localmotion_runtime_wait_idle(fixture.runtime) != LOCALMOTION_STATUS_OK) {
        result = -1;
        goto done;
    }
    LocalMotionObjectSnapshot snapshot = {0};
    if (localmotion_object_snapshot(
            fixture.runtime, retained.object_id, &snapshot
        ) != LOCALMOTION_STATUS_OK ||
        snapshot.residency != LOCALMOTION_OBJECT_SPILL_ONLY ||
        !snapshot.spill_current) {
        result = -1;
        goto done;
    }
    LocalMotionAllocation retired = {0};
    if (localmotion_memory_pool_allocation_for_pointer(fixture.runtime, 0U, first.pointer, &retired
        ) != LOCALMOTION_STATUS_OK ||
        retired.allocation_id != first.allocation_id ||
        localmotion_memory_pool_free(fixture.runtime, 0U, first.allocation_id, fixture.compute
        ) != LOCALMOTION_STATUS_OK ||
        localmotion_memory_pool_free(fixture.runtime, 0U, first.allocation_id, fixture.compute
        ) != LOCALMOTION_STATUS_INVALID_STATE) {
        result = -1;
        goto done;
    }
    /* The explicit test plan owns every object referenced by its admitted
     * records. Drop that owner before asserting final-registration release. */
    if (localmotion_test_clear_plan(fixture.runtime) !=
            LOCALMOTION_STATUS_OK ||
        localmotion_unregister_object(
            fixture.runtime, retained.object_id
        ) != LOCALMOTION_STATUS_OK ||
        localmotion_object_snapshot(
            fixture.runtime, retained.object_id, &snapshot
        ) != LOCALMOTION_STATUS_INVALID_STATE ||
        localmotion_register_object(fixture.runtime, &retained) !=
            LOCALMOTION_STATUS_OK ||
        localmotion_register_object(fixture.runtime, &retained) !=
            LOCALMOTION_STATUS_INVALID_STATE ||
        localmotion_object_snapshot(
            fixture.runtime, retained.object_id, &snapshot
        ) != LOCALMOTION_STATUS_OK ||
        snapshot.residency != LOCALMOTION_OBJECT_SPILL_ONLY ||
        localmotion_unregister_object(
            fixture.runtime, retained.object_id
        ) != LOCALMOTION_STATUS_OK) {
        result = -1;
        goto done;
    }
    const LocalMotionRuntimeAction fetch = {
        .object_id = temporary_spill.object_id,
        .kind = LOCALMOTION_RUNTIME_FETCH,
    };
    if (localmotion_test_submit_actions(
            fixture.runtime, 2U, fixture.compute, &fetch, 1U
        ) != LOCALMOTION_STATUS_OK ||
        localmotion_runtime_wait_idle(fixture.runtime) != LOCALMOTION_STATUS_OK ||
        localmotion_object_snapshot(
            fixture.runtime, temporary_spill.object_id, &snapshot
        ) != LOCALMOTION_STATUS_OK ||
        snapshot.residency != LOCALMOTION_OBJECT_EXECUTION_READY ||
        snapshot.has_spill_lease) {
        result = -1;
        goto done;
    }
    if (localmotion_memory_pool_allocate(fixture.runtime, 0U, 32U, 1U, fixture.compute, &third
        ) != LOCALMOTION_STATUS_OK ||
        localmotion_test_publish_initial(
            fixture.runtime, device_created.object_id, third.pointer, NULL
        ) != LOCALMOTION_STATUS_OK ||
        localmotion_object_snapshot(
            fixture.runtime, device_created.object_id, &snapshot
        ) != LOCALMOTION_STATUS_OK ||
        snapshot.residency != LOCALMOTION_OBJECT_EXECUTION_READY) {
        result = -1;
        goto done;
    }
    LocalMotionAllocation caller = {0};
    if (localmotion_test_transfer_object_to_caller(
            fixture.runtime, device_created.object_id, fixture.compute, &caller
        ) != LOCALMOTION_STATUS_OK ||
        caller.allocation_id != third.allocation_id ||
        localmotion_object_snapshot(
            fixture.runtime, device_created.object_id, &snapshot
        ) != LOCALMOTION_STATUS_OK ||
        snapshot.residency != LOCALMOTION_OBJECT_RELEASED ||
        localmotion_register_object(fixture.runtime, &device_created) !=
            LOCALMOTION_STATUS_INVALID_STATE ||
        localmotion_object_snapshot(
            fixture.runtime, device_created.object_id, &snapshot
        ) != LOCALMOTION_STATUS_OK ||
        snapshot.residency != LOCALMOTION_OBJECT_RELEASED ||
        localmotion_unregister_object(
            fixture.runtime, device_created.object_id
        ) != LOCALMOTION_STATUS_OK ||
        localmotion_memory_pool_free(fixture.runtime, 0U, caller.allocation_id, fixture.compute
        ) != LOCALMOTION_STATUS_OK) {
        result = -1;
    }

done:
    fixture_destroy(&fixture);
    return result;
}

static int immutable_execution_admission(void) {
    Fixture fixture = {0};
    if (fixture_create(&fixture) != 0) {
        return -1;
    }
    const LocalMotionObjectDescription description = {
        .object_id = 91U,
        .size_bytes = 32U,
    };
    LocalMotionAllocation allocation = {0};
    const uint64_t input = description.object_id;
    const LocalMotionTaskDescription execution = {
        .task_id = 17U,
        .input_object_ids = &input,
        .input_count = 1U,
    };
    const LocalMotionTaskDescription conflict = {
        .task_id = execution.task_id,
    };
    LocalMotionObjectBinding binding = {0};
    int failed = localmotion_register_object(
            fixture.runtime, &description
        ) != LOCALMOTION_STATUS_OK || localmotion_memory_pool_allocate(fixture.runtime, 0U, description.size_bytes, 1U, fixture.compute,
            &allocation
        ) != LOCALMOTION_STATUS_OK || localmotion_test_publish_initial(
            fixture.runtime, description.object_id, allocation.pointer, NULL
        ) != LOCALMOTION_STATUS_OK || localmotion_test_admit_task(
            fixture.runtime, &execution
        ) != LOCALMOTION_STATUS_OK || localmotion_test_admit_task(
            fixture.runtime, &execution
        ) != LOCALMOTION_STATUS_OK || localmotion_test_admit_task(
            fixture.runtime, &conflict
        ) != LOCALMOTION_STATUS_INVALID_STATE || localmotion_test_before_task(
            fixture.runtime, execution.task_id, fixture.compute, &binding, 1U
        ) != LOCALMOTION_STATUS_OK || binding.object_id != description.object_id ||
        binding.allocation_id != allocation.allocation_id ||
        localmotion_test_after_task(
            fixture.runtime, execution.task_id, fixture.compute
        ) != LOCALMOTION_STATUS_OK;
    fixture_destroy(&fixture);
    return failed ? -1 : 0;
}

static int caller_handoff_preserves_recurrent_object_identity(void) {
    Fixture fixture = {0};
    if (fixture_create(&fixture) != 0) {
        return -1;
    }
    const LocalMotionObjectDescription object = {
        .object_id = 92U,
        .size_bytes = 32U,
    };
    const LocalMotionRuntimeAction evict = {
        .object_id = object.object_id,
        .kind = LOCALMOTION_RUNTIME_EVICT,
    };
    const LocalMotionRuntimeAction fetch = {
        .object_id = object.object_id,
        .kind = LOCALMOTION_RUNTIME_FETCH,
    };
    const LocalMotionTaskDescription evict_task = {
        .task_id = 18U,
        .actions = &evict,
        .action_count = 1U,
    };
    const LocalMotionTaskDescription fetch_task = {
        .task_id = 19U,
        .actions = &fetch,
        .action_count = 1U,
    };
    int failed = localmotion_register_object(fixture.runtime, &object) !=
            LOCALMOTION_STATUS_OK || localmotion_test_admit_task(
            fixture.runtime, &evict_task
        ) != LOCALMOTION_STATUS_OK || localmotion_test_admit_task(
            fixture.runtime, &fetch_task
        ) != LOCALMOTION_STATUS_OK;
    for (uint32_t invocation = 0U; !failed && invocation < 64U; ++invocation) {
        LocalMotionAllocation produced = {0};
        LocalMotionAllocation caller = {0};
        LocalMotionObjectSnapshot snapshot = {0};
        failed = localmotion_memory_pool_allocate(
                fixture.runtime,
                0U,
                object.size_bytes,
                1U,
                fixture.compute,
                &produced
            ) != LOCALMOTION_STATUS_OK || localmotion_test_publish_initial(
                fixture.runtime, object.object_id, produced.pointer, NULL
            ) != LOCALMOTION_STATUS_OK || localmotion_test_before_task(
                fixture.runtime, evict_task.task_id, fixture.compute, NULL, 0U
            ) != LOCALMOTION_STATUS_OK || localmotion_test_after_task(
                fixture.runtime, evict_task.task_id, fixture.compute
            ) != LOCALMOTION_STATUS_OK || localmotion_test_before_task(
                fixture.runtime, fetch_task.task_id, fixture.compute, NULL, 0U
            ) != LOCALMOTION_STATUS_OK || localmotion_test_after_task(
                fixture.runtime, fetch_task.task_id, fixture.compute
            ) != LOCALMOTION_STATUS_OK ||
            localmotion_test_transfer_object_to_caller(
                fixture.runtime, object.object_id, fixture.compute, &caller
            ) != LOCALMOTION_STATUS_OK || localmotion_object_snapshot(
                fixture.runtime, object.object_id, &snapshot
            ) != LOCALMOTION_STATUS_OK ||
            snapshot.residency != LOCALMOTION_OBJECT_RELEASED ||
            snapshot.execution_pointer != NULL ||
            caller.allocation_id == LOCALMOTION_RUNTIME_NO_ID ||
            localmotion_memory_pool_free(
                fixture.runtime, 0U, caller.allocation_id, fixture.compute
            ) != LOCALMOTION_STATUS_OK || localmotion_runtime_wait_idle(
                fixture.runtime
            ) != LOCALMOTION_STATUS_OK;
    }
    LocalMotionTestStatistics statistics = {0};
    failed = failed || localmotion_test_statistics(fixture.runtime, &statistics) != LOCALMOTION_STATUS_OK || statistics.runtime.evict_transfers != 64U ||
        statistics.runtime.fetch_transfers != 64U;
    fixture_destroy(&fixture);
    return failed ? -1 : 0;
}

static int shared_task_completion_event_survives_action_reuse(void) {
    Fixture fixture = {0};
    if (fixture_create(&fixture) != 0) {
        return -1;
    }
    enum { OBJECT_COUNT = 8, INVOCATION_COUNT = 250 };
    LocalMotionObjectDescription objects[OBJECT_COUNT] = {{0}};
    LocalMotionRuntimeAction evictions[OBJECT_COUNT] = {{0}};
    LocalMotionRuntimeAction fetches[OBJECT_COUNT] = {{0}};
    LocalMotionAllocation allocations[OBJECT_COUNT] = {{0}};
    int failed = 0;
    for (uint32_t index = 0U; index < OBJECT_COUNT; ++index) {
        const uint64_t object_id = 300U + index;
        objects[index] = (LocalMotionObjectDescription){
            .object_id = object_id,
            .size_bytes = 8U,
        };
        evictions[index] = (LocalMotionRuntimeAction){
            .object_id = object_id,
            .kind = LOCALMOTION_RUNTIME_EVICT,
        };
        fetches[index] = (LocalMotionRuntimeAction){
            .object_id = object_id,
            .kind = LOCALMOTION_RUNTIME_FETCH,
        };
        failed = failed || localmotion_register_object(
                fixture.runtime, &objects[index]
            ) != LOCALMOTION_STATUS_OK || localmotion_memory_pool_allocate(fixture.runtime, 0U,
                objects[index].size_bytes,
                1U,
                fixture.compute,
                &allocations[index]
            ) != LOCALMOTION_STATUS_OK || localmotion_test_publish_initial(
                fixture.runtime,
                object_id,
                allocations[index].pointer, NULL
            ) != LOCALMOTION_STATUS_OK;
    }
    const LocalMotionTaskDescription evict_task = {
        .task_id = 301U,
        .actions = evictions,
        .action_count = OBJECT_COUNT,
    };
    const LocalMotionTaskDescription fetch_task = {
        .task_id = 302U,
        .actions = fetches,
        .action_count = OBJECT_COUNT,
    };
    failed = failed || localmotion_test_admit_task(
            fixture.runtime, &evict_task
        ) != LOCALMOTION_STATUS_OK || localmotion_test_admit_task(
            fixture.runtime, &fetch_task
        ) != LOCALMOTION_STATUS_OK;
    for (uint32_t invocation = 0U;
         !failed && invocation < INVOCATION_COUNT;
         ++invocation) {
        failed = localmotion_test_before_task(
                fixture.runtime,
                evict_task.task_id,
                fixture.compute,
                NULL,
                0U
            ) != LOCALMOTION_STATUS_OK || localmotion_test_after_task(
                fixture.runtime, evict_task.task_id, fixture.compute
            ) != LOCALMOTION_STATUS_OK || localmotion_test_before_task(
                fixture.runtime,
                fetch_task.task_id,
                fixture.compute,
                NULL,
                0U
            ) != LOCALMOTION_STATUS_OK || localmotion_test_after_task(
                fixture.runtime, fetch_task.task_id, fixture.compute
            ) != LOCALMOTION_STATUS_OK || localmotion_runtime_wait_idle(
                fixture.runtime
            ) != LOCALMOTION_STATUS_OK;
    }
    LocalMotionTestStatistics statistics = {0};
    failed = failed || localmotion_test_statistics(fixture.runtime, &statistics) != LOCALMOTION_STATUS_OK || statistics.runtime.evict_transfers !=
            (uint64_t)OBJECT_COUNT * INVOCATION_COUNT ||
        statistics.runtime.fetch_transfers !=
            (uint64_t)OBJECT_COUNT * INVOCATION_COUNT ||
        statistics.runtime.queued_actions != 0U ||
        statistics.runtime.pending_retirements != 0U;
    fixture_destroy(&fixture);
    return failed ? -1 : 0;
}

static int admitted_task_allocates_dynamic_ranges(void) {
    Fixture fixture = {0};
    if (fixture_create(&fixture) != 0) {
        return -1;
    }
    const LocalMotionTaskDescription execution = {
        .task_id = 51U,
        .maximum_requested_allocation_bytes = 40U,
        .maximum_charged_allocation_bytes = 40U,
        .live_requested_allocation_limit_bytes = 112U,
        .live_charged_allocation_limit_bytes = 112U,
    };
    LocalMotionAllocation first_workspace = {0};
    LocalMotionAllocation output = {0};
    LocalMotionAllocation second_workspace = {0};
    int failed = localmotion_test_admit_task(
            fixture.runtime, &execution
        ) != LOCALMOTION_STATUS_OK || localmotion_test_before_task(
            fixture.runtime, execution.task_id, fixture.compute, NULL, 0U
        ) != LOCALMOTION_STATUS_OK || localmotion_memory_pool_allocate(fixture.runtime, 0U, 40U, 1U, fixture.compute, &first_workspace
        ) != LOCALMOTION_STATUS_OK || localmotion_memory_pool_allocate(fixture.runtime, 0U, 32U, 1U, fixture.compute, &output
        ) != LOCALMOTION_STATUS_OK || localmotion_memory_pool_allocate(fixture.runtime, 0U, 40U, 1U, fixture.compute, &second_workspace
        ) != LOCALMOTION_STATUS_OK ||
        (uintptr_t)first_workspace.pointer >= (uintptr_t)output.pointer ||
        (uintptr_t)output.pointer >= (uintptr_t)second_workspace.pointer ||
        localmotion_test_after_task(
            fixture.runtime, execution.task_id, fixture.compute
        ) != LOCALMOTION_STATUS_OK;
    fixture_destroy(&fixture);
    return failed ? -1 : 0;
}

static int admitted_reuse_reacquires_retired_dynamic_range(void) {
    Fixture fixture = {0};
    if (fixture_create(&fixture) != 0) {
        return -1;
    }
    const LocalMotionTaskDescription first_execution = {
        .task_id = 61U,
        .maximum_requested_allocation_bytes = 64U,
        .maximum_charged_allocation_bytes = 64U,
        .live_requested_allocation_limit_bytes = 64U,
        .live_charged_allocation_limit_bytes = 64U,
    };
    const LocalMotionTaskDescription reuse_execution = {
        .task_id = 62U,
        .maximum_requested_allocation_bytes = 64U,
        .maximum_charged_allocation_bytes = 64U,
        .live_requested_allocation_limit_bytes = 64U,
        .live_charged_allocation_limit_bytes = 64U,
    };
    LocalMotionAllocation first = {0};
    LocalMotionAllocation reacquired = {0};
    LocalMotionTestStatistics retired_statistics = {0};
    int failed = localmotion_test_admit_task(
            fixture.runtime, &first_execution
        ) != LOCALMOTION_STATUS_OK || localmotion_test_admit_task(
            fixture.runtime, &reuse_execution
        ) != LOCALMOTION_STATUS_OK || localmotion_test_before_task(
            fixture.runtime, first_execution.task_id, fixture.compute, NULL, 0U
        ) != LOCALMOTION_STATUS_OK || localmotion_memory_pool_allocate(fixture.runtime, 0U, 64U, 1U, fixture.compute, &first
        ) != LOCALMOTION_STATUS_OK || localmotion_memory_pool_free(fixture.runtime, 0U, first.allocation_id, fixture.compute
        ) != LOCALMOTION_STATUS_OK || localmotion_test_after_task(
            fixture.runtime, first_execution.task_id, fixture.compute
        ) != LOCALMOTION_STATUS_OK || localmotion_runtime_wait_idle(
            fixture.runtime
        ) != LOCALMOTION_STATUS_OK || localmotion_test_statistics(fixture.runtime, &retired_statistics) != LOCALMOTION_STATUS_OK || retired_statistics.execution.allocated_bytes != 0U ||
        retired_statistics.runtime.pending_retirements != 0U || localmotion_test_before_task(
            fixture.runtime, reuse_execution.task_id, fixture.compute, NULL, 0U
        ) != LOCALMOTION_STATUS_OK || localmotion_memory_pool_allocate(fixture.runtime, 0U, 64U, 1U, fixture.compute, &reacquired
        ) != LOCALMOTION_STATUS_OK || reacquired.pointer != first.pointer ||
        reacquired.allocation_id == first.allocation_id || localmotion_memory_pool_free(fixture.runtime, 0U, reacquired.allocation_id, fixture.compute
        ) != LOCALMOTION_STATUS_OK || localmotion_test_after_task(
            fixture.runtime, reuse_execution.task_id, fixture.compute
        ) != LOCALMOTION_STATUS_OK || localmotion_runtime_wait_idle(
            fixture.runtime
        ) != LOCALMOTION_STATUS_OK;
    fixture_destroy(&fixture);
    return failed ? -1 : 0;
}

static int admitted_allocation_without_progress_reports_no_progress(void) {
    Fixture fixture = {0};
    if (fixture_create(&fixture) != 0) {
        return -1;
    }
    const LocalMotionTaskDescription first_execution = {
        .task_id = 63U,
        .maximum_requested_allocation_bytes = 128U,
        .maximum_charged_allocation_bytes = 128U,
        .live_requested_allocation_limit_bytes = 128U,
        .live_charged_allocation_limit_bytes = 128U,
    };
    const LocalMotionTaskDescription reuse_execution = {
        .task_id = 64U,
        .maximum_requested_allocation_bytes = 64U,
        .maximum_charged_allocation_bytes = 64U,
        .live_requested_allocation_limit_bytes = 64U,
        .live_charged_allocation_limit_bytes = 64U,
    };
    LocalMotionAllocation live = {0};
    LocalMotionAllocation blocked = {0};
    LocalMotionRuntimeFailure failure = {0};
    int failed = localmotion_test_admit_task(
            fixture.runtime, &first_execution
        ) != LOCALMOTION_STATUS_OK || localmotion_test_admit_task(
            fixture.runtime, &reuse_execution
        ) != LOCALMOTION_STATUS_OK || localmotion_test_before_task(
            fixture.runtime, first_execution.task_id, fixture.compute, NULL, 0U
        ) != LOCALMOTION_STATUS_OK || localmotion_memory_pool_allocate(fixture.runtime, 0U, 128U, 1U, fixture.compute, &live
        ) != LOCALMOTION_STATUS_OK || localmotion_test_after_task(
            fixture.runtime, first_execution.task_id, fixture.compute
        ) != LOCALMOTION_STATUS_OK || localmotion_test_before_task(
            fixture.runtime, reuse_execution.task_id, fixture.compute, NULL, 0U
        ) != LOCALMOTION_STATUS_OK || localmotion_memory_pool_allocate(fixture.runtime, 0U, 64U, 1U, fixture.compute, &blocked
        ) != LOCALMOTION_STATUS_NO_PROGRESS || localmotion_runtime_failure(
            fixture.runtime, &failure
        ) != LOCALMOTION_STATUS_OK ||
        failure.status != LOCALMOTION_STATUS_NO_PROGRESS ||
        failure.task_id != reuse_execution.task_id ||
        failure.requested_bytes != 64U;
    failed = failed || localmotion_abort_task_handle(
            fixture.runtime,
            localmotion_test_task_handle(
                fixture.runtime, reuse_execution.task_id
            )
        ) != LOCALMOTION_STATUS_OK;
    fixture_destroy(&fixture);
    return failed ? -1 : 0;
}

static int admitted_dynamic_allocations_use_deterministic_low_ranges(void) {
    Fixture fixture = {0};
    if (fixture_create(&fixture) != 0) {
        return -1;
    }
    const LocalMotionTaskDescription execution = {
        .task_id = 53U,
        .maximum_requested_allocation_bytes = 32U,
        .maximum_charged_allocation_bytes = 32U,
        .live_requested_allocation_limit_bytes = 64U,
        .live_charged_allocation_limit_bytes = 64U,
    };
    LocalMotionAllocation dynamic = {0};
    LocalMotionAllocation exact = {0};
    int failed = localmotion_test_admit_task(
            fixture.runtime, &execution
        ) != LOCALMOTION_STATUS_OK || localmotion_test_before_task(
            fixture.runtime, execution.task_id, fixture.compute, NULL, 0U
        ) != LOCALMOTION_STATUS_OK || localmotion_memory_pool_allocate(fixture.runtime, 0U, 32U, 1U, fixture.compute, &dynamic
        ) != LOCALMOTION_STATUS_OK || localmotion_memory_pool_allocate(fixture.runtime, 0U, 32U, 1U, fixture.compute, &exact
        ) != LOCALMOTION_STATUS_OK ||
        (uintptr_t)exact.pointer != (uintptr_t)dynamic.pointer + 32U ||
        localmotion_test_after_task(
            fixture.runtime, execution.task_id, fixture.compute
        ) != LOCALMOTION_STATUS_OK;
    fixture_destroy(&fixture);
    return failed ? -1 : 0;
}

static int admitted_task_rejects_envelope_excess(void) {
    Fixture fixture = {0};
    if (fixture_create(&fixture) != 0) {
        return -1;
    }
    const LocalMotionTaskDescription execution = {
        .task_id = 54U,
        .maximum_requested_allocation_bytes = 32U,
        .maximum_charged_allocation_bytes = 32U,
        .live_requested_allocation_limit_bytes = 32U,
        .live_charged_allocation_limit_bytes = 32U,
    };
    LocalMotionAllocation expected = {0};
    LocalMotionAllocation unexpected = {0};
    LocalMotionRuntimeFailure failure = {0};
    int failed = localmotion_test_admit_task(
            fixture.runtime, &execution
        ) != LOCALMOTION_STATUS_OK || localmotion_test_before_task(
            fixture.runtime, execution.task_id, fixture.compute, NULL, 0U
        ) != LOCALMOTION_STATUS_OK || localmotion_memory_pool_allocate(fixture.runtime, 0U, 32U, 1U, fixture.compute, &expected
        ) != LOCALMOTION_STATUS_OK || localmotion_memory_pool_allocate(fixture.runtime, 0U, 16U, 1U, fixture.compute, &unexpected
        ) != LOCALMOTION_STATUS_TASK_ALLOCATION_ENVELOPE_EXCEEDED ||
        localmotion_runtime_failure(
            fixture.runtime, &failure
        ) != LOCALMOTION_STATUS_OK ||
        failure.status !=
            LOCALMOTION_STATUS_TASK_ALLOCATION_ENVELOPE_EXCEEDED ||
        failure.task_id != execution.task_id ||
        failure.requested_bytes != 16U ||
        failure.task_live_requested_bytes != 48U ||
        failure.task_live_charged_bytes != 48U ||
        failure.task_live_requested_limit_bytes != 32U ||
        failure.task_live_charged_limit_bytes != 32U;
    fixture_destroy(&fixture);
    return failed ? -1 : 0;
}

static int admitted_task_accepts_exact_allocation_contract(void) {
    Fixture fixture = {0};
    if (fixture_create(&fixture) != 0) {
        return -1;
    }
    const LocalMotionTaskAllocationContractStep steps[] = {
        {
            .allocation_ordinal = 0U,
            .requested_bytes = 32U,
            .charged_bytes = 32U,
            .alignment_bytes = 1U,
            .operation = LOCALMOTION_TASK_ALLOCATION_ALLOCATE,
        },
        {
            .allocation_ordinal = 0U,
            .requested_bytes = 32U,
            .charged_bytes = 32U,
            .alignment_bytes = 1U,
            .operation = LOCALMOTION_TASK_ALLOCATION_FREE,
        },
    };
    const LocalMotionTaskDescription execution = {
        .task_id = 55U,
        .allocation_contract_steps = steps,
        .allocation_contract_step_count = 2U,
        .enforce_allocation_contract = 1U,
        .maximum_requested_allocation_bytes = 32U,
        .maximum_charged_allocation_bytes = 32U,
        .live_requested_allocation_limit_bytes = 32U,
        .live_charged_allocation_limit_bytes = 32U,
    };
    LocalMotionAllocation allocation = {0};
    const LocalMotionStatus admit_status = localmotion_test_admit_task(
        fixture.runtime, &execution
    );
    const LocalMotionStatus before_status = localmotion_test_before_task(
        fixture.runtime, execution.task_id, fixture.compute, NULL, 0U
    );
    const LocalMotionStatus allocate_status = localmotion_memory_pool_allocate(fixture.runtime, 0U, 32U, 1U, fixture.compute, &allocation
    );
    const LocalMotionStatus free_status = localmotion_memory_pool_free(fixture.runtime, 0U, allocation.allocation_id, fixture.compute
    );
    const LocalMotionStatus after_status = localmotion_test_after_task(
        fixture.runtime, execution.task_id, fixture.compute
    );
    const LocalMotionStatus idle_status = localmotion_runtime_wait_idle(
        fixture.runtime
    );
    const int failed = admit_status != LOCALMOTION_STATUS_OK ||
        before_status != LOCALMOTION_STATUS_OK ||
        allocate_status != LOCALMOTION_STATUS_OK ||
        free_status != LOCALMOTION_STATUS_OK ||
        after_status != LOCALMOTION_STATUS_OK ||
        idle_status != LOCALMOTION_STATUS_OK;
    if (failed) {
        fprintf(
            stderr,
            "allocation contract exact mismatch: admit=%u before=%u allocate=%u free=%u after=%u idle=%u\n",
            (unsigned)admit_status,
            (unsigned)before_status,
            (unsigned)allocate_status,
            (unsigned)free_status,
            (unsigned)after_status,
            (unsigned)idle_status
        );
    }
    fixture_destroy(&fixture);
    return failed ? -1 : 0;
}

static int delayed_free_is_not_charged_to_later_task_invocation(void) {
    Fixture fixture = {0};
    if (fixture_create(&fixture) != 0) {
        return -1;
    }
    const LocalMotionTaskAllocationContractStep step = {
        .allocation_ordinal = 0U,
        .requested_bytes = 32U,
        .charged_bytes = 32U,
        .alignment_bytes = 1U,
        .operation = LOCALMOTION_TASK_ALLOCATION_ALLOCATE,
        .required = 1U,
    };
    const LocalMotionTaskDescription execution = {
        .task_id = 56U,
        .allocation_contract_steps = &step,
        .allocation_contract_step_count = 1U,
        .enforce_allocation_contract = 1U,
        .maximum_requested_allocation_bytes = 32U,
        .maximum_charged_allocation_bytes = 32U,
        .live_requested_allocation_limit_bytes = 32U,
        .live_charged_allocation_limit_bytes = 32U,
    };
    LocalMotionAllocation first = {0};
    LocalMotionAllocation second = {0};
    int failed = localmotion_test_admit_task(
            fixture.runtime, &execution
        ) != LOCALMOTION_STATUS_OK ||
        localmotion_test_before_task(
            fixture.runtime, execution.task_id, fixture.compute, NULL, 0U
        ) != LOCALMOTION_STATUS_OK ||
        localmotion_memory_pool_allocate(fixture.runtime, 0U, 32U, 1U, fixture.compute, &first
        ) != LOCALMOTION_STATUS_OK ||
        localmotion_test_after_task(
            fixture.runtime, execution.task_id, fixture.compute
        ) != LOCALMOTION_STATUS_OK ||
        localmotion_test_before_task(
            fixture.runtime, execution.task_id, fixture.compute, NULL, 0U
        ) != LOCALMOTION_STATUS_OK ||
        localmotion_memory_pool_allocate(fixture.runtime, 0U, 32U, 1U, fixture.compute, &second
        ) != LOCALMOTION_STATUS_OK ||
        localmotion_memory_pool_free(fixture.runtime, 0U, first.allocation_id, fixture.compute
        ) != LOCALMOTION_STATUS_OK ||
        localmotion_test_after_task(
            fixture.runtime, execution.task_id, fixture.compute
        ) != LOCALMOTION_STATUS_OK ||
        localmotion_memory_pool_free(fixture.runtime, 0U, second.allocation_id, fixture.compute
        ) != LOCALMOTION_STATUS_OK ||
        localmotion_runtime_wait_idle(fixture.runtime) != LOCALMOTION_STATUS_OK;
    fixture_destroy(&fixture);
    return failed ? -1 : 0;
}

static int admitted_task_rejects_allocation_contract_geometry_mismatch(void) {
    Fixture fixture = {0};
    if (fixture_create(&fixture) != 0) {
        return -1;
    }
    const LocalMotionTaskAllocationContractStep step = {
        .allocation_ordinal = 0U,
        .requested_bytes = 32U,
        .charged_bytes = 32U,
        .alignment_bytes = 1U,
        .operation = LOCALMOTION_TASK_ALLOCATION_ALLOCATE,
        .required = 1U,
    };
    const LocalMotionTaskDescription execution = {
        .task_id = 56U,
        .allocation_contract_steps = &step,
        .allocation_contract_step_count = 1U,
        .enforce_allocation_contract = 1U,
        .maximum_requested_allocation_bytes = 64U,
        .maximum_charged_allocation_bytes = 64U,
        .live_requested_allocation_limit_bytes = 64U,
        .live_charged_allocation_limit_bytes = 64U,
    };
    LocalMotionAllocation allocation = {0};
    LocalMotionRuntimeFailure failure = {0};
    int failed = localmotion_test_admit_task(
            fixture.runtime, &execution
        ) != LOCALMOTION_STATUS_OK || localmotion_test_before_task(
            fixture.runtime, execution.task_id, fixture.compute, NULL, 0U
        ) != LOCALMOTION_STATUS_OK || localmotion_memory_pool_allocate(fixture.runtime, 0U, 16U, 1U, fixture.compute, &allocation
        ) != LOCALMOTION_STATUS_TASK_ALLOCATION_CONTRACT_MISMATCH ||
        localmotion_runtime_failure(
            fixture.runtime, &failure
        ) != LOCALMOTION_STATUS_OK ||
        failure.status != LOCALMOTION_STATUS_TASK_ALLOCATION_CONTRACT_MISMATCH ||
        failure.task_id != execution.task_id ||
        failure.task_allocation_operation_index != 0U ||
        failure.task_allocation_expected_ordinal != 0U ||
        failure.task_allocation_actual_ordinal != 0U ||
        failure.task_allocation_expected_requested_bytes != 32U ||
        failure.task_allocation_actual_requested_bytes != 16U ||
        failure.task_allocation_expected_operation !=
            LOCALMOTION_TASK_ALLOCATION_ALLOCATE ||
        failure.task_allocation_actual_operation !=
            LOCALMOTION_TASK_ALLOCATION_ALLOCATE;
    failed = failed || localmotion_abort_task_handle(
            fixture.runtime,
            localmotion_test_task_handle(fixture.runtime, execution.task_id)
        ) != LOCALMOTION_STATUS_OK;
    fixture_destroy(&fixture);
    return failed ? -1 : 0;
}

static int admitted_task_rejects_incomplete_allocation_contract(void) {
    Fixture fixture = {0};
    if (fixture_create(&fixture) != 0) {
        return -1;
    }
    const LocalMotionTaskAllocationContractStep steps[] = {
        {
            .allocation_ordinal = 0U,
            .requested_bytes = 32U,
            .charged_bytes = 32U,
            .alignment_bytes = 1U,
            .operation = LOCALMOTION_TASK_ALLOCATION_ALLOCATE,
        },
        {
            .allocation_ordinal = 0U,
            .requested_bytes = 32U,
            .charged_bytes = 32U,
            .alignment_bytes = 1U,
            .operation = LOCALMOTION_TASK_ALLOCATION_FREE,
        },
    };
    const LocalMotionTaskDescription execution = {
        .task_id = 57U,
        .allocation_contract_steps = steps,
        .allocation_contract_step_count = 2U,
        .enforce_allocation_contract = 1U,
        .maximum_requested_allocation_bytes = 32U,
        .maximum_charged_allocation_bytes = 32U,
        .live_requested_allocation_limit_bytes = 32U,
        .live_charged_allocation_limit_bytes = 32U,
    };
    LocalMotionAllocation allocation = {0};
    LocalMotionRuntimeFailure failure = {0};
    const int failed = localmotion_test_admit_task(
            fixture.runtime, &execution
        ) != LOCALMOTION_STATUS_OK || localmotion_test_before_task(
            fixture.runtime, execution.task_id, fixture.compute, NULL, 0U
        ) != LOCALMOTION_STATUS_OK || localmotion_memory_pool_allocate(fixture.runtime, 0U, 32U, 1U, fixture.compute, &allocation
        ) != LOCALMOTION_STATUS_OK || localmotion_test_after_task(
            fixture.runtime, execution.task_id, fixture.compute
        ) != LOCALMOTION_STATUS_TASK_ALLOCATION_CONTRACT_MISMATCH ||
        localmotion_runtime_failure(
            fixture.runtime, &failure
        ) != LOCALMOTION_STATUS_OK ||
        failure.status != LOCALMOTION_STATUS_TASK_ALLOCATION_CONTRACT_MISMATCH ||
        failure.task_allocation_operation_index != 1U ||
        failure.task_allocation_expected_operation !=
            LOCALMOTION_TASK_ALLOCATION_FREE ||
        failure.task_allocation_actual_operation != UINT8_MAX;
    fixture_destroy(&fixture);
    return failed ? -1 : 0;
}

static int admitted_task_reconciles_ordered_scratch_and_omissions(void) {
    Fixture fixture = {0};
    if (fixture_create(&fixture) != 0) {
        return -1;
    }
    const LocalMotionTaskAllocationContractStep steps[] = {
        {0U, 16U, 16U, 1U, LOCALMOTION_TASK_ALLOCATION_ALLOCATE, 0U},
        {0U, 16U, 16U, 1U, LOCALMOTION_TASK_ALLOCATION_FREE, 0U},
        {1U, 32U, 32U, 1U, LOCALMOTION_TASK_ALLOCATION_ALLOCATE, 0U},
        {1U, 32U, 32U, 1U, LOCALMOTION_TASK_ALLOCATION_FREE, 0U},
        {2U, 64U, 64U, 1U, LOCALMOTION_TASK_ALLOCATION_ALLOCATE, 0U},
        {2U, 64U, 64U, 1U, LOCALMOTION_TASK_ALLOCATION_FREE, 0U},
        {3U, 48U, 48U, 1U, LOCALMOTION_TASK_ALLOCATION_ALLOCATE, 1U},
    };
    const LocalMotionTaskDescription execution = {
        .task_id = 58U,
        .allocation_contract_steps = steps,
        .allocation_contract_step_count =
            (uint32_t)(sizeof(steps) / sizeof(steps[0])),
        .enforce_allocation_contract = 1U,
        .maximum_requested_allocation_bytes = 64U,
        .maximum_charged_allocation_bytes = 64U,
        .live_requested_allocation_limit_bytes = 128U,
        .live_charged_allocation_limit_bytes = 128U,
        .dynamic_scratch_maximum_allocation_bytes = 16U,
        .dynamic_scratch_live_limit_bytes = 16U,
    };
    LocalMotionAllocation inserted_first = {0};
    LocalMotionAllocation matched = {0};
    LocalMotionAllocation inserted_second = {0};
    LocalMotionAllocation required = {0};
    int failed = localmotion_test_admit_task(
            fixture.runtime, &execution
        ) != LOCALMOTION_STATUS_OK ||
        localmotion_test_before_task(
            fixture.runtime, execution.task_id, fixture.compute, NULL, 0U
        ) != LOCALMOTION_STATUS_OK ||
        localmotion_memory_pool_allocate(fixture.runtime, 0U, 8U, 1U, fixture.compute, &inserted_first
        ) != LOCALMOTION_STATUS_OK ||
        localmotion_memory_pool_free(fixture.runtime, 0U, inserted_first.allocation_id, fixture.compute
        ) != LOCALMOTION_STATUS_OK ||
        localmotion_memory_pool_allocate(fixture.runtime, 0U, 32U, 1U, fixture.compute, &matched
        ) != LOCALMOTION_STATUS_OK ||
        localmotion_memory_pool_free(fixture.runtime, 0U, matched.allocation_id, fixture.compute
        ) != LOCALMOTION_STATUS_OK ||
        localmotion_memory_pool_allocate(fixture.runtime, 0U, 12U, 1U, fixture.compute, &inserted_second
        ) != LOCALMOTION_STATUS_OK ||
        localmotion_memory_pool_free(fixture.runtime, 0U, inserted_second.allocation_id, fixture.compute
        ) != LOCALMOTION_STATUS_OK ||
        localmotion_memory_pool_allocate(fixture.runtime, 0U, 48U, 1U, fixture.compute, &required
        ) != LOCALMOTION_STATUS_OK ||
        localmotion_test_after_task(
            fixture.runtime, execution.task_id, fixture.compute
        ) != LOCALMOTION_STATUS_OK ||
        localmotion_memory_pool_free(fixture.runtime, 0U, required.allocation_id, fixture.compute
        ) != LOCALMOTION_STATUS_OK ||
        localmotion_runtime_wait_idle(fixture.runtime) !=
            LOCALMOTION_STATUS_OK;
    fixture_destroy(&fixture);
    return failed ? -1 : 0;
}

static int admitted_task_accepts_permuted_free_group(void) {
    Fixture fixture = {0};
    if (fixture_create(&fixture) != 0) {
        return -1;
    }
    const LocalMotionTaskAllocationContractStep steps[] = {
        {0U, 8U, 8U, 1U, LOCALMOTION_TASK_ALLOCATION_ALLOCATE, 0U},
        {0U, 8U, 8U, 1U, LOCALMOTION_TASK_ALLOCATION_FREE, 0U},
        {1U, 16U, 16U, 1U, LOCALMOTION_TASK_ALLOCATION_ALLOCATE, 1U},
        {2U, 32U, 32U, 1U, LOCALMOTION_TASK_ALLOCATION_ALLOCATE, 1U},
        {3U, 48U, 48U, 1U, LOCALMOTION_TASK_ALLOCATION_ALLOCATE, 1U},
        {3U, 48U, 48U, 1U, LOCALMOTION_TASK_ALLOCATION_FREE, 0U},
        {1U, 16U, 16U, 1U, LOCALMOTION_TASK_ALLOCATION_FREE, 0U},
        {2U, 32U, 32U, 1U, LOCALMOTION_TASK_ALLOCATION_FREE, 0U},
        {4U, 24U, 24U, 1U, LOCALMOTION_TASK_ALLOCATION_ALLOCATE, 1U},
        {4U, 24U, 24U, 1U, LOCALMOTION_TASK_ALLOCATION_FREE, 0U},
    };
    const LocalMotionTaskDescription execution = {
        .task_id = 59U,
        .allocation_contract_steps = steps,
        .allocation_contract_step_count = 10U,
        .enforce_allocation_contract = 1U,
        .maximum_requested_allocation_bytes = 48U,
        .maximum_charged_allocation_bytes = 48U,
        .live_requested_allocation_limit_bytes = 96U,
        .live_charged_allocation_limit_bytes = 96U,
    };
    int failed = localmotion_test_admit_task(
        fixture.runtime, &execution
    ) != LOCALMOTION_STATUS_OK;
    /* Omit the first optional allocation and exercise fresh matcher state on
     * each invocation, including the original order and two permutations. */
    const uint32_t orders[][3] = {{0U, 1U, 2U}, {1U, 2U, 0U}, {2U, 0U, 1U}};
    const uint64_t sizes[] = {16U, 32U, 48U};
    for (uint32_t run = 0U; run < 3U && !failed; ++run) {
        LocalMotionAllocation values[3] = {{0}};
        LocalMotionAllocation following = {0};
        failed = localmotion_test_before_task(
            fixture.runtime, execution.task_id, fixture.compute, NULL, 0U
        ) != LOCALMOTION_STATUS_OK;
        for (uint32_t index = 0U; index < 3U && !failed; ++index) {
            failed = localmotion_memory_pool_allocate(
                fixture.runtime, 0U, sizes[index], 1U, fixture.compute,
                &values[index]
            ) != LOCALMOTION_STATUS_OK;
        }
        for (uint32_t index = 0U; index < 3U && !failed; ++index) {
            failed = localmotion_memory_pool_free(
                fixture.runtime, 0U, values[orders[run][index]].allocation_id,
                fixture.compute
            ) != LOCALMOTION_STATUS_OK;
        }
        failed = failed || localmotion_memory_pool_allocate(
                fixture.runtime, 0U, 24U, 1U, fixture.compute, &following
            ) != LOCALMOTION_STATUS_OK || localmotion_memory_pool_free(
                fixture.runtime, 0U, following.allocation_id, fixture.compute
            ) != LOCALMOTION_STATUS_OK || localmotion_test_after_task(
                fixture.runtime, execution.task_id, fixture.compute
            ) != LOCALMOTION_STATUS_OK || localmotion_runtime_wait_idle(
                fixture.runtime
            ) != LOCALMOTION_STATUS_OK;
    }
    fixture_destroy(&fixture);
    return failed ? -1 : 0;
}

static int admitted_free_groups_preserve_allocation_deadlines(void) {
    /* An early free of a later group, allocating before a group is complete,
     * and ending the task with a missing free must all remain refusals. */
    for (uint32_t mode = 0U; mode < 5U; ++mode) {
        Fixture fixture = {0};
        if (fixture_create(&fixture) != 0) {
            return -1;
        }
        LocalMotionTaskAllocationContractStep steps[] = {
            {0U, 16U, 16U, 1U, LOCALMOTION_TASK_ALLOCATION_ALLOCATE, 1U},
            {1U, 32U, 32U, 1U, LOCALMOTION_TASK_ALLOCATION_ALLOCATE, 1U},
            {0U, 16U, 16U, 1U, LOCALMOTION_TASK_ALLOCATION_FREE, 0U},
            {2U, 24U, 24U, 1U, LOCALMOTION_TASK_ALLOCATION_ALLOCATE, 1U},
            {1U, 32U, 32U, 1U, LOCALMOTION_TASK_ALLOCATION_FREE, 0U},
            {2U, 24U, 24U, 1U, LOCALMOTION_TASK_ALLOCATION_FREE, 0U},
        };
        if (mode >= 3U) {
            /* A partially consumed, permuted group must also retain its
             * outstanding free deadline before allocation/completion. */
            const LocalMotionTaskAllocationContractStep next = steps[3];
            steps[3] = steps[4];
            steps[4] = next;
        }
        const LocalMotionTaskDescription execution = {
            .task_id = 60U,
            .allocation_contract_steps = steps,
            .allocation_contract_step_count = 6U,
            .enforce_allocation_contract = 1U,
            .maximum_requested_allocation_bytes = 32U,
            .maximum_charged_allocation_bytes = 32U,
            .live_requested_allocation_limit_bytes = 96U,
            .live_charged_allocation_limit_bytes = 96U,
        };
        LocalMotionAllocation a = {0}, b = {0}, c = {0};
        int failed = localmotion_test_admit_task(
                fixture.runtime, &execution
            ) != LOCALMOTION_STATUS_OK || localmotion_test_before_task(
                fixture.runtime, execution.task_id, fixture.compute, NULL, 0U
            ) != LOCALMOTION_STATUS_OK || localmotion_memory_pool_allocate(
                fixture.runtime, 0U, 16U, 1U, fixture.compute, &a
            ) != LOCALMOTION_STATUS_OK || localmotion_memory_pool_allocate(
                fixture.runtime, 0U, 32U, 1U, fixture.compute, &b
            ) != LOCALMOTION_STATUS_OK;
        LocalMotionStatus actual = LOCALMOTION_STATUS_OK;
        if (!failed && mode >= 3U) {
            failed = localmotion_memory_pool_free(
                fixture.runtime, 0U, b.allocation_id, fixture.compute
            ) != LOCALMOTION_STATUS_OK;
        }
        if (!failed) {
            if (mode == 0U) {
                actual = localmotion_memory_pool_free(
                    fixture.runtime, 0U, b.allocation_id, fixture.compute
                );
            } else if (mode == 1U || mode == 3U) {
                actual = localmotion_memory_pool_allocate(
                    fixture.runtime, 0U, 24U, 1U, fixture.compute, &c
                );
            } else {
                actual = localmotion_test_after_task(
                    fixture.runtime, execution.task_id, fixture.compute
                );
            }
        }
        failed = failed || actual !=
            LOCALMOTION_STATUS_TASK_ALLOCATION_CONTRACT_MISMATCH;
        fixture_destroy(&fixture);
        if (failed) {
            return -1;
        }
    }
    return 0;
}

static int admitted_fetch_reserves_dynamic_capacity(void) {
    Fixture fixture = {0};
    if (fixture_create(&fixture) != 0) {
        return -1;
    }
    const LocalMotionObjectDescription description = {
        .object_id = 52U,
        .size_bytes = 32U,
        .initial_pool_id = 1U,
        .initially_resident = 1U,
    };
    const LocalMotionRuntimeAction fetch = {
        .object_id = description.object_id,
        .kind = LOCALMOTION_RUNTIME_FETCH,
    };
    LocalMotionObjectSnapshot snapshot = {0};
    LocalMotionAllocation following = {0};
    int failed = localmotion_register_object(
            fixture.runtime, &description
        ) != LOCALMOTION_STATUS_OK || localmotion_test_submit_actions(
            fixture.runtime, 52U, fixture.compute, &fetch, 1U
        ) != LOCALMOTION_STATUS_OK || localmotion_runtime_wait_idle(
            fixture.runtime
        ) != LOCALMOTION_STATUS_OK || localmotion_object_snapshot(
            fixture.runtime, description.object_id, &snapshot
        ) != LOCALMOTION_STATUS_OK || localmotion_memory_pool_allocate(fixture.runtime, 0U, 32U, 1U, fixture.compute, &following
        ) != LOCALMOTION_STATUS_OK ||
        (uintptr_t)following.pointer !=
            (uintptr_t)snapshot.execution_pointer + 32U;
    fixture_destroy(&fixture);
    return failed ? -1 : 0;
}

static int execution_plan_lifecycle(void) {
    Fixture fixture = {0};
    if (fixture_create(&fixture) != 0) {
        return -1;
    }
    const LocalMotionObjectDescription object = {
        .object_id = 92U,
        .size_bytes = 32U,
    };
    const uint64_t input = object.object_id;
    const LocalMotionTaskDescription first_plan = {
        .task_id = 18U,
        .input_object_ids = &input,
        .input_count = 1U,
    };
    const LocalMotionTaskDescription second_plan = {
        .task_id = first_plan.task_id,
    };
    int failed = localmotion_register_object(fixture.runtime, &object) !=
            LOCALMOTION_STATUS_OK || localmotion_test_admit_task(
            fixture.runtime, &first_plan
        ) != LOCALMOTION_STATUS_OK || localmotion_test_clear_plan(
            fixture.runtime
        ) != LOCALMOTION_STATUS_OK || localmotion_test_before_task(
            fixture.runtime, first_plan.task_id, fixture.compute, NULL, 0U
        ) != LOCALMOTION_STATUS_INVALID_STATE || localmotion_unregister_object(
            fixture.runtime, object.object_id
        ) != LOCALMOTION_STATUS_OK || localmotion_test_admit_task(
            fixture.runtime, &second_plan
        ) != LOCALMOTION_STATUS_OK || localmotion_test_clear_plan(
            fixture.runtime
        ) != LOCALMOTION_STATUS_OK;
    fixture_destroy(&fixture);
    return failed ? -1 : 0;
}

static int functional_mutation_replaces_lease_without_copy(void) {
    Fixture fixture = {0};
    if (fixture_create(&fixture) != 0) {
        return -1;
    }
    const LocalMotionObjectDescription description = {
        .object_id = 101U,
        .size_bytes = 32U,
        .initial_version = 7U,
    };
    LocalMotionAllocation prior = {0};
    LocalMotionAllocation replacement = {0};
    LocalMotionAllocation probe = {0};
    const uint64_t input = description.object_id;
    const LocalMotionObjectUpdate update = {
        .object_id = description.object_id,
        .version_delta = 1U,
    };
    const LocalMotionTaskPublicationDescription publication = {
        .object_id = description.object_id,
        .kind = LOCALMOTION_TASK_PUBLICATION_REPLACE,
    };
    const LocalMotionTaskDescription execution = {
        .task_id = 41U,
        .input_object_ids = &input,
        .input_count = 1U,
        .updates = &update,
        .update_count = 1U,
        .publications = &publication,
        .publication_count = 1U,
        .maximum_requested_allocation_bytes = 32U,
        .maximum_charged_allocation_bytes = 32U,
        .live_requested_allocation_limit_bytes = 64U,
        .live_charged_allocation_limit_bytes = 64U,
    };
    LocalMotionObjectBinding acquired = {0};
    LocalMotionObjectBinding replaced = {0};
    LocalMotionObjectSnapshot snapshot = {0};
    LocalMotionTestStatistics statistics = {0};
    int failed = localmotion_register_object(
            fixture.runtime, &description
        ) != LOCALMOTION_STATUS_OK || localmotion_memory_pool_allocate(fixture.runtime, 0U, description.size_bytes, 1U, fixture.compute, &prior
        ) != LOCALMOTION_STATUS_OK || localmotion_test_publish_initial(
            fixture.runtime, description.object_id, prior.pointer, NULL
        ) != LOCALMOTION_STATUS_OK || localmotion_test_admit_task(
            fixture.runtime, &execution
        ) != LOCALMOTION_STATUS_OK || localmotion_test_before_task(
            fixture.runtime, execution.task_id, fixture.compute, &acquired, 1U
        ) != LOCALMOTION_STATUS_OK || localmotion_memory_pool_allocate(fixture.runtime, 0U, description.size_bytes, 1U, fixture.compute,
            &replacement
        ) != LOCALMOTION_STATUS_OK || localmotion_task_publish_allocation(
            fixture.runtime,
            localmotion_test_task_handle(fixture.runtime, execution.task_id),
            0U,
            replacement.pointer,
            &replaced
        ) != LOCALMOTION_STATUS_OK || replaced.pointer != replacement.pointer ||
        replaced.generation != replacement.generation ||
        replaced.authoritative_version != 7U || localmotion_test_statistics(fixture.runtime, &statistics) != LOCALMOTION_STATUS_OK || statistics.execution.allocated_bytes != 64U ||
        statistics.runtime.pending_retirements != 1U || localmotion_memory_pool_allocate(fixture.runtime, 0U, description.size_bytes, 1U, fixture.compute, &probe
        ) != LOCALMOTION_STATUS_OK || probe.pointer == prior.pointer ||
        probe.pointer == replacement.pointer || localmotion_memory_pool_free(fixture.runtime, 0U, probe.allocation_id, fixture.compute
        ) != LOCALMOTION_STATUS_OK || localmotion_mock_enqueue_compute(&fixture.mock, fixture.compute, 100000U
        ) != 0 || localmotion_test_after_task(
            fixture.runtime, execution.task_id, fixture.compute
        ) != LOCALMOTION_STATUS_OK || localmotion_runtime_wait_idle(
            fixture.runtime
        ) != LOCALMOTION_STATUS_OK || localmotion_object_snapshot(
            fixture.runtime, description.object_id, &snapshot
        ) != LOCALMOTION_STATUS_OK || localmotion_test_statistics(fixture.runtime, &statistics) != LOCALMOTION_STATUS_OK ||
        snapshot.execution_pointer != replacement.pointer ||
        snapshot.generation != replacement.generation ||
        snapshot.retired_generation != prior.generation ||
        snapshot.retired_execution_pointer != prior.pointer ||
        snapshot.authoritative_version != 8U ||
        statistics.execution.allocated_bytes != description.size_bytes ||
        statistics.runtime.pending_retirements != 0U;
    fixture_destroy(&fixture);
    return failed ? -1 : 0;
}

static int functional_mutation_supersedes_inflight_fetch(void) {
    LocalMotionBackend mock = {0};
    LocalMotionRuntime *runtime = NULL;
    LocalMotionBackendStream compute = 0U;
    const LocalMotionMockBackendConfig backend_config = {
        .fetch_delay_nanoseconds = 100000000U,
        .event_delay_nanoseconds = 50000000U,
    };
    if (localmotion_mock_backend_create(&backend_config, &mock) != 0) {
        return -1;
    }
    if (localmotion_test_create_runtime(&mock, 96U, 96U, 1U, 1000U, &runtime
        ) !=
            LOCALMOTION_STATUS_OK || mock.create_stream(mock.state, &compute
        ) != 0) {
        localmotion_test_destroy_runtime(runtime);
        localmotion_backend_destroy(&mock);
        return -1;
    }

    const LocalMotionObjectDescription description = {
        .object_id = 102U,
        .size_bytes = 32U,
        .initial_version = 3U,
        .retain_spill_copy = 1U,
        .initial_pool_id = 1U,
        .initially_resident = 1U,
    };
    const LocalMotionRuntimeAction fetch = {
        .object_id = description.object_id,
        .kind = LOCALMOTION_RUNTIME_FETCH,
    };
    const uint64_t input = description.object_id;
    const LocalMotionObjectUpdate update = {
        .object_id = description.object_id,
        .version_delta = 1U,
    };
    const LocalMotionTaskPublicationDescription publication = {
        .object_id = description.object_id,
        .kind = LOCALMOTION_TASK_PUBLICATION_REPLACE,
    };
    const LocalMotionTaskDescription execution = {
        .task_id = 42U,
        .input_object_ids = &input,
        .input_count = 1U,
        .updates = &update,
        .update_count = 1U,
        .publications = &publication,
        .publication_count = 1U,
        .maximum_requested_allocation_bytes = 32U,
        .maximum_charged_allocation_bytes = 32U,
        .live_requested_allocation_limit_bytes = 32U,
        .live_charged_allocation_limit_bytes = 32U,
    };
    LocalMotionObjectSnapshot during_fetch = {0};
    LocalMotionObjectSnapshot completed = {0};
    LocalMotionObjectBinding acquired = {0};
    LocalMotionObjectBinding replaced = {0};
    LocalMotionAllocation replacement = {0};
    LocalMotionTestStatistics statistics = {0};
    int failed = localmotion_register_object(runtime, &description) !=
            LOCALMOTION_STATUS_OK || localmotion_test_submit_actions(
            runtime, 1U, compute, &fetch, 1U
        ) != LOCALMOTION_STATUS_OK;
    sleep_milliseconds(75U);
    failed = failed || localmotion_object_snapshot(
            runtime, description.object_id, &during_fetch
        ) != LOCALMOTION_STATUS_OK ||
        during_fetch.residency != LOCALMOTION_OBJECT_FETCHING ||
        localmotion_test_admit_task(runtime, &execution) !=
            LOCALMOTION_STATUS_OK || localmotion_test_before_task(
            runtime, execution.task_id, compute, &acquired, 1U
        ) != LOCALMOTION_STATUS_OK || localmotion_memory_pool_allocate(runtime, 0U, description.size_bytes, 1U, compute, &replacement
        ) != LOCALMOTION_STATUS_OK || localmotion_task_publish_allocation(
            runtime,
            localmotion_test_task_handle(runtime, execution.task_id),
            0U,
            replacement.pointer,
            &replaced
        ) != LOCALMOTION_STATUS_OK || localmotion_mock_enqueue_compute(&mock, compute, 1000000U
        ) != 0 || localmotion_test_after_task(
            runtime, execution.task_id, compute
        ) != LOCALMOTION_STATUS_OK || localmotion_runtime_wait_idle(runtime) !=
            LOCALMOTION_STATUS_OK || localmotion_object_snapshot(
            runtime, description.object_id, &completed
        ) != LOCALMOTION_STATUS_OK || localmotion_test_statistics(runtime, &statistics) != LOCALMOTION_STATUS_OK ||
        completed.execution_pointer != replacement.pointer ||
        completed.generation != replacement.generation ||
        completed.authoritative_version != 4U ||
        statistics.execution.allocated_bytes != description.size_bytes ||
        statistics.runtime.pending_retirements != 0U ||
        statistics.runtime.wait_events_inserted != 1U;

    localmotion_test_destroy_runtime(runtime);
    if (compute != 0U) {
        (void)mock.destroy_stream(mock.state, compute);
    }
    localmotion_backend_destroy(&mock);
    return failed ? -1 : 0;
}

static int queued_release_causally_precedes_fetch(void) {
    LocalMotionBackend mock = {0};
    LocalMotionRuntime *runtime = NULL;
    LocalMotionBackendStream compute = 0U;
    const LocalMotionMockBackendConfig backend_config = {
        .fetch_delay_nanoseconds = 1000000U,
        .event_delay_nanoseconds = 50000000U,
    };
    if (localmotion_mock_backend_create(&backend_config, &mock) != 0) {
        return -1;
    }
    if (localmotion_test_create_runtime(&mock, 128U, 128U, 1U, 1000U, &runtime
        ) !=
            LOCALMOTION_STATUS_OK ||
        mock.create_stream(mock.state, &compute) != 0) {
        localmotion_test_destroy_runtime(runtime);
        localmotion_backend_destroy(&mock);
        return -1;
    }

    const LocalMotionObjectDescription description = {
        .object_id = 103U,
        .size_bytes = 32U,
        .initial_version = 7U,
        .retain_spill_copy = 1U,
        .initial_pool_id = 1U,
        .initially_resident = 1U,
    };
    const LocalMotionRuntimeAction release = {
        .object_id = description.object_id,
        .kind = LOCALMOTION_RUNTIME_RELEASE,
    };
    const LocalMotionRuntimeAction fetch = {
        .object_id = description.object_id,
        .kind = LOCALMOTION_RUNTIME_FETCH,
    };
    const uint64_t input = description.object_id;
    const LocalMotionTaskDescription consumer = {
        .task_id = 3U,
        .input_object_ids = &input,
        .input_count = 1U,
    };
    LocalMotionAllocation allocation = {0};
    LocalMotionObjectBinding binding = {0};
    LocalMotionObjectSnapshot completed = {0};
    LocalMotionTestStatistics statistics = {0};
    int failed = localmotion_register_object(runtime, &description) !=
            LOCALMOTION_STATUS_OK ||
        localmotion_memory_pool_allocate(runtime, 0U, description.size_bytes, 1U, compute, &allocation
        ) != LOCALMOTION_STATUS_OK ||
        localmotion_test_publish_initial(
            runtime, description.object_id, allocation.pointer, NULL
        ) != LOCALMOTION_STATUS_OK ||
        localmotion_test_admit_task(runtime, &consumer) !=
            LOCALMOTION_STATUS_OK ||
        localmotion_mock_enqueue_compute(&mock, compute, 100000000U) != 0 ||
        localmotion_test_submit_actions(
            runtime, 1U, compute, &release, 1U
        ) != LOCALMOTION_STATUS_OK || localmotion_test_submit_actions(
            runtime, 2U, compute, &fetch, 1U
        ) != LOCALMOTION_STATUS_OK ||
        localmotion_test_before_task(
            runtime, consumer.task_id, compute, &binding, 1U
        ) != LOCALMOTION_STATUS_OK ||
        binding.allocation_id == allocation.allocation_id ||
        localmotion_test_after_task(runtime, consumer.task_id, compute) !=
            LOCALMOTION_STATUS_OK ||
        localmotion_runtime_wait_idle(runtime) != LOCALMOTION_STATUS_OK ||
        localmotion_object_snapshot(
            runtime, description.object_id, &completed
        ) != LOCALMOTION_STATUS_OK ||
        localmotion_test_statistics(runtime, &statistics) !=
            LOCALMOTION_STATUS_OK ||
        completed.residency != LOCALMOTION_OBJECT_EXECUTION_READY ||
        completed.execution_pointer == NULL ||
        completed.authoritative_version != description.initial_version ||
        statistics.runtime.fetch_transfers != 1U;

    if (failed) {
        LocalMotionRuntimeFailure failure = {0};
        (void)localmotion_runtime_failure(runtime, &failure);
        fprintf(
            stderr,
            "queued release/fetch mismatch: status=%u object=%llu "
            "allocation=%llu binding=%llu residency=%u execution=%p "
            "version=%llu fetches=%llu\n",
            failure.status,
            (unsigned long long)failure.object_id,
            (unsigned long long)failure.allocation_id,
            (unsigned long long)binding.allocation_id,
            (unsigned)completed.residency,
            completed.execution_pointer,
            (unsigned long long)completed.authoritative_version,
            (unsigned long long)statistics.runtime.fetch_transfers
        );
    }

    localmotion_test_destroy_runtime(runtime);
    if (compute != 0U) {
        (void)mock.destroy_stream(mock.state, compute);
    }
    localmotion_backend_destroy(&mock);
    return failed ? -1 : 0;
}

static int nonretained_fetch_then_evict_reserves_fresh_spill(void) {
    LocalMotionBackend mock = {0};
    LocalMotionRuntime *runtime = NULL;
    LocalMotionBackendStream compute = 0U;
    const LocalMotionMockBackendConfig backend_config = {
        .fetch_delay_nanoseconds = 100000000U,
        .evict_delay_nanoseconds = 1000000U,
        .event_delay_nanoseconds = 10000000U,
    };
    if (localmotion_mock_backend_create(&backend_config, &mock) != 0) {
        return -1;
    }
    if (localmotion_test_create_runtime(&mock, 128U, 128U, 1U, 1000U, &runtime
        ) !=
            LOCALMOTION_STATUS_OK ||
        mock.create_stream(mock.state, &compute) != 0) {
        localmotion_test_destroy_runtime(runtime);
        localmotion_backend_destroy(&mock);
        return -1;
    }

    const LocalMotionObjectDescription description = {
        .object_id = 104U,
        .size_bytes = 32U,
        .initial_version = 1U,
        .retain_spill_copy = 0U,
        .initial_pool_id = 1U,
        .initially_resident = 1U,
    };
    const LocalMotionRuntimeAction fetch = {
        .object_id = description.object_id,
        .kind = LOCALMOTION_RUNTIME_FETCH,
    };
    const LocalMotionRuntimeAction evict = {
        .object_id = description.object_id,
        .kind = LOCALMOTION_RUNTIME_EVICT,
    };
    const LocalMotionObjectUpdate update = {
        .object_id = description.object_id,
        .version_delta = 1U,
    };
    const uint64_t input = description.object_id;
    const LocalMotionTaskDescription task = {
        .task_id = 2U,
        .input_object_ids = &input,
        .input_count = 1U,
        .updates = &update,
        .update_count = 1U,
        .actions = &evict,
        .action_count = 1U,
    };
    LocalMotionObjectBinding binding = {0};
    LocalMotionObjectSnapshot snapshot = {0};
    LocalMotionTestStatistics statistics = {0};
    int failed = localmotion_register_object(runtime, &description) !=
            LOCALMOTION_STATUS_OK ||
        localmotion_test_submit_actions(
            runtime, 1U, compute, &fetch, 1U
        ) != LOCALMOTION_STATUS_OK;

    for (uint32_t attempt = 0U; !failed && attempt < 500U; ++attempt) {
        failed = localmotion_object_snapshot(
            runtime, description.object_id, &snapshot
        ) != LOCALMOTION_STATUS_OK;
        if (!failed && snapshot.residency == LOCALMOTION_OBJECT_FETCHING) {
            break;
        }
        sleep_milliseconds(1U);
    }
    failed = failed || snapshot.residency != LOCALMOTION_OBJECT_FETCHING ||
        localmotion_test_admit_task(runtime, &task) !=
            LOCALMOTION_STATUS_OK || localmotion_test_before_task(
            runtime, task.task_id, compute, &binding, 1U
        ) != LOCALMOTION_STATUS_OK ||
        localmotion_mock_enqueue_compute(&mock, compute, 1000000U) != 0 ||
        localmotion_test_after_task(
            runtime, task.task_id, compute
        ) != LOCALMOTION_STATUS_OK ||
        localmotion_runtime_wait_idle(runtime) != LOCALMOTION_STATUS_OK ||
        localmotion_object_snapshot(
            runtime, description.object_id, &snapshot
        ) != LOCALMOTION_STATUS_OK ||
        localmotion_test_statistics(runtime, &statistics) !=
            LOCALMOTION_STATUS_OK ||
        snapshot.residency != LOCALMOTION_OBJECT_SPILL_ONLY ||
        !snapshot.spill_current || !snapshot.has_spill_lease ||
        snapshot.authoritative_version != 2U ||
        statistics.runtime.fetch_transfers != 1U ||
        statistics.runtime.evict_transfers != 1U ||
        statistics.execution.allocated_bytes != 0U ||
        statistics.spill.allocated_bytes != description.size_bytes;

    if (failed) {
        fprintf(
            stderr,
            "nonretained fetch/evict mismatch: residency=%u spill=%u "
            "lease=%u version=%llu fetches=%llu evicts=%llu "
            "execution_bytes=%llu spill_bytes=%llu\n",
            (unsigned)snapshot.residency,
            (unsigned)snapshot.spill_current,
            (unsigned)snapshot.has_spill_lease,
            (unsigned long long)snapshot.authoritative_version,
            (unsigned long long)statistics.runtime.fetch_transfers,
            (unsigned long long)statistics.runtime.evict_transfers,
            (unsigned long long)statistics.execution.allocated_bytes,
            (unsigned long long)statistics.spill.allocated_bytes
        );
    }
    localmotion_test_destroy_runtime(runtime);
    if (compute != 0U) {
        (void)mock.destroy_stream(mock.state, compute);
    }
    localmotion_backend_destroy(&mock);
    return failed ? -1 : 0;
}

static int nonretained_publication_reuses_unfetched_spill(void) {
    Fixture fixture = {0};
    if (fixture_create(&fixture) != 0) {
        return -1;
    }
    const LocalMotionObjectDescription object = {
        .object_id = 105U,
        .size_bytes = 32U,
        .initial_pool_id = 1U,
        .initially_resident = 1U,
        .retain_spill_copy = 0U,
    };
    const LocalMotionObjectUpdate update = {
        .object_id = object.object_id,
        .version_delta = 1U,
    };
    const LocalMotionRuntimeAction evict = {
        .object_id = object.object_id,
        .kind = LOCALMOTION_RUNTIME_EVICT,
    };
    const LocalMotionTaskDescription task = {
        .task_id = 105U,
        .updates = &update,
        .update_count = 1U,
        .actions = &evict,
        .action_count = 1U,
    };
    int failed = localmotion_register_object(fixture.runtime, &object) !=
            LOCALMOTION_STATUS_OK ||
        localmotion_test_admit_task(fixture.runtime, &task) != LOCALMOTION_STATUS_OK;
    for (uint32_t iteration = 0U; !failed && iteration < 16U; ++iteration) {
        LocalMotionAllocation value = {0};
        LocalMotionTestStatistics statistics = {0};
        uint8_t actual[32] = {0};
        failed = localmotion_memory_pool_allocate(
                fixture.runtime, 0U, object.size_bytes, 1U, fixture.compute, &value
            ) != LOCALMOTION_STATUS_OK ||
            localmotion_test_publish_initial(
                fixture.runtime, object.object_id, value.pointer, NULL
            ) != LOCALMOTION_STATUS_OK ||
            localmotion_test_before_task(
                fixture.runtime, task.task_id, fixture.compute, NULL, 0U
            ) != LOCALMOTION_STATUS_OK;
        if (failed) {
            break;
        }
        memset(value.pointer, (int)iteration + 1, sizeof(actual));
        failed = localmotion_test_after_task(
                fixture.runtime, task.task_id, fixture.compute
            ) != LOCALMOTION_STATUS_OK ||
            localmotion_runtime_wait_idle(fixture.runtime) != LOCALMOTION_STATUS_OK ||
            localmotion_test_statistics(fixture.runtime, &statistics) !=
                LOCALMOTION_STATUS_OK ||
            statistics.spill.allocated_bytes != object.size_bytes ||
            localmotion_read_object(
                fixture.runtime, object.object_id, 1U, actual, sizeof(actual)
            ) != LOCALMOTION_STATUS_OK;
        for (uint32_t index = 0U; !failed && index < sizeof(actual); ++index) {
            failed = actual[index] != iteration + 1U;
        }
    }
    fixture_destroy(&fixture);
    return failed ? -1 : 0;
}

static int completed_evict_preserves_later_submitted_fetch(void) {
    LocalMotionBackend mock = {0};
    LocalMotionRuntime *runtime = NULL;
    LocalMotionBackendStream compute = 0U;
    const LocalMotionMockBackendConfig backend_config = {
        .evict_delay_nanoseconds = 1000000U,
        .event_delay_nanoseconds = 10000000U,
    };
    if (localmotion_mock_backend_create(&backend_config, &mock) != 0) {
        return -1;
    }
    if (localmotion_test_create_runtime(&mock, 128U, 128U, 1U, 1000U, &runtime
        ) !=
            LOCALMOTION_STATUS_OK ||
        mock.create_stream(mock.state, &compute) != 0) {
        localmotion_test_destroy_runtime(runtime);
        localmotion_backend_destroy(&mock);
        return -1;
    }

    const LocalMotionObjectDescription target = {
        .object_id = 106U,
        .size_bytes = 32U,
        .initial_version = 1U,
        .retain_spill_copy = 1U,
    };
    const LocalMotionRuntimeAction target_evict = {
        .object_id = target.object_id,
        .kind = LOCALMOTION_RUNTIME_EVICT,
    };
    const LocalMotionRuntimeAction target_fetch = {
        .object_id = target.object_id,
        .kind = LOCALMOTION_RUNTIME_FETCH,
    };
    const LocalMotionTaskDescription consumer = {
        .task_id = 3U, .input_object_ids = &target.object_id, .input_count = 1U,
    };
    LocalMotionAllocation target_allocation = {0};
    int failed = localmotion_register_object(runtime, &target) !=
            LOCALMOTION_STATUS_OK ||
        localmotion_memory_pool_allocate(runtime, 0U, target.size_bytes, 1U, compute, &target_allocation
        ) != LOCALMOTION_STATUS_OK ||
        localmotion_test_publish_initial(
            runtime, target.object_id, target_allocation.pointer, NULL
        ) != LOCALMOTION_STATUS_OK ||
        localmotion_test_admit_task(runtime, &consumer) != LOCALMOTION_STATUS_OK ||
        localmotion_test_submit_actions(
            runtime, 1U, compute, &target_evict, 1U
        ) != LOCALMOTION_STATUS_OK || localmotion_test_submit_actions(
            runtime, 2U, compute, &target_fetch, 1U
        ) != LOCALMOTION_STATUS_OK;

    LocalMotionObjectSnapshot submitted = {0};
    LocalMotionObjectSnapshot snapshot = {0};
    LocalMotionObjectBinding binding = {0};
    LocalMotionTestStatistics statistics = {0};
    failed = failed || localmotion_test_before_task(
            runtime, consumer.task_id, compute, &binding, 1U
        ) != LOCALMOTION_STATUS_OK || localmotion_object_snapshot(
            runtime, target.object_id, &submitted
        ) != LOCALMOTION_STATUS_OK ||
        (submitted.residency != LOCALMOTION_OBJECT_FETCHING &&
         submitted.residency != LOCALMOTION_OBJECT_EXECUTION_READY) ||
        binding.pointer == NULL || submitted.execution_pointer != binding.pointer ||
        binding.allocation_id == target_allocation.allocation_id ||
        binding.allocation_id != submitted.allocation_id ||
        localmotion_test_after_task(runtime, consumer.task_id, compute) != LOCALMOTION_STATUS_OK ||
        localmotion_runtime_wait_idle(runtime) != LOCALMOTION_STATUS_OK ||
        localmotion_object_snapshot(runtime, target.object_id, &snapshot) !=
            LOCALMOTION_STATUS_OK ||
        localmotion_test_statistics(runtime, &statistics) !=
            LOCALMOTION_STATUS_OK ||
        snapshot.residency != LOCALMOTION_OBJECT_EXECUTION_READY ||
        snapshot.allocation_id != binding.allocation_id ||
        statistics.runtime.evict_transfers != 1U ||
        statistics.runtime.fetch_transfers != 1U;
    if (failed) {
        fprintf(
            stderr,
            "submitted fetch mismatch: submitted_residency=%u "
            "submitted_execution=%p final_residency=%u fetches=%llu\n",
            (unsigned)submitted.residency,
            submitted.execution_pointer,
            (unsigned)snapshot.residency,
            (unsigned long long)statistics.runtime.fetch_transfers
        );
    }

    localmotion_test_destroy_runtime(runtime);
    if (compute != 0U) {
        (void)mock.destroy_stream(mock.state, compute);
    }
    localmotion_backend_destroy(&mock);
    return failed ? -1 : 0;
}

static int consumer_waits_for_latest_queued_fetch_generation(void) {
    LocalMotionBackend mock = {0};
    LocalMotionRuntime *runtime = NULL;
    LocalMotionBackendStream compute = 0U;
    const LocalMotionMockBackendConfig backend_config = {
        .fetch_delay_nanoseconds = 50000000U,
        .event_delay_nanoseconds = 1000000U,
    };
    if (localmotion_mock_backend_create(&backend_config, &mock) != 0) {
        return -1;
    }
    if (localmotion_test_create_runtime(&mock, 128U, 128U, 1U, 1000U, &runtime
        ) !=
            LOCALMOTION_STATUS_OK ||
        mock.create_stream(mock.state, &compute) != 0) {
        localmotion_test_destroy_runtime(runtime);
        localmotion_backend_destroy(&mock);
        return -1;
    }

    const LocalMotionObjectDescription object = {
        .object_id = 107U,
        .size_bytes = 32U,
        .initial_version = 1U,
        .retain_spill_copy = 1U,
        .initial_pool_id = 1U,
        .initially_resident = 1U,
    };
    const LocalMotionRuntimeAction fetch = {
        .object_id = object.object_id,
        .kind = LOCALMOTION_RUNTIME_FETCH,
    };
    const LocalMotionRuntimeAction release = {
        .object_id = object.object_id,
        .kind = LOCALMOTION_RUNTIME_RELEASE,
    };
    const uint64_t input = object.object_id;
    const LocalMotionTaskDescription consumer = {
        .task_id = 73U,
        .input_object_ids = &input,
        .input_count = 1U,
    };
    LocalMotionObjectSnapshot first_fetch = {0};
    LocalMotionObjectSnapshot completed = {0};
    LocalMotionObjectBinding binding = {0};
    LocalMotionTestStatistics statistics = {0};
    int failed = localmotion_register_object(runtime, &object) !=
            LOCALMOTION_STATUS_OK ||
        localmotion_test_admit_task(runtime, &consumer) !=
            LOCALMOTION_STATUS_OK ||
        localmotion_test_submit_actions(
            runtime, 70U, compute, &fetch, 1U
        ) != LOCALMOTION_STATUS_OK;

    for (uint32_t attempt = 0U; !failed && attempt < 500U; ++attempt) {
        failed = localmotion_object_snapshot(
            runtime, object.object_id, &first_fetch
        ) != LOCALMOTION_STATUS_OK;
        if (!failed &&
            first_fetch.residency == LOCALMOTION_OBJECT_FETCHING) {
            break;
        }
        sleep_milliseconds(1U);
    }
    failed = failed ||
        first_fetch.residency != LOCALMOTION_OBJECT_FETCHING ||
        localmotion_test_submit_actions(
            runtime, 71U, compute, &release, 1U
        ) != LOCALMOTION_STATUS_OK || localmotion_test_submit_actions(
            runtime, 72U, compute, &fetch, 1U
        ) != LOCALMOTION_STATUS_OK ||
        localmotion_test_before_task(
            runtime, consumer.task_id, compute, &binding, 1U
        ) != LOCALMOTION_STATUS_OK ||
        binding.allocation_id == first_fetch.allocation_id ||
        localmotion_test_after_task(runtime, consumer.task_id, compute) !=
            LOCALMOTION_STATUS_OK ||
        localmotion_runtime_wait_idle(runtime) != LOCALMOTION_STATUS_OK ||
        localmotion_object_snapshot(
            runtime, object.object_id, &completed
        ) != LOCALMOTION_STATUS_OK ||
        localmotion_test_statistics(runtime, &statistics) !=
            LOCALMOTION_STATUS_OK ||
        completed.residency != LOCALMOTION_OBJECT_EXECUTION_READY ||
        completed.allocation_id != binding.allocation_id ||
        statistics.runtime.fetch_transfers != 2U;

    if (failed) {
        fprintf(
            stderr,
            "latest fetch generation mismatch: first=%llu binding=%llu "
            "completed=%llu residency=%u fetches=%llu\n",
            (unsigned long long)first_fetch.allocation_id,
            (unsigned long long)binding.allocation_id,
            (unsigned long long)completed.allocation_id,
            (unsigned)completed.residency,
            (unsigned long long)statistics.runtime.fetch_transfers
        );
    }
    localmotion_test_destroy_runtime(runtime);
    if (compute != 0U) {
        (void)mock.destroy_stream(mock.state, compute);
    }
    localmotion_backend_destroy(&mock);
    return failed ? -1 : 0;
}

#define REQUIRE_CANARY(expression)                                           \
    do {                                                                     \
        if ((expression) != 0) {                                             \
            fprintf(stderr, "runtime transition failed: %s\n", #expression); \
            return EXIT_FAILURE;                                            \
        }                                                                    \
    } while (0)

/*
 * A write-back refreshes the spill copy and keeps the execution copy; one
 * that finds the spill copy current copies nothing; a release scheduled
 * behind a write-back still on the lane frees the execution copy once the
 * copy has landed. The evict lane is slowed so the release is scheduled
 * while the copy is in flight. One task names an object once, so the
 * release comes as its own batch behind the task that wrote back.
 */
static int write_back_keeps_execution_and_refreshes_spill(void) {
    LocalMotionBackend mock = {0};
    LocalMotionRuntime *runtime = NULL;
    LocalMotionBackendStream compute = 0U;
    const LocalMotionMockBackendConfig backend_config = {
        .fetch_delay_nanoseconds = 1000U,
        .evict_delay_nanoseconds = 50000000U,
    };
    if (localmotion_mock_backend_create(&backend_config, &mock) != 0) {
        return -1;
    }
    if (localmotion_test_create_runtime(
            &mock, 128U, 256U, 1U, 1000U, &runtime
        ) != LOCALMOTION_STATUS_OK ||
        mock.create_stream(mock.state, &compute) != 0) {
        localmotion_test_destroy_runtime(runtime);
        localmotion_backend_destroy(&mock);
        return -1;
    }
    const LocalMotionObjectDescription state = {
        .object_id = 130U,
        .size_bytes = 32U,
        .retain_spill_copy = 1U,
        .initial_pool_id = 1U,
        .initially_resident = 1U,
    };
    const LocalMotionObjectUpdate update = {
        .object_id = state.object_id,
        .version_delta = 1U,
    };
    const LocalMotionRuntimeAction write_back = {
        .object_id = state.object_id,
        .kind = LOCALMOTION_RUNTIME_WRITE_BACK,
    };
    const LocalMotionRuntimeAction release = {
        .object_id = state.object_id,
        .kind = LOCALMOTION_RUNTIME_RELEASE,
    };
    const uint64_t input = state.object_id;
    /* Each task writes the state and writes it back at its own boundary. */
    const LocalMotionTaskDescription first_update = {
        .task_id = 31U,
        .input_object_ids = &input,
        .input_count = 1U,
        .updates = &update,
        .update_count = 1U,
        .actions = &write_back,
        .action_count = 1U,
    };
    const LocalMotionTaskDescription second_update = {
        .task_id = 32U,
        .input_object_ids = &input,
        .input_count = 1U,
        .updates = &update,
        .update_count = 1U,
        .actions = &write_back,
        .action_count = 1U,
    };
    LocalMotionAllocation allocation = {0};
    LocalMotionObjectBinding binding = {0};
    LocalMotionObjectSnapshot snapshot = {0};
    LocalMotionTestStatistics statistics = {0};
    const char *stage = "register";
    int failed = localmotion_register_object(runtime, &state) !=
        LOCALMOTION_STATUS_OK;
    if (!failed) {
        stage = "allocate";
        failed = localmotion_memory_pool_allocate(
            runtime, 0U, state.size_bytes, 1U, compute, &allocation
        ) != LOCALMOTION_STATUS_OK;
    }
    if (!failed) {
        stage = "publish initial";
        failed = localmotion_test_publish_initial(
            runtime, state.object_id, allocation.pointer, NULL
        ) != LOCALMOTION_STATUS_OK;
    }
    if (!failed) {
        stage = "admit the tasks";
        failed = localmotion_test_admit_task(runtime, &first_update) !=
                LOCALMOTION_STATUS_OK ||
            localmotion_test_admit_task(runtime, &second_update) !=
                LOCALMOTION_STATUS_OK;
    }
    if (!failed) {
        /* The spill copy is current at registration: nothing to copy. */
        stage = "write-back of a current copy";
        failed = localmotion_test_submit_actions(
                runtime, 1U, compute, &write_back, 1U
            ) != LOCALMOTION_STATUS_OK ||
            localmotion_runtime_wait_idle(runtime) != LOCALMOTION_STATUS_OK ||
            localmotion_test_statistics(runtime, &statistics) !=
                LOCALMOTION_STATUS_OK ||
            statistics.runtime.evict_transfers != 0U;
    }
    if (!failed) {
        /* Written, the state is copied back and stays resident. */
        stage = "write-back after a write";
        failed = localmotion_test_before_task(
                runtime, first_update.task_id, compute, &binding, 1U
            ) != LOCALMOTION_STATUS_OK ||
            localmotion_test_after_task(
                runtime, first_update.task_id, compute
            ) != LOCALMOTION_STATUS_OK ||
            localmotion_runtime_wait_idle(runtime) != LOCALMOTION_STATUS_OK ||
            localmotion_object_snapshot(runtime, state.object_id, &snapshot) !=
                LOCALMOTION_STATUS_OK ||
            snapshot.residency != LOCALMOTION_OBJECT_EXECUTION_READY ||
            snapshot.execution_pointer == NULL || !snapshot.spill_current ||
            snapshot.spill_version != snapshot.authoritative_version ||
            localmotion_test_statistics(runtime, &statistics) !=
                LOCALMOTION_STATUS_OK ||
            statistics.runtime.evict_transfers != 1U;
    }
    if (!failed) {
        /* Written again, the release scheduled while the write-back is on
         * the lane frees the execution copy once the copy has landed. */
        stage = "release behind a write-back";
        failed = localmotion_test_before_task(
                runtime, second_update.task_id, compute, &binding, 1U
            ) != LOCALMOTION_STATUS_OK ||
            localmotion_test_after_task(
                runtime, second_update.task_id, compute
            ) != LOCALMOTION_STATUS_OK ||
            localmotion_test_submit_actions(
                runtime, 2U, compute, &release, 1U
            ) != LOCALMOTION_STATUS_OK ||
            localmotion_runtime_wait_idle(runtime) != LOCALMOTION_STATUS_OK ||
            localmotion_object_snapshot(runtime, state.object_id, &snapshot) !=
                LOCALMOTION_STATUS_OK ||
            snapshot.residency != LOCALMOTION_OBJECT_SPILL_ONLY ||
            snapshot.execution_pointer != NULL || !snapshot.spill_current ||
            snapshot.spill_version != snapshot.authoritative_version ||
            localmotion_test_statistics(runtime, &statistics) !=
                LOCALMOTION_STATUS_OK ||
            statistics.runtime.evict_transfers != 2U;
    }
    if (failed) {
        LocalMotionRuntimeFailure failure = {0};
        (void)localmotion_runtime_failure(runtime, &failure);
        fprintf(
            stderr,
            "write-back mismatch at %s: status=%u object=%llu residency=%u "
            "execution=%p spill_current=%u spill_version=%llu "
            "authoritative=%llu evicts=%llu\n",
            stage,
            failure.status,
            (unsigned long long)failure.object_id,
            (unsigned)snapshot.residency,
            snapshot.execution_pointer,
            (unsigned)snapshot.spill_current,
            (unsigned long long)snapshot.spill_version,
            (unsigned long long)snapshot.authoritative_version,
            (unsigned long long)statistics.runtime.evict_transfers
        );
    }
    localmotion_test_destroy_runtime(runtime);
    if (compute != 0U) {
        (void)mock.destroy_stream(mock.state, compute);
    }
    localmotion_backend_destroy(&mock);
    return failed ? -1 : 0;
}

int main(void) {
    REQUIRE_CANARY(spill_object_rekey_preserves_authoritative_lease());
    REQUIRE_CANARY(invalid_action(0U, LOCALMOTION_RUNTIME_FETCH));
    REQUIRE_CANARY(invalid_action(1U, LOCALMOTION_RUNTIME_RELEASE));
    REQUIRE_CANARY(invalid_action(1U, LOCALMOTION_RUNTIME_EVICT));
    REQUIRE_CANARY(invalid_action(0U, LOCALMOTION_RUNTIME_WRITE_BACK));
    REQUIRE_CANARY(invalid_before_task(0U));
    REQUIRE_CANARY(invalid_before_task(1U));
    REQUIRE_CANARY(duplicate_action());
    REQUIRE_CANARY(output_allocation_handoff());
    REQUIRE_CANARY(output_handoff_requires_admitted_release());
    REQUIRE_CANARY(chained_output_allocation_handoff());
    REQUIRE_CANARY(valid_transition_paths());
    REQUIRE_CANARY(fetch_window_is_submitted_without_wire_blocking());
    REQUIRE_CANARY(inflight_fetch_transfers_to_caller());
    REQUIRE_CANARY(evict_window_is_enqueued_without_dispatch_serialization());
    REQUIRE_CANARY(trigger_reservation_failure_reports_no_progress());
    REQUIRE_CANARY(immutable_execution_admission());
    REQUIRE_CANARY(caller_handoff_preserves_recurrent_object_identity());
    REQUIRE_CANARY(shared_task_completion_event_survives_action_reuse());
    REQUIRE_CANARY(admitted_task_allocates_dynamic_ranges());
    REQUIRE_CANARY(admitted_reuse_reacquires_retired_dynamic_range());
    REQUIRE_CANARY(admitted_allocation_without_progress_reports_no_progress());
    REQUIRE_CANARY(admitted_dynamic_allocations_use_deterministic_low_ranges());
    REQUIRE_CANARY(admitted_task_rejects_envelope_excess());
    REQUIRE_CANARY(admitted_task_accepts_exact_allocation_contract());
    REQUIRE_CANARY(delayed_free_is_not_charged_to_later_task_invocation());
    REQUIRE_CANARY(admitted_task_rejects_allocation_contract_geometry_mismatch());
    REQUIRE_CANARY(admitted_task_rejects_incomplete_allocation_contract());
    REQUIRE_CANARY(admitted_task_reconciles_ordered_scratch_and_omissions());
    REQUIRE_CANARY(admitted_task_accepts_permuted_free_group());
    REQUIRE_CANARY(admitted_free_groups_preserve_allocation_deadlines());
    REQUIRE_CANARY(admitted_fetch_reserves_dynamic_capacity());
    REQUIRE_CANARY(execution_plan_lifecycle());
    REQUIRE_CANARY(functional_mutation_replaces_lease_without_copy());
    REQUIRE_CANARY(functional_mutation_supersedes_inflight_fetch());
    REQUIRE_CANARY(queued_release_causally_precedes_fetch());
    REQUIRE_CANARY(nonretained_fetch_then_evict_reserves_fresh_spill());
    REQUIRE_CANARY(nonretained_publication_reuses_unfetched_spill());
    REQUIRE_CANARY(completed_evict_preserves_later_submitted_fetch());
    REQUIRE_CANARY(consumer_waits_for_latest_queued_fetch_generation());
    REQUIRE_CANARY(write_back_keeps_execution_and_refreshes_spill());
    return EXIT_SUCCESS;
}
