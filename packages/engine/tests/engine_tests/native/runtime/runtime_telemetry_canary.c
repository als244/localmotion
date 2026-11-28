#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include <localmotion/backend_mock.h>
#include <localmotion/runtime.h>

#include "runtime_test.h"

static int create_runtime(
    LocalMotionBackend *mock,
    LocalMotionRuntime **runtime,
    LocalMotionBackendStream *compute
) {
    const LocalMotionMockBackendConfig mock_config = {0};
    if (localmotion_mock_backend_create(&mock_config, mock) != 0) {
        return -1;
    }
    if (localmotion_test_create_runtime(mock, 256U, 0U, 1U, 1000U, runtime
        ) !=
            LOCALMOTION_STATUS_OK ||
        mock->create_stream(mock->state, compute) != 0) {
        localmotion_test_destroy_runtime(*runtime);
        localmotion_backend_destroy(mock);
        return -1;
    }
    return 0;
}

static void destroy_runtime(
    LocalMotionBackend *mock,
    LocalMotionRuntime *runtime,
    LocalMotionBackendStream compute
) {
    (void)localmotion_runtime_close(runtime);
    (void)mock->destroy_stream(mock->state, compute);
    localmotion_test_destroy_runtime(runtime);
    localmotion_backend_destroy(mock);
}

static int ordered_task_capture(void) {
    LocalMotionBackend mock = {0};
    LocalMotionRuntime *runtime = NULL;
    LocalMotionBackendStream compute = 0U;
    if (create_runtime(&mock, &runtime, &compute) != 0) {
        return -1;
    }
    LocalMotionAllocation first = {0};
    LocalMotionAllocation second = {0};
    const LocalMotionObjectDescription object = {
        .object_id = 9U,
        .size_bytes = 96U,
    };
    /* A scope names a plan that exists, so open one for it to name. */
    LocalMotionPlan *scope_plan = NULL;
    const LocalMotionPlanDescription roles = {
        .execution_pool_id = 0U,
        .spill_pool_id = 1U,
        .fetch_route_id = 0U,
        .evict_route_id = 1U,
    };
    int failed = localmotion_test_plan_create(runtime, &roles, &scope_plan) !=
            LOCALMOTION_STATUS_OK ||
        localmotion_allocation_telemetry_start(runtime, 8U) !=
            LOCALMOTION_STATUS_OK ||
        localmotion_allocation_scope_begin(
            runtime, 0U, localmotion_plan_id(scope_plan), 42U
        ) !=
            LOCALMOTION_STATUS_OK ||
        localmotion_memory_pool_allocate(runtime, 0U, 64U, 1U, compute, &first) !=
            LOCALMOTION_STATUS_OK ||
        localmotion_memory_pool_free(runtime, 0U, first.allocation_id, compute) !=
            LOCALMOTION_STATUS_OK ||
        localmotion_memory_pool_allocate(runtime, 0U, 96U, 1U, compute, &second) !=
            LOCALMOTION_STATUS_OK ||
        localmotion_register_object(runtime, &object) !=
            LOCALMOTION_STATUS_OK ||
        localmotion_test_publish_initial(runtime, object.object_id, second.pointer, NULL) !=
            LOCALMOTION_STATUS_OK ||
        localmotion_allocation_scope_end(runtime, 42U, compute) !=
            LOCALMOTION_STATUS_OK ||
        localmotion_allocation_telemetry_stop(runtime) !=
            LOCALMOTION_STATUS_OK;

    uint64_t count = 0U;
    LocalMotionAllocationEvent events[8] = {{0}};
    LocalMotionTestStatistics statistics = {0};
    failed = failed || localmotion_allocation_telemetry_read(
            runtime, NULL, 0U, &count
        ) != LOCALMOTION_STATUS_OK || (count != 4U && count != 5U) ||
        localmotion_allocation_telemetry_read(
            runtime, events, 8U, &count
        ) != LOCALMOTION_STATUS_OK ||
        localmotion_test_statistics(runtime, &statistics) !=
            LOCALMOTION_STATUS_OK ||
        statistics.runtime.allocation_events != count ||
        statistics.runtime.allocation_event_capacity != 8U ||
        statistics.runtime.allocation_event_overflow != 0U;
    const uint8_t expected_logical_kinds[] = {
        LOCALMOTION_ALLOCATION_CREATED,
        LOCALMOTION_ALLOCATION_LOGICAL_FREED,
        LOCALMOTION_ALLOCATION_CREATED,
        LOCALMOTION_ALLOCATION_PROMOTED,
    };
    const uint64_t expected_logical_bytes[] = {64U, 64U, 96U, 96U};
    LocalMotionAllocationEvent logical_events[4] = {{0}};
    uint64_t logical_count = 0U;
    for (uint64_t index = 0U; !failed && index < count; ++index) {
        if (events[index].sequence != index || events[index].task_id != 42U ||
            (events[index].kind == LOCALMOTION_ALLOCATION_RELEASED &&
             events[index].charged_bytes != 64U)) {
            failed = 1;
        } else if (events[index].kind != LOCALMOTION_ALLOCATION_RELEASED) {
            if (logical_count >= 4U) {
                failed = 1;
            } else {
                logical_events[logical_count++] = events[index];
            }
        }
    }
    for (uint64_t index = 0U; !failed && index < logical_count; ++index) {
        if (logical_events[index].kind != expected_logical_kinds[index] ||
            logical_events[index].charged_bytes != expected_logical_bytes[index]) {
            failed = 1;
        }
    }
    if (!failed &&
        (logical_count != 4U ||
         logical_events[0].slab_offset != 0U ||
         logical_events[2].slab_offset != 64U ||
         logical_events[0].category != LOCALMOTION_ALLOCATION_ANONYMOUS ||
         logical_events[3].category != LOCALMOTION_ALLOCATION_PLANNED_OBJECT)) {
            failed = 1;
    }
    if (failed) {
        fprintf(stderr, "telemetry count=%llu logical=%llu\n",
            (unsigned long long)count,
            (unsigned long long)logical_count);
        for (uint64_t index = 0U; index < count && index < 8U; ++index) {
            fprintf(stderr,
                "event[%llu] sequence=%llu task=%llu kind=%u bytes=%llu "
                "offset=%llu category=%u\n",
                (unsigned long long)index,
                (unsigned long long)events[index].sequence,
                (unsigned long long)events[index].task_id,
                (unsigned int)events[index].kind,
                (unsigned long long)events[index].charged_bytes,
                (unsigned long long)events[index].slab_offset,
                (unsigned int)events[index].category);
        }
    }
    destroy_runtime(&mock, runtime, compute);
    return failed ? -1 : 0;
}

static int same_stream_retirement_is_task_batched(void) {
    LocalMotionBackend mock = {0};
    LocalMotionRuntime *runtime = NULL;
    LocalMotionBackendStream compute = 0U;
    if (create_runtime(&mock, &runtime, &compute) != 0) {
        return -1;
    }
    LocalMotionMockBackendStatistics before = {0};
    LocalMotionMockBackendStatistics during = {0};
    LocalMotionMockBackendStatistics after = {0};
    const LocalMotionTaskDescription task = {.task_id = 77U};
    localmotion_mock_backend_statistics(&mock, &before);
    int failed = localmotion_test_admit_task(runtime, &task) !=
            LOCALMOTION_STATUS_OK || localmotion_test_before_task(
            runtime, task.task_id, compute, NULL, 0U
        ) != LOCALMOTION_STATUS_OK;
    for (uint32_t index = 0U; !failed && index < 2500U; ++index) {
        LocalMotionAllocation allocation = {0};
        failed = localmotion_memory_pool_allocate(runtime, 0U, 64U, 1U, compute, &allocation
            ) != LOCALMOTION_STATUS_OK;
        failed = failed || localmotion_memory_pool_free(runtime, 0U, allocation.allocation_id, compute
        ) != LOCALMOTION_STATUS_OK;
    }
    localmotion_mock_backend_statistics(&mock, &during);
    LocalMotionTestStatistics during_runtime = {0};
    failed = failed || localmotion_test_statistics(runtime, &during_runtime) != LOCALMOTION_STATUS_OK ||
        during.operation_count != before.operation_count ||
        during_runtime.runtime.pending_retirements != 1U ||
        during_runtime.execution.allocated_bytes != 64U ||
        during_runtime.execution.live_allocations != 1U ||
        localmotion_test_after_task(
            runtime, task.task_id, compute
        ) != LOCALMOTION_STATUS_OK ||
        localmotion_runtime_wait_idle(runtime) != LOCALMOTION_STATUS_OK;
    localmotion_mock_backend_statistics(&mock, &after);
    LocalMotionTestStatistics runtime_statistics = {0};
    failed = failed || localmotion_test_statistics(runtime, &runtime_statistics) != LOCALMOTION_STATUS_OK ||
        runtime_statistics.runtime.pending_retirements != 0U ||
        runtime_statistics.execution.allocated_bytes != 0U ||
        after.operation_count - during.operation_count >= 32U;
    if (failed) {
        fprintf(
            stderr,
            "task retirement batching before=%llu during=%llu after=%llu "
            "during_pending=%llu during_live=%llu during_allocated=%llu "
            "pending=%llu actions=%llu allocated=%llu\n",
            (unsigned long long)before.operation_count,
            (unsigned long long)during.operation_count,
            (unsigned long long)after.operation_count,
            (unsigned long long)during_runtime.runtime.pending_retirements,
            (unsigned long long)during_runtime.execution.live_allocations,
            (unsigned long long)during_runtime.execution.allocated_bytes,
            (unsigned long long)runtime_statistics.runtime.pending_retirements,
            (unsigned long long)runtime_statistics.runtime.queued_actions,
            (unsigned long long)runtime_statistics.execution.allocated_bytes
        );
    }
    destroy_runtime(&mock, runtime, compute);
    return failed ? -1 : 0;
}

static int queued_transfers_survive_retirement_only_task(void) {
    LocalMotionBackend mock = {0};
    const LocalMotionMockBackendConfig mock_config = {
        .fetch_delay_nanoseconds = 100000000U,
    };
    if (localmotion_mock_backend_create(&mock_config, &mock) != 0) {
        return -1;
    }
    LocalMotionRuntime *runtime = NULL;
    LocalMotionBackendStream compute = 0U;
    int failed = localmotion_test_create_runtime(&mock, 256U, 128U, 1U, 1000U, &runtime
        ) !=
            LOCALMOTION_STATUS_OK ||
        mock.create_stream(mock.state, &compute) != 0;
    const LocalMotionObjectDescription objects[] = {
        {
            .object_id = 20U,
            .size_bytes = 32U,
            .initial_pool_id = 1U,
            .initially_resident = 1U,
        },
        {
            .object_id = 21U,
            .size_bytes = 32U,
            .initial_pool_id = 1U,
            .initially_resident = 1U,
        },
        {
            .object_id = 22U,
            .size_bytes = 32U,
            .initial_pool_id = 1U,
            .initially_resident = 1U,
        },
    };
    const LocalMotionRuntimeAction initial[] = {
        {.object_id = 20U, .kind = LOCALMOTION_RUNTIME_FETCH},
        {.object_id = 21U, .kind = LOCALMOTION_RUNTIME_FETCH},
    };
    const LocalMotionRuntimeAction appended = {
        .object_id = 22U,
        .kind = LOCALMOTION_RUNTIME_FETCH,
    };
    const LocalMotionTaskDescription temporary_task = {.task_id = 81U};
    for (uint32_t index = 0U; !failed && index < 3U; ++index) {
        failed = localmotion_register_object(runtime, &objects[index]) !=
            LOCALMOTION_STATUS_OK;
    }
    failed = failed || localmotion_test_submit_actions(
            runtime, 80U, compute, initial, 2U
        ) != LOCALMOTION_STATUS_OK || localmotion_test_admit_task(
            runtime, &temporary_task
        ) != LOCALMOTION_STATUS_OK || localmotion_test_before_task(
            runtime, temporary_task.task_id, compute, NULL, 0U
        ) != LOCALMOTION_STATUS_OK;
    LocalMotionAllocation temporary = {0};
    failed = failed || localmotion_memory_pool_allocate(runtime, 0U, 16U, 1U, compute, &temporary
        ) != LOCALMOTION_STATUS_OK ||
        localmotion_memory_pool_free(runtime, 0U, temporary.allocation_id, compute) !=
            LOCALMOTION_STATUS_OK ||
        localmotion_test_after_task(
            runtime, temporary_task.task_id, compute
        ) != LOCALMOTION_STATUS_OK || localmotion_test_submit_actions(
            runtime, 82U, compute, &appended, 1U
        ) != LOCALMOTION_STATUS_OK ||
        localmotion_runtime_wait_idle(runtime) != LOCALMOTION_STATUS_OK;
    for (uint32_t index = 0U; !failed && index < 3U; ++index) {
        LocalMotionObjectSnapshot snapshot = {0};
        failed = localmotion_object_snapshot(
                runtime, objects[index].object_id, &snapshot
            ) != LOCALMOTION_STATUS_OK ||
            snapshot.residency != LOCALMOTION_OBJECT_EXECUTION_READY ||
            snapshot.execution_pointer == NULL;
    }
    if (failed) {
        fprintf(stderr, "retirement-only task dropped a queued transfer\n");
    }
    destroy_runtime(&mock, runtime, compute);
    return failed ? -1 : 0;
}

static int all_completed_retirements_precede_action_admission(void) {
    LocalMotionBackend mock = {0};
    const LocalMotionMockBackendConfig mock_config = {
        .event_delay_nanoseconds = 100000000U,
    };
    if (localmotion_mock_backend_create(&mock_config, &mock) != 0) {
        return -1;
    }
    LocalMotionRuntime *runtime = NULL;
    LocalMotionBackendStream compute = 0U;
    int failed = localmotion_test_create_runtime(&mock, 128U, 128U, 1U, 1000U, &runtime
        ) !=
            LOCALMOTION_STATUS_OK ||
        mock.create_stream(mock.state, &compute) != 0 ||
        localmotion_runtime_reserve_memory_lease_records(
            runtime, 0U, 8U
        ) != LOCALMOTION_STATUS_OK;
    const LocalMotionObjectDescription object = {
        .object_id = 30U,
        .size_bytes = 96U,
        .initial_pool_id = 1U,
        .initially_resident = 1U,
    };
    LocalMotionAllocation first = {0};
    LocalMotionAllocation second = {0};
    const LocalMotionTaskDescription allocator_task = {.task_id = 90U};
    failed = failed || localmotion_register_object(runtime, &object) !=
            LOCALMOTION_STATUS_OK || localmotion_test_admit_task(
            runtime, &allocator_task
        ) != LOCALMOTION_STATUS_OK || localmotion_test_before_task(
            runtime, allocator_task.task_id, compute, NULL, 0U
        ) != LOCALMOTION_STATUS_OK ||
        localmotion_memory_pool_allocate(runtime, 0U, 64U, 1U, compute, &first) !=
            LOCALMOTION_STATUS_OK ||
        localmotion_memory_pool_allocate(runtime, 0U, 64U, 1U, compute, &second) !=
            LOCALMOTION_STATUS_OK ||
        localmotion_memory_pool_free(runtime, 0U, first.allocation_id, compute) !=
            LOCALMOTION_STATUS_OK ||
        localmotion_memory_pool_free(runtime, 0U, second.allocation_id, compute) !=
            LOCALMOTION_STATUS_OK ||
        localmotion_test_after_task(
            runtime, allocator_task.task_id, compute
        ) != LOCALMOTION_STATUS_OK;
    const LocalMotionRuntimeAction fetch = {
        .object_id = object.object_id,
        .kind = LOCALMOTION_RUNTIME_FETCH,
    };
    failed = failed || localmotion_test_submit_actions(
            runtime, 91U, compute, &fetch, 1U
        ) != LOCALMOTION_STATUS_OK ||
        localmotion_runtime_wait_idle(runtime) != LOCALMOTION_STATUS_OK;
    LocalMotionObjectSnapshot snapshot = {0};
    failed = failed || localmotion_object_snapshot(
            runtime, object.object_id, &snapshot
        ) != LOCALMOTION_STATUS_OK ||
        snapshot.residency != LOCALMOTION_OBJECT_EXECUTION_READY ||
        snapshot.execution_pointer == NULL;
    if (failed) {
        fprintf(stderr, "causal reservation did not await completed retirements\n");
    }
    destroy_runtime(&mock, runtime, compute);
    return failed ? -1 : 0;
}

/*
 * A full event record stops recording; it does not stop the runtime. Events
 * describe what happened, so running out of room to describe an allocation
 * says nothing about whether it succeeded. Latching a failure here used to
 * make every later allocation in the process fail, reported with the operands
 * of whichever allocation took the last slot.
 */
static int overflow_stops_recording_not_the_runtime(void) {
    LocalMotionBackend mock = {0};
    LocalMotionRuntime *runtime = NULL;
    LocalMotionBackendStream compute = 0U;
    if (create_runtime(&mock, &runtime, &compute) != 0) {
        return -1;
    }
    LocalMotionAllocation allocation = {0};
    LocalMotionAllocation second = {0};
    /* One slot: the allocation fills it and the free overflows. */
    if (localmotion_allocation_telemetry_start(runtime, 1U) !=
            LOCALMOTION_STATUS_OK ||
        localmotion_memory_pool_allocate(runtime, 0U, 8U, 1U, compute, &allocation) !=
            LOCALMOTION_STATUS_OK ||
        localmotion_memory_pool_free(runtime, 0U, allocation.allocation_id, compute) !=
            LOCALMOTION_STATUS_OK) {
        destroy_runtime(&mock, runtime, compute);
        return -1;
    }
    LocalMotionRuntimeFailure failure = {0};
    LocalMotionTestStatistics statistics = {0};
    const int failed =
        /* The overflow is reported ... */
        localmotion_test_statistics(runtime, &statistics) !=
            LOCALMOTION_STATUS_OK ||
        statistics.runtime.allocation_event_overflow != 1U ||
        /* ... and nothing was latched ... */
        localmotion_runtime_failure(runtime, &failure) !=
            LOCALMOTION_STATUS_OK ||
        failure.status != LOCALMOTION_STATUS_OK ||
        /* ... so the runtime still serves allocations. */
        localmotion_memory_pool_allocate(runtime, 0U, 8U, 1U, compute, &second) !=
            LOCALMOTION_STATUS_OK;
    destroy_runtime(&mock, runtime, compute);
    return failed ? -1 : 0;
}

/* Take more markers than the sealed reserve holds, and give them back. */
static int markers_outlast_the_sealed_reserve(
    LocalMotionRuntime *runtime, LocalMotionBackendStream stream
) {
    enum { MARKERS = 300 };
    LocalMotionTimingMarker *taken[MARKERS] = {0};
    int ok = 1;
    for (int index = 0; index < MARKERS; ++index) {
        if (localmotion_timing_marker_create(runtime, &taken[index]) !=
                LOCALMOTION_STATUS_OK ||
            localmotion_timing_marker_record(taken[index], stream) !=
                LOCALMOTION_STATUS_OK) {
            fprintf(stderr, "marker %d was refused after the pool sealed\n", index);
            ok = 0;
            break;
        }
    }
    for (int index = 0; index < MARKERS; ++index) {
        localmotion_timing_marker_release(taken[index]);
    }
    return ok;
}

static int bounded_runtime_trace_is_opt_in(void) {
    LocalMotionBackend mock = {0};
    LocalMotionRuntime *runtime = NULL;
    LocalMotionBackendStream compute = 0U;
    const LocalMotionMockBackendConfig mock_config = {0};
    if (localmotion_mock_backend_create(&mock_config, &mock) != 0) {
        return -1;
    }
    if (localmotion_test_create_runtime(&mock, 256U, 128U, 1U, 1000U, &runtime
        ) !=
            LOCALMOTION_STATUS_OK ||
        mock.create_stream(mock.state, &compute) != 0) {
        destroy_runtime(&mock, runtime, compute);
        return -1;
    }
    const LocalMotionTraceConfig trace_config = {
        .abi_version = LOCALMOTION_ABI_VERSION,
        .event_capacity = 64U,
        .allocation_event_capacity = 64U,
    };
    LocalMotionTraceSummary summary = {0};
    const LocalMotionObjectDescription object = {
        .object_id = 50U,
        .size_bytes = 32U,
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
        .task_id = 101U,
        .input_object_ids = &input,
        .input_count = 1U,
        .actions = &release,
        .action_count = 1U,
    };
    /* Transfer intervals are measured from a caller-held marker on the
     * compute stream, the way the frontend's step origin is. */
    LocalMotionTimingMarker *origin = NULL;
    int failed = localmotion_trace_prepare(runtime, &trace_config) !=
            LOCALMOTION_STATUS_OK ||
        localmotion_trace_read(
            runtime, &summary, NULL, 0U, NULL, 0U
        ) != LOCALMOTION_STATUS_OK ||
        summary.event_count != 0U || summary.active != 0U ||
        localmotion_register_object(runtime, &object) !=
            LOCALMOTION_STATUS_OK ||
        localmotion_timing_marker_create(runtime, &origin) !=
            LOCALMOTION_STATUS_OK ||
        localmotion_timing_marker_record(origin, compute) !=
            LOCALMOTION_STATUS_OK ||
        /* Preparing the trace sealed the timing pool around a reserve for the
         * lanes. A caller's markers must not be refused once that reserve is
         * spent, and must not spend it: taking one grows the pool instead. */
        !markers_outlast_the_sealed_reserve(runtime, compute) ||
        localmotion_trace_begin(runtime, 7U, origin) != LOCALMOTION_STATUS_OK ||
        localmotion_test_submit_actions(
            runtime, 100U, compute, &fetch, 1U
        ) != LOCALMOTION_STATUS_OK ||
        localmotion_runtime_wait_idle(runtime) != LOCALMOTION_STATUS_OK;
    LocalMotionObjectBinding binding = {0};
    failed = failed || localmotion_test_admit_task(runtime, &consumer) !=
            LOCALMOTION_STATUS_OK || localmotion_test_before_task(
            runtime, consumer.task_id, compute, &binding, 1U
        ) != LOCALMOTION_STATUS_OK || localmotion_test_after_task(
            runtime, consumer.task_id, compute
        ) != LOCALMOTION_STATUS_OK ||
        localmotion_runtime_wait_idle(runtime) != LOCALMOTION_STATUS_OK ||
        localmotion_trace_end(runtime) != LOCALMOTION_STATUS_OK ||
        localmotion_trace_read(
            runtime, &summary, NULL, 0U, NULL, 0U
        ) != LOCALMOTION_STATUS_OK ||
        summary.abi_version != LOCALMOTION_ABI_VERSION ||
        summary.step_id != 7U || summary.active != 0U ||
        summary.event_count < 9U || summary.allocation_event_count == 0U ||
        summary.event_overflow != 0U ||
        summary.allocation_event_overflow != 0U;
    LocalMotionTraceEvent events[64] = {{0}};
    LocalMotionAllocationEvent allocations[64] = {{0}};
    failed = failed || localmotion_trace_read(
            runtime,
            &summary,
            events,
            64U,
            allocations,
            64U
        ) != LOCALMOTION_STATUS_OK;
    int saw_queued = 0;
    int saw_reserved = 0;
    int saw_dispatched = 0;
    int saw_completed = 0;
    int saw_before = 0;
    int saw_after = 0;
    for (uint64_t index = 0U; !failed && index < summary.event_count; ++index) {
        failed = events[index].sequence != index ||
            events[index].step_id != 7U || events[index].timestamp_ns == 0U;
        saw_queued |= events[index].kind == LOCALMOTION_TRACE_ACTION_QUEUED;
        saw_reserved |=
            events[index].kind == LOCALMOTION_TRACE_DESTINATION_RESERVED;
        saw_dispatched |=
            events[index].kind == LOCALMOTION_TRACE_TRANSFER_DISPATCHED;
        saw_completed |=
            events[index].kind == LOCALMOTION_TRACE_TRANSFER_COMPLETED;
        saw_before |= events[index].kind == LOCALMOTION_TRACE_BEFORE_TASK;
        saw_after |= events[index].kind == LOCALMOTION_TRACE_AFTER_TASK;
        /* Only a completed transfer carries lane instants, and they must be
         * measured ones: the trace was begun with an origin.
         *
         * `issued` is asserted present but never ordered against `started`.
         * On this lane they come from two clocks -- `issued` is a host instant
         * converted through the trace's anchor, `started` comes off a timing
         * event on the stream -- and an ordering between two clocks is the
         * kind of assertion that fails once a month for no reason. The
         * ordering that is checked is `finished` against `started`, which are
         * both off the stream. */
        if (events[index].kind == LOCALMOTION_TRACE_TRANSFER_COMPLETED) {
            failed = failed ||
                events[index].lane_issued_at_ns ==
                    LOCALMOTION_TRACE_NO_STREAM_TIME ||
                events[index].lane_started_at_ns ==
                    LOCALMOTION_TRACE_NO_STREAM_TIME ||
                events[index].lane_finished_at_ns <
                    events[index].lane_started_at_ns;
        } else {
            failed = failed ||
                events[index].lane_issued_at_ns !=
                    LOCALMOTION_TRACE_NO_STREAM_TIME ||
                events[index].lane_started_at_ns !=
                    LOCALMOTION_TRACE_NO_STREAM_TIME ||
                events[index].lane_finished_at_ns !=
                    LOCALMOTION_TRACE_NO_STREAM_TIME;
        }
    }
    /* The anchor a lane off the device clock converts through. The trace was
       begun with an origin, so it is published. */
    failed = failed || summary.origin_host_ns == 0U;
    failed = failed || events[0].kind != LOCALMOTION_TRACE_SESSION_BEGIN ||
        events[summary.event_count - 1U].kind != LOCALMOTION_TRACE_SESSION_END ||
        !saw_queued || !saw_reserved || !saw_dispatched || !saw_completed ||
        !saw_before || !saw_after ||
        localmotion_unregister_object(runtime, object.object_id) !=
            LOCALMOTION_STATUS_OK;
    localmotion_timing_marker_release(origin);
    if (failed) {
        fprintf(
            stderr,
            "runtime trace events=%llu allocations=%llu overflow=%u/%u\n",
            (unsigned long long)summary.event_count,
            (unsigned long long)summary.allocation_event_count,
            (unsigned int)summary.event_overflow,
            (unsigned int)summary.allocation_event_overflow
        );
    }
    destroy_runtime(&mock, runtime, compute);
    return failed ? -1 : 0;
}


/* Hold completion polling until the entire burst has been dispatched. This
 * makes outstanding timing records deterministic without a clock-based sleep. */
static _Atomic uint64_t burst_completion_threshold;
static int (*burst_query_event)(void *, LocalMotionBackendEvent, int *);
static void (*burst_statistics)(void *, LocalMotionBackendStatistics *);

static int query_after_burst(
    void *state, LocalMotionBackendEvent event, int *complete
) {
    LocalMotionBackendStatistics statistics = {0};
    burst_statistics(state, &statistics);
    if (statistics.copies_host_to_device < atomic_load(&burst_completion_threshold)) {
        *complete = 0;
        return 0;
    }
    return burst_query_event(state, event, complete);
}

static int transfer_timing_survives_burst(uint32_t count, uint32_t timed_count) {
    enum { BYTES = 16, EVENTS = 16384 };
    LocalMotionBackend mock = {0};
    LocalMotionRuntime *runtime = NULL;
    LocalMotionBackendStream compute = 0U;
    LocalMotionTimingMarker *origin = NULL;
    const LocalMotionMockBackendConfig mock_config = {0};
    if (localmotion_mock_backend_create(&mock_config, &mock) != 0) {
        return -1;
    }
    burst_query_event = mock.query_event;
    burst_statistics = mock.statistics;
    atomic_store(&burst_completion_threshold, 0U);
    mock.query_event = query_after_burst;
    if (localmotion_test_create_runtime(
            &mock, count * BYTES, count * BYTES, 1U, 1000U, &runtime
        ) != LOCALMOTION_STATUS_OK ||
        mock.create_stream(mock.state, &compute) != 0) {
        destroy_runtime(&mock, runtime, compute);
        return -1;
    }
    LocalMotionRuntimeAction *actions = calloc(count, sizeof(*actions));
    LocalMotionTraceEvent *events = calloc(EVENTS, sizeof(*events));
    const LocalMotionTraceConfig config = {
        .abi_version = LOCALMOTION_ABI_VERSION,
        .event_capacity = EVENTS,
        .allocation_event_capacity = EVENTS,
    };
    int failed = actions == NULL || events == NULL;
    for (uint32_t index = 0; !failed && index < count; ++index) {
        const LocalMotionObjectDescription object = {
            .object_id = index + 1U,
            .size_bytes = BYTES,
            .initial_pool_id = 1U,
            .initially_resident = 1U,
        };
        actions[index] = (LocalMotionRuntimeAction){
            .object_id = object.object_id,
            .kind = LOCALMOTION_RUNTIME_FETCH,
        };
        failed = localmotion_register_object(runtime, &object) != LOCALMOTION_STATUS_OK;
    }
    failed = failed ||
        localmotion_trace_prepare(runtime, &config) != LOCALMOTION_STATUS_OK ||
        localmotion_timing_marker_create(runtime, &origin) != LOCALMOTION_STATUS_OK ||
        localmotion_timing_marker_record(origin, compute) != LOCALMOTION_STATUS_OK ||
        localmotion_trace_begin(runtime, 8U, origin) != LOCALMOTION_STATUS_OK;
    atomic_store(&burst_completion_threshold, count);
    failed = failed || localmotion_test_submit_actions(
        runtime, 200U, compute, actions, count
    ) != LOCALMOTION_STATUS_OK;
    if (failed) {
        atomic_store(&burst_completion_threshold, 0U);
    }
    LocalMotionTraceSummary summary = {0};
    failed = failed ||
        localmotion_runtime_wait_idle(runtime) != LOCALMOTION_STATUS_OK ||
        localmotion_trace_end(runtime) != LOCALMOTION_STATUS_OK ||
        localmotion_trace_read(runtime, &summary, events, EVENTS, NULL, 0U) !=
            LOCALMOTION_STATUS_OK ||
        summary.event_overflow || summary.allocation_event_overflow;
    uint32_t completed = 0U, timed = 0U;
    for (uint64_t index = 0U; !failed && index < summary.event_count; ++index) {
        const LocalMotionTraceEvent *event = &events[index];
        if (event->kind != LOCALMOTION_TRACE_TRANSFER_COMPLETED) {
            continue;
        }
        ++completed;
        if (event->lane_started_at_ns == LOCALMOTION_TRACE_NO_STREAM_TIME) {
            failed = event->lane_finished_at_ns != LOCALMOTION_TRACE_NO_STREAM_TIME;
        } else {
            ++timed;
            failed = event->lane_issued_at_ns == LOCALMOTION_TRACE_NO_STREAM_TIME ||
                event->lane_finished_at_ns == LOCALMOTION_TRACE_NO_STREAM_TIME ||
                event->lane_finished_at_ns < event->lane_started_at_ns ||
                event->object_id > timed_count;
        }
    }
    fprintf(stderr, "transfer burst: completed=%u/%u timed=%u/%u\n",
        completed, count, timed, timed_count);
    failed = failed || completed != count || timed != timed_count;
    atomic_store(&burst_completion_threshold, 0U);
    localmotion_timing_marker_release(origin);
    free(actions);
    free(events);
    destroy_runtime(&mock, runtime, compute);
    return failed ? -1 : 0;
}

static void transfer_context_noop(void *context) { (void)context; }

/* A transfer that does more on its lane than copy. */
static int copy_then_more(
    void *context, const LocalMotionBackend *backend,
    LocalMotionBackendStream stream, uint8_t fetch,
    void *destination, const void *source,
    LocalMotionTransferCopy copy, void *copy_context
) {
    (void)context; (void)backend; (void)stream; (void)fetch;
    return copy(copy_context, destination, source, 16U);
}

/* Such a transfer is timed as a whole by its completion, and its copy alone
 * by a record of its own just before; a plain copy has only its completion. */
static int transformed_transfer_records_its_copy(void) {
    enum { BYTES = 16, EVENTS = 64 };
    LocalMotionBackend mock = {0};
    LocalMotionRuntime *runtime = NULL;
    LocalMotionBackendStream compute = 0U;
    LocalMotionTimingMarker *origin = NULL;
    const LocalMotionMockBackendConfig mock_config = {0};
    if (localmotion_mock_backend_create(&mock_config, &mock) != 0) {
        return -1;
    }
    if (localmotion_test_create_runtime(
            &mock, 2U * BYTES, 2U * BYTES, 1U, 1000U, &runtime
        ) != LOCALMOTION_STATUS_OK ||
        mock.create_stream(mock.state, &compute) != 0) {
        destroy_runtime(&mock, runtime, compute);
        return -1;
    }
    const LocalMotionObjectTransfer transfer = {
        .spill_size_bytes = BYTES, .collective_directions = 1U,
        .context = NULL, .retain = transfer_context_noop,
        .release = transfer_context_noop, .enqueue = copy_then_more,
    };
    const LocalMotionObjectDescription objects[2] = {
        {.object_id = 1U, .size_bytes = BYTES, .initial_pool_id = 1U,
         .retain_spill_copy = 1U, .initially_resident = 1U, .transfer = &transfer},
        {.object_id = 2U, .size_bytes = BYTES, .initial_pool_id = 1U,
         .initially_resident = 1U},
    };
    const LocalMotionRuntimeAction actions[2] = {
        {.object_id = 1U, .kind = LOCALMOTION_RUNTIME_FETCH},
        {.object_id = 2U, .kind = LOCALMOTION_RUNTIME_FETCH},
    };
    LocalMotionTraceEvent events[EVENTS] = {0};
    const LocalMotionTraceConfig config = {
        .abi_version = LOCALMOTION_ABI_VERSION,
        .event_capacity = EVENTS,
        .allocation_event_capacity = EVENTS,
    };
    LocalMotionTraceSummary summary = {0};
    int failed =
        localmotion_register_object(runtime, &objects[0]) != LOCALMOTION_STATUS_OK ||
        localmotion_register_object(runtime, &objects[1]) != LOCALMOTION_STATUS_OK ||
        localmotion_trace_prepare(runtime, &config) != LOCALMOTION_STATUS_OK ||
        localmotion_timing_marker_create(runtime, &origin) != LOCALMOTION_STATUS_OK ||
        localmotion_timing_marker_record(origin, compute) != LOCALMOTION_STATUS_OK ||
        localmotion_trace_begin(runtime, 9U, origin) != LOCALMOTION_STATUS_OK ||
        localmotion_test_submit_actions(runtime, 300U, compute, actions, 2U) !=
            LOCALMOTION_STATUS_OK ||
        localmotion_runtime_wait_idle(runtime) != LOCALMOTION_STATUS_OK ||
        localmotion_trace_end(runtime) != LOCALMOTION_STATUS_OK ||
        localmotion_trace_read(runtime, &summary, events, EVENTS, NULL, 0U) !=
            LOCALMOTION_STATUS_OK ||
        summary.event_overflow;
    uint32_t copied = 0U, completed = 0U;
    for (uint64_t index = 0U; !failed && index < summary.event_count; ++index) {
        const LocalMotionTraceEvent *event = &events[index];
        if (event->kind == LOCALMOTION_TRACE_TRANSFER_COMPLETED) {
            ++completed;
            continue;
        }
        if (event->kind != LOCALMOTION_TRACE_TRANSFER_COPIED) {
            continue;
        }
        ++copied;
        /* Appended by the worker just before the completion it belongs to. */
        const LocalMotionTraceEvent *whole = &events[index + 1U];
        failed = index + 1U >= summary.event_count ||
            whole->kind != LOCALMOTION_TRACE_TRANSFER_COMPLETED ||
            event->object_id != 1U || whole->object_id != 1U ||
            event->task_id != whole->task_id ||
            event->bytes != BYTES ||
            event->detail_0 != 0U /* the fetch direction */ ||
            event->lane_issued_at_ns == LOCALMOTION_TRACE_NO_STREAM_TIME ||
            event->lane_started_at_ns == LOCALMOTION_TRACE_NO_STREAM_TIME ||
            event->lane_finished_at_ns < event->lane_started_at_ns ||
            /* The copy lies inside the transfer it is part of. */
            whole->lane_started_at_ns == LOCALMOTION_TRACE_NO_STREAM_TIME ||
            whole->lane_started_at_ns > event->lane_started_at_ns ||
            whole->lane_finished_at_ns < event->lane_finished_at_ns;
    }
    fprintf(stderr, "transformed transfer: copied=%u completed=%u\n",
        copied, completed);
    failed = failed || copied != 1U || completed != 2U;
    localmotion_timing_marker_release(origin);
    destroy_runtime(&mock, runtime, compute);
    return failed ? -1 : 0;
}

int main(void) {
#define REQUIRE_TELEMETRY_CANARY(call)                                      \
    do {                                                                    \
        fprintf(stderr, "runtime telemetry canary starting: %s\n", #call);  \
        if ((call) != 0) {                                                  \
            fprintf(stderr, "runtime telemetry canary failed: %s\n", #call); \
            return EXIT_FAILURE;                                            \
        }                                                                   \
    } while (0)
    REQUIRE_TELEMETRY_CANARY(ordered_task_capture());
    REQUIRE_TELEMETRY_CANARY(same_stream_retirement_is_task_batched());
    REQUIRE_TELEMETRY_CANARY(queued_transfers_survive_retirement_only_task());
    REQUIRE_TELEMETRY_CANARY(all_completed_retirements_precede_action_admission());
    REQUIRE_TELEMETRY_CANARY(bounded_runtime_trace_is_opt_in());
    REQUIRE_TELEMETRY_CANARY(transfer_timing_survives_burst(1024U, 1024U));
    REQUIRE_TELEMETRY_CANARY(transfer_timing_survives_burst(1100U, 1024U));
    REQUIRE_TELEMETRY_CANARY(transformed_transfer_records_its_copy());
    REQUIRE_TELEMETRY_CANARY(overflow_stops_recording_not_the_runtime());
    return EXIT_SUCCESS;
}
