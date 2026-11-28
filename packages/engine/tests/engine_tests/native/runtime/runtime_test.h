#ifndef LOCALMOTION_RUNTIME_TEST_H
#define LOCALMOTION_RUNTIME_TEST_H

#include <stdint.h>
#include <localmotion/backend_mock.h>
#include <localmotion/runtime.h>

enum {
    LOCALMOTION_TEST_MAX_RUNTIMES = 16,
    LOCALMOTION_TEST_MAX_TASKS = 512,
};

typedef struct LocalMotionTestTask {
    uint64_t task_id;
    const LocalMotionTaskHandle *handle;
} LocalMotionTestTask;

typedef struct LocalMotionTestRuntime {
    LocalMotionRuntime *runtime;
    LocalMotionPlan *plan;
    LocalMotionTestTask tasks[LOCALMOTION_TEST_MAX_TASKS];
    uint32_t task_count;
} LocalMotionTestRuntime;

static LocalMotionTestRuntime
    localmotion_test_runtimes[LOCALMOTION_TEST_MAX_RUNTIMES];

/*
 * The runtime's numbers together with the two pools a default topology gives
 * roles to. A pool's own statistics are read per pool, so a test that wants both
 * asks once here rather than repeating the pool ids at every call site.
 */
typedef struct LocalMotionTestStatistics {
    LocalMotionRuntimeStatistics runtime;
    LocalMotionMemoryPoolStatistics execution;
    LocalMotionMemoryPoolStatistics spill;
} LocalMotionTestStatistics;

static inline LocalMotionStatus localmotion_test_statistics(
    LocalMotionRuntime *runtime,
    LocalMotionTestStatistics *out
) {
    LocalMotionStatus status =
        localmotion_runtime_statistics(runtime, &out->runtime);
    if (status == LOCALMOTION_STATUS_OK) {
        status = localmotion_memory_pool_statistics(runtime, 0U, &out->execution);
    }
    if (status == LOCALMOTION_STATUS_OK && out->runtime.pool_count > 1U) {
        status = localmotion_memory_pool_statistics(runtime, 1U, &out->spill);
    }
    return status;
}

/*
 * An id no other plan on this runtime will be given. Minted rather than written
 * in, because plan creation refuses an id it did not issue.
 */
static inline uint64_t localmotion_test_plan_id(LocalMotionRuntime *runtime) {
    uint64_t plan_id = 0U;
    return localmotion_runtime_next_plan_id(runtime, &plan_id) ==
            LOCALMOTION_STATUS_OK
        ? plan_id
        : 0U;
}

/*
 * Create a plan, taking a fresh id for it. A test cares that ids differ, not
 * what they are, so the mint belongs with the creation: two calls with one
 * description yield two plans rather than a refusal.
 */
static inline LocalMotionStatus localmotion_test_plan_create(
    LocalMotionRuntime *runtime,
    const LocalMotionPlanDescription *roles,
    LocalMotionPlan **plan
) {
    LocalMotionPlanDescription description = *roles;
    const LocalMotionStatus status =
        localmotion_runtime_next_plan_id(runtime, &description.plan_id);
    return status != LOCALMOTION_STATUS_OK
        ? status
        : localmotion_plan_create(runtime, &description, plan);
}

static inline LocalMotionTestRuntime *localmotion_test_runtime_record(
    LocalMotionRuntime *runtime,
    int create
) {
    LocalMotionTestRuntime *empty = NULL;
    for (uint32_t index = 0U; index < LOCALMOTION_TEST_MAX_RUNTIMES; ++index) {
        LocalMotionTestRuntime *record = &localmotion_test_runtimes[index];
        if (record->runtime == runtime) {
            return record;
        }
        if (empty == NULL && record->runtime == NULL) {
            empty = record;
        }
    }
    if (!create || empty == NULL || runtime == NULL) {
        return NULL;
    }
    LocalMotionPlan *plan = NULL;
    const LocalMotionPlanDescription description = {
        .execution_pool_id = 0U,
        .spill_pool_id = 1U,
        .fetch_route_id = 0U,
        .evict_route_id = 1U,
    };
    if (localmotion_test_plan_create(runtime, &description, &plan) !=
            LOCALMOTION_STATUS_OK) {
        return NULL;
    }
    empty->runtime = runtime;
    empty->plan = plan;
    empty->task_count = 0U;
    return empty;
}

static inline LocalMotionStatus localmotion_test_bind_object(
    LocalMotionTestRuntime *record,
    uint64_t object_id
) {
    LocalMotionObjectHandle *object = NULL;
    LocalMotionStatus status = localmotion_object_handle_acquire(
        record->runtime, object_id, &object
    );
    if (status == LOCALMOTION_STATUS_OK) {
        status = localmotion_plan_bind_object(
            record->plan, object_id, object, LOCALMOTION_OBJECT_CAUSAL
        );
    }
    const LocalMotionStatus release_status =
        localmotion_object_handle_release(object);
    return status == LOCALMOTION_STATUS_OK ? release_status : status;
}

static inline LocalMotionStatus localmotion_test_publish_initial(
    LocalMotionRuntime *runtime,
    uint64_t object_id,
    const void *pointer,
    LocalMotionObjectBinding *binding
) {
    LocalMotionTestRuntime *record = localmotion_test_runtime_record(runtime, 1);
    if (record == NULL || pointer == NULL) {
        return LOCALMOTION_STATUS_INVALID_ARGUMENT;
    }
    LocalMotionStatus status = localmotion_test_bind_object(
        record, object_id
    );
    LocalMotionObjectBinding ignored = {0};
    return status == LOCALMOTION_STATUS_OK
        ? localmotion_plan_publish_initial_allocation(
              record->plan,
              object_id,
              pointer,
              binding == NULL ? &ignored : binding
          )
        : status;
}

static inline LocalMotionStatus
localmotion_test_transfer_object_to_caller(
    LocalMotionRuntime *runtime,
    uint64_t object_id,
    LocalMotionBackendStream stream,
    LocalMotionAllocation *allocation
) {
    LocalMotionTestRuntime *record = localmotion_test_runtime_record(runtime, 1);
    if (record == NULL || allocation == NULL) {
        return LOCALMOTION_STATUS_INVALID_ARGUMENT;
    }
    LocalMotionStatus status = localmotion_test_bind_object(
        record, object_id
    );
    const LocalMotionObjectAcquisitionHandle *handle = NULL;
    if (status == LOCALMOTION_STATUS_OK) {
        status = localmotion_plan_admit_object_acquisition(
            record->plan, &object_id, 1U, &handle
        );
    }
    LocalMotionObjectBinding binding = {0};
    if (status == LOCALMOTION_STATUS_OK) {
        status = localmotion_acquire_objects_handle(
            runtime, handle, stream, &binding, 1U
        );
    }
    return status == LOCALMOTION_STATUS_OK
        ? localmotion_transfer_acquired_object_to_caller(
              runtime,
              handle,
              0U,
              stream,
              binding.pointer,
              binding.generation,
              binding.allocation_id,
              allocation
          )
        : status;
}

static inline LocalMotionStatus localmotion_test_bind_task_objects(
    LocalMotionTestRuntime *record,
    const LocalMotionTaskDescription *description
) {
    for (uint32_t index = 0U; index < description->input_count; ++index) {
        const LocalMotionStatus status = localmotion_test_bind_object(
            record, description->input_object_ids[index]
        );
        if (status != LOCALMOTION_STATUS_OK) {
            return status;
        }
    }
    for (uint32_t index = 0U; index < description->update_count; ++index) {
        const LocalMotionStatus status = localmotion_test_bind_object(
            record, description->updates[index].object_id
        );
        if (status != LOCALMOTION_STATUS_OK) {
            return status;
        }
    }
    for (uint32_t index = 0U; index < description->publication_count; ++index) {
        const LocalMotionStatus status = localmotion_test_bind_object(
            record, description->publications[index].object_id
        );
        if (status != LOCALMOTION_STATUS_OK) {
            return status;
        }
    }
    for (uint32_t index = 0U; index < description->action_count; ++index) {
        const LocalMotionStatus status = localmotion_test_bind_object(
            record, description->actions[index].object_id
        );
        if (status != LOCALMOTION_STATUS_OK) {
            return status;
        }
    }
    return LOCALMOTION_STATUS_OK;
}

static inline LocalMotionStatus localmotion_test_admit_task(
    LocalMotionRuntime *runtime,
    const LocalMotionTaskDescription *description
) {
    LocalMotionTestRuntime *record = localmotion_test_runtime_record(runtime, 1);
    if (record == NULL || description == NULL ||
        record->task_count == LOCALMOTION_TEST_MAX_TASKS) {
        return LOCALMOTION_STATUS_INVALID_ARGUMENT;
    }
    LocalMotionStatus status = localmotion_test_bind_task_objects(
        record, description
    );
    if (status != LOCALMOTION_STATUS_OK) {
        return status;
    }
    const LocalMotionTaskHandle *handle = NULL;
    status = localmotion_plan_admit_task(record->plan, description, &handle);
    if (status != LOCALMOTION_STATUS_OK) {
        return status;
    }
    for (uint32_t index = 0U; index < record->task_count; ++index) {
        if (record->tasks[index].task_id == description->task_id) {
            record->tasks[index].handle = handle;
            return LOCALMOTION_STATUS_OK;
        }
    }
    record->tasks[record->task_count++] = (LocalMotionTestTask){
        .task_id = description->task_id,
        .handle = handle,
    };
    return LOCALMOTION_STATUS_OK;
}

static inline const LocalMotionTaskHandle *localmotion_test_task_handle(
    LocalMotionRuntime *runtime,
    uint64_t task_id
) {
    const LocalMotionTestRuntime *record =
        localmotion_test_runtime_record(runtime, 0);
    if (record == NULL) {
        return NULL;
    }
    for (uint32_t index = 0U; index < record->task_count; ++index) {
        if (record->tasks[index].task_id == task_id) {
            return record->tasks[index].handle;
        }
    }
    return NULL;
}

static inline LocalMotionStatus localmotion_test_before_task(
    LocalMotionRuntime *runtime,
    uint64_t task_id,
    LocalMotionBackendStream stream,
    LocalMotionObjectBinding *bindings,
    uint32_t binding_capacity
) {
    const LocalMotionTaskHandle *handle = localmotion_test_task_handle(
        runtime, task_id
    );
    if (handle == NULL) {
        return LOCALMOTION_STATUS_INVALID_STATE;
    }
    const LocalMotionObjectBinding *borrowed = NULL;
    uint32_t count = 0U;
    LocalMotionStatus status = localmotion_before_task_handle(
        runtime, handle, stream, &borrowed, &count
    );
    if (status != LOCALMOTION_STATUS_OK) {
        return status;
    }
    if (count > binding_capacity) {
        (void)localmotion_abort_task_handle(runtime, handle);
        return LOCALMOTION_STATUS_INVALID_ARGUMENT;
    }
    if (count != 0U) {
        if (bindings == NULL || borrowed == NULL) {
            (void)localmotion_abort_task_handle(runtime, handle);
            return LOCALMOTION_STATUS_INVALID_ARGUMENT;
        }
        for (uint32_t index = 0U; index < count; ++index) {
            bindings[index] = borrowed[index];
        }
    }
    return LOCALMOTION_STATUS_OK;
}

static inline LocalMotionStatus localmotion_test_after_task(
    LocalMotionRuntime *runtime,
    uint64_t task_id,
    LocalMotionBackendStream stream
) {
    const LocalMotionTaskHandle *handle = localmotion_test_task_handle(
        runtime, task_id
    );
    return handle == NULL
        ? LOCALMOTION_STATUS_INVALID_STATE
        : localmotion_after_task_handle(runtime, handle, stream);
}

/* Transfers and releases alone: a task with no kernel between its two
   boundaries. `localmotion_test_run_actions` crosses both. */
static inline LocalMotionStatus localmotion_test_admit_actions(
    LocalMotionPlan *plan,
    uint64_t task_id,
    const LocalMotionRuntimeAction *actions,
    uint32_t action_count,
    const LocalMotionTaskHandle **handle
) {
    const LocalMotionTaskDescription description = {
        .task_id = task_id,
        .actions = actions,
        .action_count = action_count,
    };
    return localmotion_plan_admit_task(plan, &description, handle);
}

static inline LocalMotionStatus localmotion_test_run_actions(
    LocalMotionRuntime *runtime,
    const LocalMotionTaskHandle *handle,
    LocalMotionBackendStream stream
) {
    const LocalMotionObjectBinding *bindings = NULL;
    uint32_t binding_count = 0U;
    const LocalMotionStatus status = localmotion_before_task_handle(
        runtime, handle, stream, &bindings, &binding_count
    );
    return status == LOCALMOTION_STATUS_OK
        ? localmotion_after_task_handle(runtime, handle, stream)
        : status;
}

static inline LocalMotionStatus localmotion_test_submit_actions(
    LocalMotionRuntime *runtime,
    uint64_t batch_id,
    LocalMotionBackendStream stream,
    const LocalMotionRuntimeAction *actions,
    uint32_t action_count
) {
    LocalMotionTestRuntime *record = localmotion_test_runtime_record(runtime, 1);
    if (record == NULL || (action_count != 0U && actions == NULL)) {
        return LOCALMOTION_STATUS_INVALID_ARGUMENT;
    }
    for (uint32_t index = 0U; index < action_count; ++index) {
        const LocalMotionStatus status = localmotion_test_bind_object(
            record, actions[index].object_id
        );
        if (status != LOCALMOTION_STATUS_OK) {
            return status;
        }
    }
    const LocalMotionTaskHandle *handle = NULL;
    const LocalMotionStatus status = localmotion_test_admit_actions(
        record->plan, batch_id, actions, action_count, &handle
    );
    return status == LOCALMOTION_STATUS_OK
        ? localmotion_test_run_actions(runtime, handle, stream)
        : status;
}

static inline LocalMotionStatus localmotion_test_admit_fixed_layout(
    LocalMotionRuntime *runtime,
    const LocalMotionFixedLayoutDescription *description
) {
    LocalMotionTestRuntime *record = localmotion_test_runtime_record(runtime, 1);
    return record == NULL
        ? LOCALMOTION_STATUS_INVALID_STATE
        : localmotion_plan_admit_fixed_layout(record->plan, description);
}

static inline LocalMotionStatus localmotion_test_seal_fixed_layout(
    LocalMotionRuntime *runtime
) {
    LocalMotionTestRuntime *record = localmotion_test_runtime_record(runtime, 0);
    return record == NULL
        ? LOCALMOTION_STATUS_INVALID_STATE
        : localmotion_plan_seal_fixed_layout(record->plan);
}

static inline LocalMotionStatus localmotion_test_require_empty_layout(
    LocalMotionRuntime *runtime
) {
    LocalMotionTestRuntime *record = localmotion_test_runtime_record(runtime, 0);
    return record == NULL
        ? LOCALMOTION_STATUS_INVALID_STATE
        : localmotion_plan_require_empty_layout(record->plan);
}

static inline LocalMotionStatus localmotion_test_clear_plan(
    LocalMotionRuntime *runtime
) {
    LocalMotionTestRuntime *record = localmotion_test_runtime_record(runtime, 0);
    const LocalMotionStatus status = record == NULL
        ? LOCALMOTION_STATUS_INVALID_STATE
        : localmotion_plan_clear_tasks(record->plan);
    if (status == LOCALMOTION_STATUS_OK && record != NULL) {
        record->task_count = 0U;
    }
    return status;
}

static inline void localmotion_test_destroy_runtime(LocalMotionRuntime *runtime) {
    LocalMotionTestRuntime *record = localmotion_test_runtime_record(runtime, 0);
    if (record != NULL) {
        record->runtime = NULL;
        record->plan = NULL;
        record->task_count = 0U;
    }
    localmotion_runtime_destroy(runtime);
}

static inline LocalMotionStatus localmotion_test_create_runtime(
    const LocalMotionBackend *backend,
    uint64_t execution_pool_bytes,
    uint64_t spill_pool_bytes,
    uint64_t minimum_alignment,
    uint64_t worker_poll_nanoseconds,
    LocalMotionRuntime **runtime
) {
    LocalMotionMockRuntimeTopology topology;
    localmotion_mock_runtime_topology(
        backend,
        execution_pool_bytes,
        spill_pool_bytes,
        minimum_alignment,
        worker_poll_nanoseconds,
        &topology
    );
    return localmotion_runtime_create(&topology.runtime, runtime);
}

#endif
