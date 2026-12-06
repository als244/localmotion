#include "../internal.h"

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef struct LocalMotionTaskScope {
    LocalMotionRuntime *runtime;
    LocalMotionMemoryPool *allocation_pool;
    /* The plan this scope belongs to. A task scope takes it from the task's
     * plan; an allocation scope is told it, because those run before the plan
     * they measurement for exists. */
    uint64_t plan_id;
    uint64_t task_id;
    const LocalMotionTaskRecord *task;
    uint64_t invocation;
    uint64_t operation_index;
    uint64_t allocation_sequence;
    uint64_t pending_invariant_ordinal;
    uint8_t pending_is_scratch;
    uint8_t pending_allocation;
    uint8_t *allocation_states;
    uint32_t allocation_state_count;
    uint64_t live_requested_bytes;
    uint64_t live_charged_bytes;
    uint64_t peak_requested_bytes;
    uint64_t peak_charged_bytes;
    uint64_t allocation_count;
    uint64_t free_count;
    uint64_t scratch_live_requested_bytes;
    uint64_t scratch_live_charged_bytes;
    uint64_t scratch_peak_charged_bytes;
    uint64_t scratch_allocation_count;
    LocalMotionMemoryLease *retirement_head;
    LocalMotionMemoryLease *retirement_tail;
} LocalMotionTaskScope;

enum {
    LOCALMOTION_TASK_ALLOCATION_UNSEEN = 0U,
    LOCALMOTION_TASK_ALLOCATION_MATCHED = 1U,
    LOCALMOTION_TASK_ALLOCATION_OMITTED = 2U,
    LOCALMOTION_TASK_ALLOCATION_OMIT_CANDIDATE = 3U,
    LOCALMOTION_TASK_ALLOCATION_FREED = 4U,
};

static _Thread_local LocalMotionTaskScope task_scope = {
    .runtime = NULL,
    .allocation_pool = NULL,
    .plan_id = 0U,
    .task_id = LOCALMOTION_RUNTIME_NO_ID,
    .task = NULL,
};

uint64_t localmotion_current_plan_id(LocalMotionRuntime *runtime) {
    /* Zero, not NO_ID: zero is what a lease made under no plan records, and a
     * thread outside any scope is exactly that case. */
    return task_scope.runtime == runtime ? task_scope.plan_id : 0U;
}

uint64_t localmotion_current_task_id(LocalMotionRuntime *runtime) {
    return task_scope.runtime == runtime
        ? task_scope.task_id
        : LOCALMOTION_RUNTIME_NO_ID;
}

uint64_t localmotion_current_task_allocation_ordinal(
    LocalMotionRuntime *runtime
) {
    return task_scope.runtime == runtime && task_scope.task != NULL
        ? task_scope.allocation_sequence
        : LOCALMOTION_RUNTIME_NO_ID;
}

uint64_t localmotion_current_task_invariant_allocation_ordinal(
    LocalMotionRuntime *runtime
) {
    return task_scope.runtime == runtime && task_scope.task != NULL &&
            task_scope.pending_allocation && !task_scope.pending_is_scratch
        ? task_scope.pending_invariant_ordinal
        : LOCALMOTION_RUNTIME_NO_ID;
}

int localmotion_current_task_allocation_is_scratch(
    LocalMotionRuntime *runtime
) {
    return task_scope.runtime == runtime && task_scope.task != NULL &&
        task_scope.pending_allocation && task_scope.pending_is_scratch;
}

uint64_t localmotion_current_task_invocation(LocalMotionRuntime *runtime) {
    return task_scope.runtime == runtime && task_scope.task != NULL
        ? task_scope.invocation
        : 0U;
}

LocalMotionPlan *localmotion_current_plan(LocalMotionRuntime *runtime) {
    return task_scope.runtime == runtime && task_scope.task != NULL
        ? task_scope.task->plan_owner
        : NULL;
}

LocalMotionMemoryPool *localmotion_current_allocation_pool(
    LocalMotionRuntime *runtime
) {
    return task_scope.runtime == runtime ? task_scope.allocation_pool : NULL;
}

int localmotion_track_task_retirement(
    LocalMotionRuntime *runtime,
    LocalMotionMemoryLease *lease
) {
    if (task_scope.runtime != runtime || lease == NULL) {
        return -1;
    }
    if (lease->task_retirement_linked) {
        return 0;
    }
    lease->task_retirement_next = NULL;
    lease->task_retirement_linked = 1U;
    if (task_scope.retirement_tail == NULL) {
        task_scope.retirement_head = lease;
    } else {
        task_scope.retirement_tail->task_retirement_next = lease;
    }
    task_scope.retirement_tail = lease;
    return 0;
}

LocalMotionMemoryLease *localmotion_current_task_retirements(
    LocalMotionRuntime *runtime
) {
    return task_scope.runtime == runtime
        ? task_scope.retirement_head : NULL;
}

int localmotion_enter_allocation_scope(
    LocalMotionRuntime *runtime,
    LocalMotionMemoryPool *pool,
    uint64_t plan_id,
    uint64_t task_id
) {
    if (runtime == NULL || pool == NULL || task_scope.runtime != NULL ||
        plan_id == 0U || task_id == LOCALMOTION_RUNTIME_NO_ID) {
        return -1;
    }
    task_scope.runtime = runtime;
    task_scope.allocation_pool = pool;
    task_scope.plan_id = plan_id;
    task_scope.task_id = task_id;
    task_scope.task = NULL;
    task_scope.invocation = 0U;
    task_scope.operation_index = 0U;
    task_scope.allocation_sequence = 0U;
    task_scope.pending_invariant_ordinal = LOCALMOTION_RUNTIME_NO_ID;
    task_scope.pending_is_scratch = 0U;
    task_scope.pending_allocation = 0U;
    task_scope.allocation_states = NULL;
    task_scope.allocation_state_count = 0U;
    task_scope.live_requested_bytes = 0U;
    task_scope.live_charged_bytes = 0U;
    task_scope.peak_requested_bytes = 0U;
    task_scope.peak_charged_bytes = 0U;
    task_scope.allocation_count = 0U;
    task_scope.free_count = 0U;
    task_scope.scratch_live_requested_bytes = 0U;
    task_scope.scratch_live_charged_bytes = 0U;
    task_scope.scratch_peak_charged_bytes = 0U;
    task_scope.scratch_allocation_count = 0U;
    task_scope.retirement_head = NULL;
    task_scope.retirement_tail = NULL;
    return 0;
}

static void prepare_allocation_matcher(
    const LocalMotionTaskRecord *record
) {
    const uint32_t count = record->allocation_contract_allocation_count;
    task_scope.allocation_states = record->allocation_contract_states;
    if (count != 0U) {
        memset(task_scope.allocation_states, 0, count);
    }
    task_scope.allocation_state_count = count;
}

static const LocalMotionTaskAllocationContractStep *expected_allocation_step(void) {
    if (task_scope.task == NULL ||
        !task_scope.task->enforce_allocation_contract ||
        task_scope.operation_index >=
            task_scope.task->allocation_contract_step_count) {
        return NULL;
    }
    return &task_scope.task->allocation_contract_steps[
        task_scope.operation_index
    ];
}

static LocalMotionStatus latch_allocation_contract_mismatch(
    LocalMotionRuntime *runtime,
    uint8_t actual_operation,
    uint64_t actual_ordinal,
    uint64_t requested_bytes,
    uint64_t charged_bytes,
    uint64_t alignment_bytes
) {
    const LocalMotionTaskAllocationContractStep *expected =
        expected_allocation_step();
    const LocalMotionTaskAllocationMismatch mismatch = {
        .operation_index = task_scope.operation_index,
        .expected_ordinal = expected == NULL
            ? LOCALMOTION_RUNTIME_NO_ID : expected->allocation_ordinal,
        .actual_ordinal = actual_ordinal,
        .expected_requested_bytes = expected == NULL
            ? 0U : expected->requested_bytes,
        .actual_requested_bytes = requested_bytes,
        .expected_charged_bytes = expected == NULL
            ? 0U : expected->charged_bytes,
        .actual_charged_bytes = charged_bytes,
        .expected_alignment_bytes = expected == NULL
            ? 0U : expected->alignment_bytes,
        .actual_alignment_bytes = alignment_bytes,
        .expected_operation = expected == NULL
            ? UINT8_MAX : expected->operation,
        .actual_operation = actual_operation,
    };
    localmotion_latch_task_allocation_contract_failure(runtime, &mismatch);
    return LOCALMOTION_STATUS_TASK_ALLOCATION_CONTRACT_MISMATCH;
}

int localmotion_claim_task_invocation(
    const LocalMotionTaskRecord *record
) {
    if (record == NULL || record->plan_owner == NULL) {
        return -1;
    }
    LocalMotionPlan *plan = record->plan_owner;
    if (atomic_load_explicit(&plan->closing, memory_order_acquire) != 0U ||
        atomic_load_explicit(&plan->closed, memory_order_acquire) != 0U) {
        return -1;
    }
    (void)atomic_fetch_add_explicit(
        &plan->active_task_scopes, 1U, memory_order_acq_rel
    );
    if (atomic_load_explicit(&plan->closing, memory_order_acquire) != 0U ||
        atomic_load_explicit(&plan->closed, memory_order_acquire) != 0U) {
        (void)atomic_fetch_sub_explicit(
            &plan->active_task_scopes, 1U, memory_order_release
        );
        return -1;
    }
    LocalMotionTaskRecord *mutable_record = (LocalMotionTaskRecord *)record;
    uint8_t expected_active = 0U;
    if (atomic_compare_exchange_strong_explicit(
        &mutable_record->invocation_active,
        &expected_active,
        1U,
        memory_order_acq_rel,
        memory_order_acquire
    )) {
        return 0;
    }
    (void)atomic_fetch_sub_explicit(
        &plan->active_task_scopes, 1U, memory_order_release
    );
    return -1;
}

void localmotion_release_task_invocation(
    const LocalMotionTaskRecord *record
) {
    if (record == NULL || record->plan_owner == NULL) {
        return;
    }
    if (atomic_exchange_explicit(
            &((LocalMotionTaskRecord *)record)->invocation_active,
            0U,
            memory_order_acq_rel
        ) != 0U) {
        (void)atomic_fetch_sub_explicit(
            &record->plan_owner->active_task_scopes,
            1U,
            memory_order_release
        );
    }
}

int localmotion_enter_claimed_task_scope(
    LocalMotionRuntime *runtime,
    const LocalMotionTaskRecord *record
) {
    if (record == NULL || record->plan_owner == NULL ||
        record->plan_owner->runtime != runtime ||
        atomic_load_explicit(
            &record->invocation_active, memory_order_acquire
        ) == 0U ||
        localmotion_enter_allocation_scope(
            runtime,
            record->plan_owner->execution_pool,
            record->plan_owner->plan_id,
            record->task_id
        ) != 0) {
        return -1;
    }
    LocalMotionTaskRecord *mutable_record = (LocalMotionTaskRecord *)record;
    task_scope.task = record;
    prepare_allocation_matcher(record);
    task_scope.invocation = atomic_fetch_add_explicit(
        &mutable_record->invocation_count,
        1U,
        memory_order_acq_rel
    ) + 1U;
    return 0;
}

static int allocation_geometry_matches(
    const LocalMotionTaskAllocationContractStep *step,
    uint64_t requested_bytes,
    uint64_t charged_bytes,
    uint64_t alignment_bytes
) {
    return step != NULL &&
        step->operation == LOCALMOTION_TASK_ALLOCATION_ALLOCATE &&
        step->requested_bytes == requested_bytes &&
        step->charged_bytes == charged_bytes &&
        step->alignment_bytes == alignment_bytes;
}

static void skip_resolved_free_operations(void) {
    for (;;) {
        const LocalMotionTaskAllocationContractStep *step =
            expected_allocation_step();
        if (step == NULL ||
            step->operation != LOCALMOTION_TASK_ALLOCATION_FREE ||
            step->allocation_ordinal >= task_scope.allocation_state_count ||
            (task_scope.allocation_states[step->allocation_ordinal] !=
                 LOCALMOTION_TASK_ALLOCATION_OMITTED &&
             task_scope.allocation_states[step->allocation_ordinal] !=
                 LOCALMOTION_TASK_ALLOCATION_FREED)) {
            return;
        }
        ++task_scope.operation_index;
    }
}

static void classify_task_allocation(
    uint64_t requested_bytes,
    uint64_t charged_bytes,
    uint64_t alignment_bytes
) {
    task_scope.pending_allocation = 1U;
    task_scope.pending_is_scratch = 1U;
    task_scope.pending_invariant_ordinal = LOCALMOTION_RUNTIME_NO_ID;
    skip_resolved_free_operations();
    const uint64_t start = task_scope.operation_index;
    uint64_t scan = start;
    while (scan < task_scope.task->allocation_contract_step_count) {
        const LocalMotionTaskAllocationContractStep *step =
            &task_scope.task->allocation_contract_steps[scan];
        if (step->operation == LOCALMOTION_TASK_ALLOCATION_ALLOCATE) {
            if (allocation_geometry_matches(
                    step, requested_bytes, charged_bytes, alignment_bytes
                )) {
                for (uint64_t index = start; index < scan; ++index) {
                    const LocalMotionTaskAllocationContractStep *skipped =
                        &task_scope.task->allocation_contract_steps[index];
                    if (skipped->operation ==
                            LOCALMOTION_TASK_ALLOCATION_ALLOCATE &&
                        skipped->allocation_ordinal <
                            task_scope.allocation_state_count &&
                        task_scope.allocation_states[
                            skipped->allocation_ordinal
                        ] == LOCALMOTION_TASK_ALLOCATION_OMIT_CANDIDATE) {
                        task_scope.allocation_states[
                            skipped->allocation_ordinal
                        ] = LOCALMOTION_TASK_ALLOCATION_OMITTED;
                    }
                }
                task_scope.operation_index = scan;
                task_scope.pending_is_scratch = 0U;
                task_scope.pending_invariant_ordinal = step->allocation_ordinal;
                return;
            }
            if (step->required) {
                break;
            }
            if (step->allocation_ordinal < task_scope.allocation_state_count) {
                task_scope.allocation_states[step->allocation_ordinal] =
                    LOCALMOTION_TASK_ALLOCATION_OMIT_CANDIDATE;
            }
            ++scan;
            continue;
        }
        if (step->allocation_ordinal >= task_scope.allocation_state_count ||
            (task_scope.allocation_states[step->allocation_ordinal] !=
                 LOCALMOTION_TASK_ALLOCATION_OMITTED &&
             task_scope.allocation_states[step->allocation_ordinal] !=
                 LOCALMOTION_TASK_ALLOCATION_OMIT_CANDIDATE)) {
            break;
        }
        ++scan;
    }
    for (uint64_t index = start; index < scan; ++index) {
        const LocalMotionTaskAllocationContractStep *candidate =
            &task_scope.task->allocation_contract_steps[index];
        if (candidate->operation == LOCALMOTION_TASK_ALLOCATION_ALLOCATE &&
            candidate->allocation_ordinal < task_scope.allocation_state_count &&
            task_scope.allocation_states[candidate->allocation_ordinal] ==
                LOCALMOTION_TASK_ALLOCATION_OMIT_CANDIDATE) {
            task_scope.allocation_states[candidate->allocation_ordinal] =
                LOCALMOTION_TASK_ALLOCATION_UNSEEN;
        }
    }
}

LocalMotionStatus localmotion_validate_task_allocation(
    LocalMotionRuntime *runtime,
    uint64_t requested_bytes,
    uint64_t charged_bytes,
    uint64_t alignment_bytes
) {
    if (runtime == NULL || requested_bytes == 0U || charged_bytes == 0U ||
        alignment_bytes == 0U) {
        return LOCALMOTION_STATUS_INVALID_ARGUMENT;
    }
    if (task_scope.runtime != runtime || task_scope.task == NULL) {
        return LOCALMOTION_STATUS_OK;
    }
    const LocalMotionTaskRecord *record = task_scope.task;
    const uint64_t projected_requested =
        task_scope.live_requested_bytes + requested_bytes;
    const uint64_t projected_charged =
        task_scope.live_charged_bytes + charged_bytes;
    const int request_exceeded =
        (record->maximum_requested_allocation_bytes != 0U &&
         requested_bytes > record->maximum_requested_allocation_bytes) ||
        (record->maximum_charged_allocation_bytes != 0U &&
         charged_bytes > record->maximum_charged_allocation_bytes);
    const int live_exceeded =
        (record->live_requested_allocation_limit_bytes != 0U &&
         projected_requested > record->live_requested_allocation_limit_bytes) ||
        (record->live_charged_allocation_limit_bytes != 0U &&
         projected_charged > record->live_charged_allocation_limit_bytes);
    if (request_exceeded || live_exceeded) {
        localmotion_latch_task_envelope_failure(
            runtime,
            requested_bytes,
            charged_bytes,
            projected_requested,
            projected_charged,
            record->live_requested_allocation_limit_bytes,
            record->live_charged_allocation_limit_bytes,
            record->maximum_requested_allocation_bytes,
            record->maximum_charged_allocation_bytes
        );
        return LOCALMOTION_STATUS_TASK_ALLOCATION_ENVELOPE_EXCEEDED;
    }
    if (!record->enforce_allocation_contract) {
        return LOCALMOTION_STATUS_OK;
    }
    if (task_scope.pending_allocation) {
        return LOCALMOTION_STATUS_INVALID_STATE;
    }
    classify_task_allocation(requested_bytes, charged_bytes, alignment_bytes);
    if (task_scope.pending_is_scratch &&
        (record->dynamic_scratch_live_limit_bytes == 0U ||
         (record->dynamic_scratch_maximum_allocation_bytes != 0U &&
          charged_bytes >
              record->dynamic_scratch_maximum_allocation_bytes) ||
         task_scope.scratch_live_charged_bytes + charged_bytes >
             record->dynamic_scratch_live_limit_bytes)) {
        task_scope.pending_allocation = 0U;
        return latch_allocation_contract_mismatch(
            runtime,
            LOCALMOTION_TASK_ALLOCATION_ALLOCATE,
            task_scope.allocation_sequence,
            requested_bytes,
            charged_bytes,
            alignment_bytes
        );
    }
    return LOCALMOTION_STATUS_OK;
}

uint64_t localmotion_commit_task_allocation(
    LocalMotionRuntime *runtime,
    uint64_t requested_bytes,
    uint64_t charged_bytes
) {
    if (task_scope.runtime != runtime || task_scope.task == NULL) {
        return LOCALMOTION_RUNTIME_NO_ID;
    }
    const uint64_t allocation_sequence = task_scope.allocation_sequence++;
    if (task_scope.pending_allocation && task_scope.pending_is_scratch) {
        task_scope.scratch_live_requested_bytes += requested_bytes;
        task_scope.scratch_live_charged_bytes += charged_bytes;
        if (task_scope.scratch_live_charged_bytes >
            task_scope.scratch_peak_charged_bytes) {
            task_scope.scratch_peak_charged_bytes =
                task_scope.scratch_live_charged_bytes;
        }
        ++task_scope.scratch_allocation_count;
    } else if (task_scope.pending_allocation) {
        if (task_scope.pending_invariant_ordinal <
            task_scope.allocation_state_count) {
            task_scope.allocation_states[task_scope.pending_invariant_ordinal] =
                LOCALMOTION_TASK_ALLOCATION_MATCHED;
        }
        ++task_scope.operation_index;
    }
    task_scope.live_requested_bytes += requested_bytes;
    task_scope.live_charged_bytes += charged_bytes;
    if (task_scope.live_requested_bytes > task_scope.peak_requested_bytes) {
        task_scope.peak_requested_bytes = task_scope.live_requested_bytes;
    }
    if (task_scope.live_charged_bytes > task_scope.peak_charged_bytes) {
        task_scope.peak_charged_bytes = task_scope.live_charged_bytes;
    }
    ++task_scope.allocation_count;
    task_scope.pending_allocation = 0U;
    task_scope.pending_is_scratch = 0U;
    task_scope.pending_invariant_ordinal = LOCALMOTION_RUNTIME_NO_ID;
    return allocation_sequence;
}

LocalMotionStatus localmotion_release_task_allocation(
    LocalMotionRuntime *runtime,
    uint64_t origin_task_id,
    uint64_t origin_task_invocation,
    uint64_t allocation_ordinal,
    int allocation_is_scratch,
    uint64_t requested_bytes,
    uint64_t charged_bytes,
    uint64_t alignment_bytes
) {
    if (task_scope.runtime != runtime || task_scope.task == NULL ||
        task_scope.task_id != origin_task_id ||
        task_scope.invocation != origin_task_invocation) {
        return LOCALMOTION_STATUS_OK;
    }
    if (task_scope.task->enforce_allocation_contract &&
        !allocation_is_scratch) {
        skip_resolved_free_operations();
        const LocalMotionTaskAllocationContractStep *expected = NULL;
        /* Consecutive frees have no intervening allocation that could reuse
         * their ranges. Python/compiler wrapper cleanup may permute that group
         * without changing its live set at the next allocation. Match only
         * inside this group, and advance past each free only once it occurred.
         * Allocation geometry, reuse deadlines and completion remain checked. */
        for (uint64_t index = task_scope.operation_index;
             index < task_scope.task->allocation_contract_step_count; ++index) {
            const LocalMotionTaskAllocationContractStep *step =
                &task_scope.task->allocation_contract_steps[index];
            if (step->operation != LOCALMOTION_TASK_ALLOCATION_FREE) {
                break;
            }
            if (step->allocation_ordinal == allocation_ordinal) {
                expected = step;
                break;
            }
        }
        if (expected == NULL ||
            allocation_ordinal >= task_scope.allocation_state_count ||
            task_scope.allocation_states[allocation_ordinal] !=
                LOCALMOTION_TASK_ALLOCATION_MATCHED ||
            expected->requested_bytes != requested_bytes ||
            expected->charged_bytes != charged_bytes ||
            expected->alignment_bytes != alignment_bytes) {
            return latch_allocation_contract_mismatch(
                runtime,
                LOCALMOTION_TASK_ALLOCATION_FREE,
                allocation_ordinal,
                requested_bytes,
                charged_bytes,
                alignment_bytes
            );
        }
        task_scope.allocation_states[allocation_ordinal] =
            LOCALMOTION_TASK_ALLOCATION_FREED;
        skip_resolved_free_operations();
    }
    if (allocation_is_scratch) {
        if (requested_bytes <= task_scope.scratch_live_requested_bytes) {
            task_scope.scratch_live_requested_bytes -= requested_bytes;
        } else {
            task_scope.scratch_live_requested_bytes = 0U;
        }
        if (charged_bytes <= task_scope.scratch_live_charged_bytes) {
            task_scope.scratch_live_charged_bytes -= charged_bytes;
        } else {
            task_scope.scratch_live_charged_bytes = 0U;
        }
    }
    if (requested_bytes <= task_scope.live_requested_bytes) {
        task_scope.live_requested_bytes -= requested_bytes;
    } else {
        task_scope.live_requested_bytes = 0U;
    }
    if (charged_bytes <= task_scope.live_charged_bytes) {
        task_scope.live_charged_bytes -= charged_bytes;
    } else {
        task_scope.live_charged_bytes = 0U;
    }
    ++task_scope.free_count;
    return LOCALMOTION_STATUS_OK;
}

LocalMotionStatus localmotion_validate_task_allocation_complete(
    LocalMotionRuntime *runtime
) {
    if (task_scope.runtime != runtime || task_scope.task == NULL ||
        !task_scope.task->enforce_allocation_contract) {
        return LOCALMOTION_STATUS_OK;
    }
    for (;;) {
        skip_resolved_free_operations();
        const LocalMotionTaskAllocationContractStep *expected =
            expected_allocation_step();
        if (expected == NULL) {
            return LOCALMOTION_STATUS_OK;
        }
        if (expected->operation != LOCALMOTION_TASK_ALLOCATION_ALLOCATE ||
            expected->required) {
            break;
        }
        if (expected->allocation_ordinal < task_scope.allocation_state_count) {
            task_scope.allocation_states[expected->allocation_ordinal] =
                LOCALMOTION_TASK_ALLOCATION_OMITTED;
        }
        ++task_scope.operation_index;
    }
    if (task_scope.operation_index ==
        task_scope.task->allocation_contract_step_count) {
        return LOCALMOTION_STATUS_OK;
    }
    return latch_allocation_contract_mismatch(
        runtime,
        UINT8_MAX,
        LOCALMOTION_RUNTIME_NO_ID,
        0U,
        0U,
        0U
    );
}

void localmotion_leave_task_scope(LocalMotionRuntime *runtime) {
    if (task_scope.runtime == runtime) {
        LocalMotionTaskRecord *record =
            (LocalMotionTaskRecord *)task_scope.task;
        LocalMotionMemoryLease *retirement = task_scope.retirement_head;
        while (retirement != NULL) {
            LocalMotionMemoryLease *next =
                retirement->task_retirement_next;
            LocalMotionMemoryPool *owner = retirement->metadata_owner;
            if (owner != NULL) {
                pthread_mutex_lock(&owner->lock);
            }
            retirement->task_retirement_next = NULL;
            retirement->task_retirement_linked = 0U;
            localmotion_memory_pool_try_recycle_lease_record_locked(retirement);
            if (owner != NULL) {
                pthread_mutex_unlock(&owner->lock);
            }
            retirement = next;
        }
        task_scope.runtime = NULL;
        task_scope.allocation_pool = NULL;
        task_scope.task_id = LOCALMOTION_RUNTIME_NO_ID;
        task_scope.task = NULL;
        task_scope.invocation = 0U;
        task_scope.operation_index = 0U;
        task_scope.allocation_sequence = 0U;
        task_scope.pending_invariant_ordinal = LOCALMOTION_RUNTIME_NO_ID;
        task_scope.pending_is_scratch = 0U;
        task_scope.pending_allocation = 0U;
        task_scope.allocation_states = NULL;
        task_scope.allocation_state_count = 0U;
        task_scope.live_requested_bytes = 0U;
        task_scope.live_charged_bytes = 0U;
        task_scope.peak_requested_bytes = 0U;
        task_scope.peak_charged_bytes = 0U;
        task_scope.allocation_count = 0U;
        task_scope.free_count = 0U;
        task_scope.scratch_live_requested_bytes = 0U;
        task_scope.scratch_live_charged_bytes = 0U;
        task_scope.scratch_peak_charged_bytes = 0U;
        task_scope.scratch_allocation_count = 0U;
        task_scope.retirement_head = NULL;
        task_scope.retirement_tail = NULL;
        localmotion_release_task_invocation(record);
    }
}


void localmotion_abort_current_task(LocalMotionRuntime *runtime) {
    if (runtime == NULL) {
        return;
    }
    if (atomic_load_explicit(&runtime->abandoned, memory_order_acquire) != 0U) {
        /*
         * Finalizing an aborted task takes the pool's foreground lock, which
         * the worker may hold and, with the process exiting, may never
         * release. There is nothing to finalize for a process that is going
         * away.
         */
        return;
    }
    localmotion_finalize_aborted_task_retirements(
        runtime, localmotion_current_task_id(runtime)
    );
    localmotion_task_clear_pending_handoffs(task_scope.task);
    localmotion_leave_task_scope(runtime);
}

LocalMotionStatus localmotion_abort_task_handle(
    LocalMotionRuntime *runtime,
    const LocalMotionTaskHandle *handle
) {
    const LocalMotionTaskRecord *record = handle;
    if (runtime == NULL || record == NULL || record->plan_owner == NULL ||
        record->plan_owner->runtime != runtime) {
        return LOCALMOTION_STATUS_INVALID_ARGUMENT;
    }
    if (localmotion_current_plan(runtime) != record->plan_owner ||
        localmotion_current_task_id(runtime) != record->task_id) {
        return LOCALMOTION_STATUS_INVALID_STATE;
    }
    localmotion_abort_current_task(runtime);
    return LOCALMOTION_STATUS_OK;
}
