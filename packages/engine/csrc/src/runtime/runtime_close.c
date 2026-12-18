/* Closing one: draining the worker, then releasing what is left. */
#include "internal.h"

#include <pthread.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static void destroy_allocations(LocalMotionRuntime *runtime) {
    for (uint32_t pool_id = 0U; pool_id < runtime->pool_count; ++pool_id) {
        LocalMotionMemoryPool *pool = &runtime->pools[pool_id];
        LocalMotionMemoryLease *allocation = pool->owned_leases;
        while (allocation != NULL) {
            LocalMotionMemoryLease *next = allocation->ownership_next;
            LocalMotionLeaseUseRecord *use = allocation->uses;
            while (use != NULL) {
                if (use->event != NULL) {
                    (void)localmotion_event_lease_release(
                        runtime, use->event
                    );
                    use->event = NULL;
                }
                use = use->next;
            }
            allocation->uses = NULL;
            allocation->retirement_requirements = NULL;
            if (allocation->retirement_event != NULL) {
                (void)localmotion_event_lease_release(
                    runtime, allocation->retirement_event
                );
                allocation->retirement_event = NULL;
            }
            free(allocation);
            allocation = next;
        }
        pool->owned_leases = NULL;
        pool->active_leases = NULL;
    }
}

static void destroy_objects(LocalMotionRuntime *runtime) {
    for (LocalMotionObject *object = runtime->objects.owned_head;
         object != NULL; object = object->ownership_next) {
        if (object->readiness_event != NULL) {
            (void)localmotion_event_lease_release(
                runtime, object->readiness_event
            );
            object->readiness_event = NULL;
            object->has_readiness_event = 0U;
        }
    }
    localmotion_object_table_destroy(&runtime->objects);
}

static void destroy_actions(LocalMotionRuntime *runtime) {
    LocalMotionQueuedAction *action = runtime->actions.head;
    while (action != NULL) {
        LocalMotionQueuedAction *next = action->next;
        LocalMotionPlan *plan_owner = action->plan_owner;
        pthread_mutex_lock(&action->object->lock);
        (void)localmotion_object_remove_action_locked(
            action->object, action
        );
        pthread_mutex_unlock(&action->object->lock);
        localmotion_stream_interval_discard(runtime, &action->compound_interval);
        if (action->has_completion_event) {
            (void)localmotion_event_lease_release(
                runtime, action->completion_event
            );
        }
        if (action->copy_event != NULL) {
            (void)localmotion_event_lease_release(runtime, action->copy_event);
        }
        if (action->previous_fetch != NULL) {
            (void)localmotion_event_lease_release(runtime, action->previous_fetch);
        }
        if (action->dependency_event != NULL) {
            (void)localmotion_event_lease_release(
                runtime, action->dependency_event
            );
            action->dependency_event = NULL;
        }
        if (action->destination_lease != NULL) {
            LocalMotionMemoryLease *lease = action->destination_lease;
            LocalMotionMemoryPool *pool = lease->pool;
            if (pool == NULL) {
                action->destination_lease = NULL;
            } else {
                pthread_mutex_lock(&pool->lock);
                if (action->kind == LOCALMOTION_RUNTIME_FETCH) {
                    localmotion_cancel_reservation_locked(
                        runtime, lease
                    );
                } else {
                    (void)localmotion_memory_pool_cancel_reservation_locked(
                        lease
                    );
                    localmotion_memory_pool_try_recycle_lease_record_locked(
                        lease
                    );
                }
                pthread_mutex_unlock(&pool->lock);
                action->destination_lease = NULL;
            }
        }
        (void)localmotion_event_lease_release(
            runtime, action->trigger_event
        );
        action->trigger_event = NULL;
        if (!action->admitted) {
            localmotion_object_release(action->object);
            if (action->owns_trace_label) {
                free((void *)action->trace_label);
            }
            free(action);
        } else {
            action->active = 0U;
            action->previous = NULL;
            action->next = NULL;
            action->object_previous = NULL;
            action->object_next = NULL;
            action->queue_previous = NULL;
            action->queue_next = NULL;
        }
        if (plan_owner != NULL) {
            (void)atomic_fetch_sub_explicit(
                &plan_owner->pending_actions,
                1U,
                memory_order_release
            );
        }
        action = next;
    }
    runtime->actions.head = NULL;
    runtime->actions.tail = NULL;
    atomic_store_explicit(&runtime->actions.count, 0U, memory_order_release);
}

/*
 * The primitives a runtime holds that have no safe destroy before they are
 * created. Each is guarded by the flag creation sets, so this is the same
 * teardown whether the runtime was fully built or failed partway through it.
 */
void localmotion_runtime_release_primitives(LocalMotionRuntime *runtime) {
    if (runtime->idle_wakeup_initialized) {
        localmotion_idle_wakeup_destroy(&runtime->idle_wakeup);
        runtime->idle_wakeup_initialized = 0U;
    }
    if (runtime->mutex_initialized) {
        pthread_mutex_destroy(&runtime->mutex);
        runtime->mutex_initialized = 0U;
    }
    if (runtime->failure_lock_initialized) {
        pthread_mutex_destroy(&runtime->failure_lock);
        runtime->failure_lock_initialized = 0U;
    }
    if (runtime->actions.lock_initialized) {
        pthread_mutex_destroy(&runtime->actions.lock);
        runtime->actions.lock_initialized = 0U;
    }
    if (runtime->plans_lock_initialized) {
        pthread_mutex_destroy(&runtime->plans_lock);
        runtime->plans_lock_initialized = 0U;
    }
}

void localmotion_runtime_release_resources(LocalMotionRuntime *runtime) {
    if (runtime->completions_initialized) {
        localmotion_completion_tracker_destroy(
            runtime, &runtime->completions
        );
        runtime->completions_initialized = 0U;
    }
    localmotion_retirement_queue_destroy(runtime, &runtime->retirements);
    destroy_actions(runtime);
    destroy_allocations(runtime);
    localmotion_plan_destroy_all(runtime);
    localmotion_plan_registry_destroy(runtime);
    destroy_objects(runtime);
    free(runtime->allocation_events);
    runtime->allocation_events = NULL;
    runtime->allocation_event_count = 0U;
    runtime->allocation_event_capacity = 0U;
    free(runtime->trace_events);
    runtime->trace_events = NULL;
    runtime->trace_event_count = 0U;
    runtime->trace_event_capacity = 0U;
    for (uint32_t route_id = runtime->route_count; route_id != 0U;) {
        LocalMotionRouteState *route = &runtime->routes[--route_id];
        if (route->lane != NULL) {
            route->operations->destroy(route->lane);
            route->lane = NULL;
            route->operations = NULL;
        }
        if (route->stream_created) {
            (void)runtime->backend.destroy_stream(
                runtime->backend.state, route->stream
            );
            route->stream_created = 0U;
        }
        localmotion_transfer_queue_destroy(&route->queue);
    }
    if (runtime->fetch_collective_stream_created) {
        (void)runtime->backend.destroy_stream(
            runtime->backend.state, runtime->fetch_collective_stream
        );
        runtime->fetch_collective_stream_created = 0U;
    }
    free(runtime->routes);
    /*
     * After the routes: a route's lane was made by an entry here. The two
     * tables are not alike in this, which is why only one of them constrains
     * the order -- a pool holds a *copy* of its pool_memory entry, so the pool
     * close loop below is indifferent to this line.
     */
    localmotion_lane_table_destroy(&runtime->lanes);
    localmotion_pool_memory_table_destroy(&runtime->pool_memory);
    runtime->routes = NULL;
    runtime->route_count = 0U;
    for (uint32_t pool_id = 0U; pool_id < runtime->pool_count; ++pool_id) {
        localmotion_memory_pool_close(&runtime->pools[pool_id]);
    }
    free(runtime->pools);
    runtime->pools = NULL;
    runtime->pool_count = 0U;
    localmotion_transfer_profiles_destroy(runtime);
    localmotion_event_pool_destroy(runtime, &runtime->events);
    localmotion_event_pool_destroy(runtime, &runtime->timing_events);
}

static LocalMotionStatus runtime_close_internal(
    LocalMotionRuntime *runtime,
    int wait_for_outstanding_work
) {
    if (runtime == NULL) {
        return LOCALMOTION_STATUS_INVALID_ARGUMENT;
    }
    pthread_mutex_lock(&runtime->mutex);
    if (atomic_load_explicit(&runtime->closed, memory_order_acquire) != 0U) {
        pthread_mutex_unlock(&runtime->mutex);
        return LOCALMOTION_STATUS_OK;
    }
    atomic_store_explicit(&runtime->closing, 1U, memory_order_release);
    pthread_mutex_unlock(&runtime->mutex);
    LocalMotionIdleWakeup *wakeup = &runtime->idle_wakeup;
    if (wait_for_outstanding_work) {
        pthread_mutex_lock(&wakeup->lock);
        while (localmotion_failure_status(runtime) == LOCALMOTION_STATUS_OK &&
               (atomic_load_explicit(
                    &runtime->actions.count, memory_order_acquire
                ) != 0U ||
                runtime->pending_retirements != 0U)) {
            pthread_cond_wait(&wakeup->condition, &wakeup->lock);
        }
        pthread_mutex_unlock(&wakeup->lock);
    }

    int synchronization_failed = 0;
    /*
     * Synchronizing a lane waits on the device. A close that is not waiting
     * for outstanding work is not in a position to wait on hardware either:
     * the work it would wait for is the work it just declined to finish.
     */
    for (uint32_t route_id = 0U;
         wait_for_outstanding_work && route_id < runtime->route_count;
         ++route_id) {
        LocalMotionRouteState *route = &runtime->routes[route_id];
        if (route->stream_created && runtime->backend.synchronize_stream(
                runtime->backend.state, route->stream
            ) != 0) {
            synchronization_failed = 1;
        }
    }
    if (wait_for_outstanding_work && runtime->fetch_collective_stream_created &&
        runtime->backend.synchronize_stream(
            runtime->backend.state, runtime->fetch_collective_stream
        ) != 0) {
        synchronization_failed = 1;
    }
    pthread_mutex_lock(&runtime->mutex);
    if (synchronization_failed) {
        localmotion_latch_failure_locked(
            runtime,
            LOCALMOTION_STATUS_BACKEND_FAILURE,
            LOCALMOTION_FAILURE_REASON_BACKEND_CALL_REJECTED,
            LOCALMOTION_RUNTIME_NO_ID,
            LOCALMOTION_RUNTIME_NO_ID,
            0U
        );
    }
    atomic_store_explicit(&runtime->worker_stop, 1U, memory_order_release);
    pthread_mutex_unlock(&runtime->mutex);
    localmotion_idle_notify(runtime);
    if (runtime->worker_started) {
        (void)pthread_join(runtime->worker_thread, NULL);
        runtime->worker_started = 0;
    }
    pthread_mutex_lock(&runtime->mutex);
    LocalMotionStatus status = localmotion_failure_status(runtime);
    atomic_store_explicit(&runtime->closed, 1U, memory_order_release);
    pthread_mutex_unlock(&runtime->mutex);
    localmotion_idle_notify(runtime);
    localmotion_runtime_release_resources(runtime);
    return status;
}

LocalMotionStatus localmotion_runtime_close(
    LocalMotionRuntime *runtime
) {
    return runtime_close_internal(runtime, 1);
}

LocalMotionStatus localmotion_runtime_abandon(
    LocalMotionRuntime *runtime,
    uint64_t *outstanding_actions,
    uint64_t *outstanding_retirements
) {
    if (runtime == NULL) {
        return LOCALMOTION_STATUS_INVALID_ARGUMENT;
    }
    if (outstanding_actions != NULL) {
        *outstanding_actions = atomic_load_explicit(
            &runtime->actions.count, memory_order_acquire
        );
    }
    if (outstanding_retirements != NULL) {
        *outstanding_retirements = runtime->pending_retirements;
    }
    atomic_store_explicit(&runtime->abandoned, 1U, memory_order_release);
    return runtime_close_internal(runtime, 0);
}

void localmotion_runtime_destroy(LocalMotionRuntime *runtime) {
    if (runtime == NULL) {
        return;
    }
    /*
     * A failed allocator callback can leave this dispatch thread inside a
     * task scope.  Clear its thread-local reference before closing and
     * freeing the runtime so a later runtime cannot inherit stale scope state.
     */
    localmotion_abort_current_task(runtime);
    (void)localmotion_runtime_close(runtime);
    localmotion_runtime_release_primitives(runtime);
    free(runtime);
}
