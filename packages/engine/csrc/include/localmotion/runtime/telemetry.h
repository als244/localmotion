/* Tracing, waiting, recovery, and what a reader inspects afterwards. */

#ifndef LOCALMOTION_RUNTIME_TELEMETRY_H
#define LOCALMOTION_RUNTIME_TELEMETRY_H

#include <stdint.h>

#include <localmotion/runtime/lane.h>
#include <localmotion/localmotion.h>
#include <localmotion/backend.h>
#include <localmotion/runtime/timing.h>
#include <localmotion/runtime/vocabulary.h>
#include <localmotion/runtime/descriptions.h>
#include <localmotion/runtime/diagnostics.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ------------------------------------------------------------------------
 * Telemetry and tracing
 *
 * Two bounded rings, both off by default and both diagnostic: a step
 * never depends on either, and a full ring stops recording rather
 * than stopping the runtime.
 */

/*
 * Starts one bounded allocation-lifetime capture. Storage is allocated before
 * capture begins, so allocator callbacks only append fixed-size records. A
 * full buffer stops recording and counts what it could not keep, so the gap
 * is visible in the read-back rather than silently lost; the step itself is
 * never affected.
 */
LOCALMOTION_API LocalMotionStatus
localmotion_allocation_telemetry_start(
    LocalMotionRuntime *runtime,
    uint64_t capacity
);

/* Stops capture. Events already recorded stay readable until the next start. */
LOCALMOTION_API LocalMotionStatus
localmotion_allocation_telemetry_stop(LocalMotionRuntime *runtime);

/*
 * Copies the complete ordered event stream. Pass events=NULL and capacity=0
 * to query count. Caller owns the destination and no runtime pointer escapes.
 */
LOCALMOTION_API LocalMotionStatus
localmotion_allocation_telemetry_read(
    LocalMotionRuntime *runtime,
    LocalMotionAllocationEvent *events,
    uint64_t capacity,
    uint64_t *count
);

/* ------------------------------------------------------------------------
 * Profiler annotations
 *
 * Ranges the backend's profiler shows, opened and closed around whatever a
 * caller wants named. The runtime owns the flag and the backend, so a
 * frontend does not keep its own: a range is one call, and it costs an
 * atomic read when annotations are off.
 * --------------------------------------------------------------------- */

/* Turns the backend's profiler on or off. A backend with no profiler is a
   no-op rather than a failure: annotations never change what a step does. */
LOCALMOTION_API LocalMotionStatus localmotion_profiler_annotations_set(
    LocalMotionRuntime *runtime,
    uint8_t enabled
);

/* Whether annotations are on, for a caller deciding whether to build a name
   that would otherwise be thrown away. Ranges are safe to open regardless. */
LOCALMOTION_API uint8_t localmotion_profiler_annotations_enabled(
    LocalMotionRuntime *runtime
);

/* Opens a named range; 0 when annotations are off or unsupported. */
LOCALMOTION_API LocalMotionProfilerRange localmotion_profiler_range_begin(
    LocalMotionRuntime *runtime,
    const char *name
);

/* Closes a range this runtime opened; a zero range is a no-op. */
LOCALMOTION_API void localmotion_profiler_range_end(
    LocalMotionRuntime *runtime,
    LocalMotionProfilerRange range
);

/*
 * Planning-only allocation of reusable trace buffers. Calling this does not
 * enable tracing. Growth is rejected while a trace or allocation-measurement
 * session is active; no trace buffer grows from a runtime hot path.
 */
LOCALMOTION_API LocalMotionStatus localmotion_trace_prepare(
    LocalMotionRuntime *runtime,
    const LocalMotionTraceConfig *config
);

/*
 * Begins one prepared trace and its allocation-lifetime capture.
 *
 * ``origin`` is a caller-held marker already recorded on the caller's compute
 * stream (see runtime/timing.h); transfer intervals in the trace are measured
 * from it, so they share the caller's timeline. It must outlive the trace and
 * is never released here. A null marker records no stream intervals.
 *
 * **Record ``origin`` on an idle stream.** This call also samples the host
 * clock and keeps it as the anchor between that clock and the origin's axis,
 * which is the only way a lane whose bytes do not move on a stream can report
 * an instant at all -- a remote lane reads its own clock and converts through
 * it. The sample is taken here, so it is the instant the device reaches
 * ``origin`` only if nothing was queued ahead of it.
 *
 * Draining first is what makes that true, and is what the caller owes. The
 * training path already pays it: it waits for the previous invocation to go
 * idle and begins the trace one call later. A caller that begins a trace with
 * work in flight still gets correct stream intervals -- they are measured
 * between two device events and never touch the anchor -- but every instant a
 * lane converted is skewed by whatever was queued, and **nothing detects it**.
 */
LOCALMOTION_API LocalMotionStatus localmotion_trace_begin(
    LocalMotionRuntime *runtime,
    uint64_t step_id,
    const LocalMotionTimingMarker *origin
);

/*
 * Stops appending without synchronizing a stream or worker. Callers establish
 * their required completion boundary before ending the trace.
 */
LOCALMOTION_API LocalMotionStatus localmotion_trace_end(
    LocalMotionRuntime *runtime
);

/*
 * Copies one stopped trace into caller-owned arrays. NULL arrays with zero
 * capacities query the required counts through summary. No runtime pointer or
 * backend handle escapes.
 */
LOCALMOTION_API LocalMotionStatus localmotion_trace_read(
    LocalMotionRuntime *runtime,
    LocalMotionTraceSummary *summary,
    LocalMotionTraceEvent *events,
    uint64_t event_capacity,
    LocalMotionAllocationEvent *allocation_events,
    uint64_t allocation_event_capacity
);

/* Context for frontend-owned activities (for example collectives). A transfer
 * names its trigger task and object; a task activity names the current task.
 * source: 0 = task, 1 = fetch, 2 = evict/write-back. IDs use NO_ID when absent.
 * Querying is read-only and returns zero outside an active trace. */
typedef struct LocalMotionTraceContext {
    uint64_t task_id;
    uint64_t object_id;
    uint64_t action_ordinal;
    uint64_t issued_at_ns;
    uint8_t source;
} LocalMotionTraceContext;

LOCALMOTION_API int localmotion_trace_context(
    LocalMotionRuntime *runtime, LocalMotionTraceContext *context
);

/* A completed, caller-owned timing event on the active backend, measured from
 * the trace's origin. Does not wait or retain the event. A frontend must only
 * pass an event compatible with this backend, on the same device. */
LOCALMOTION_API int localmotion_trace_event_instant(
    LocalMotionRuntime *runtime, LocalMotionBackendEvent event, uint64_t *instant_ns
);

/* ------------------------------------------------------------------------
 * Waiting, recovery and inspection
 *
 * Draining outstanding work, recovering from a no-progress stall,
 * growing a pool, and asking what happened.
 */

/* Blocks until no action is queued and no retirement is pending, then returns
   the first latched failure. */
LOCALMOTION_API LocalMotionStatus localmotion_runtime_wait_idle(
    LocalMotionRuntime *runtime
);

/*
 * Clears a latched NO_PROGRESS allocation failure after every external
 * producer stream has been synchronized and the failed allocator caller has
 * returned. This exists only for deterministic fault teardown: it allows the
 * worker to drain already-owned actions so objects and pool leases can be
 * reclaimed. Every other failure remains permanently latched.
 */
LOCALMOTION_API LocalMotionStatus
localmotion_runtime_recover_no_progress(LocalMotionRuntime *runtime);

/* Copies a lock-consistent telemetry snapshot into caller-owned storage. */
LOCALMOTION_API LocalMotionStatus localmotion_runtime_statistics(
    LocalMotionRuntime *runtime,
    LocalMotionRuntimeStatistics *statistics
);

/* What the pool `pool_id` names holds. Unknown pool ids are INVALID_ARGUMENT. */
LOCALMOTION_API LocalMotionStatus localmotion_memory_pool_statistics(
    LocalMotionRuntime *runtime,
    uint32_t pool_id,
    LocalMotionMemoryPoolStatistics *statistics
);

/*
 * What the lane serving the route `route_id` names has moved.
 *
 * The runtime reads the seven counters from the common struct every lane
 * embeds and asks the lane only for its timing pair, through the contract's
 * optional `timing` entry, so it knows nothing about which kind of lane
 * answered -- the same lookup serves a built-in and a registered one. A lane
 * without `timing` reports `timed` 0 rather than zero durations. A route with
 * no lane returns `LOCALMOTION_STATUS_UNSUPPORTED`, which is distinguishable
 * from a lane that reports having moved nothing. Unknown route ids are
 * INVALID_ARGUMENT.
 */
LOCALMOTION_API LocalMotionStatus localmotion_route_lane_statistics(
    LocalMotionRuntime *runtime,
    uint32_t route_id,
    LocalMotionLaneStatistics *statistics
);

/*
 * Copies one entry per live allocation of the pool `pool_id` names into
 * caller-owned storage, in no particular order, and always writes the total
 * live count to `count` so a caller can size its buffer and call again.
 *
 * Statistics answer how many allocations are live; this answers which. A
 * fixed layout refused for want of a contiguous range is not explained by a
 * count, because a few bytes in the wrong place cost the largest free range
 * while leaving the free total almost untouched -- so the offsets are the
 * diagnosis.
 *
 * Writes min(capacity, live) entries and returns OK even when the buffer was
 * too small; `*count` greater than `capacity` is how truncation is reported.
 * `out` may be NULL when `capacity` is zero, which asks only for the count.
 */
LOCALMOTION_API LocalMotionStatus localmotion_memory_pool_live_allocations(
    LocalMotionRuntime *runtime,
    uint32_t pool_id,
    LocalMotionLiveAllocation *out,
    uint64_t capacity,
    uint64_t *count
);

/*
 * Copies the fixed layout of every plan admitted in `pool_id` into caller-owned
 * storage, and writes their number to `count`, as
 * `localmotion_memory_pool_live_allocations` does. A layout is a reserved range
 * rather than an allocation -- what a plan's tasks place inside it are the
 * allocations, listed there while they live -- so the two lists together are
 * the pool's map: this one says which ranges are held for which plans, and
 * which plans share one.
 */
LOCALMOTION_API LocalMotionStatus localmotion_memory_pool_plan_slices(
    LocalMotionRuntime *runtime,
    uint32_t pool_id,
    LocalMotionPlanSlice *out,
    uint64_t capacity,
    uint64_t *count
);

/* Copies the immutable first-failure snapshot; status is OK before failure. */
LOCALMOTION_API LocalMotionStatus localmotion_runtime_failure(
    LocalMotionRuntime *runtime,
    LocalMotionRuntimeFailure *failure
);

/* Copies one object's current logical state into caller-owned storage. */
LOCALMOTION_API LocalMotionStatus localmotion_object_snapshot(
    LocalMotionRuntime *runtime,
    uint64_t object_id,
    LocalMotionObjectSnapshot *snapshot
);

/* Copies one object's current location in an explicitly selected pool. */
LOCALMOTION_API LocalMotionStatus
localmotion_object_location_snapshot(
    LocalMotionRuntime *runtime,
    uint64_t object_id,
    uint32_t pool_id,
    LocalMotionObjectLocationSnapshot *snapshot
);

/* One sentence for any reason; see localmotion_status_string() for the status. */
LOCALMOTION_API const char *localmotion_failure_reason_string(
    LocalMotionFailureReason reason
);

#ifdef __cplusplus
}
#endif

#endif
