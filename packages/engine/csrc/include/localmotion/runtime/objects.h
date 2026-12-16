/* Registering an object, and acquiring it for a task. */

#ifndef LOCALMOTION_RUNTIME_OBJECTS_H
#define LOCALMOTION_RUNTIME_OBJECTS_H

#include <stdint.h>

#include <localmotion/localmotion.h>
#include <localmotion/backend.h>
#include <localmotion/runtime/vocabulary.h>
#include <localmotion/runtime/descriptions.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ------------------------------------------------------------------------
 * Objects
 *
 * Registering the logical values a plan names, reading and writing
 * them, and holding handles onto them across generations.
 */

/*
 * Acquire and release one retained runtime-global object handle. The handle
 * contains no pool role or framework metadata and remains valid across object
 * generation and residency changes.
 */
LOCALMOTION_API LocalMotionStatus
localmotion_object_handle_acquire(
    LocalMotionRuntime *runtime,
    uint64_t runtime_object_id,
    LocalMotionObjectHandle **output
);

LOCALMOTION_API LocalMotionStatus
localmotion_object_handle_release(
    LocalMotionObjectHandle *handle
);

/*
 * Release one completed residency generation without destroying its logical
 * object.  This is used by bounded producer slots after every external owner
 * of the prior value has released its handle.  Plan bindings remain valid and
 * a later task may publish a new generation into the same logical object.
 */
LOCALMOTION_API LocalMotionStatus
localmotion_object_release_generation(
    const LocalMotionObjectHandle *handle,
    uint64_t expected_generation
);

/*
 * Bind one plan-local identity to a retained runtime object handle. Equal
 * plan-local IDs in different plans have no relationship unless both bindings
 * use handles for the same runtime object.
 */
LOCALMOTION_API LocalMotionStatus localmotion_plan_bind_object(
    LocalMotionPlan *plan,
    uint64_t plan_object_id,
    const LocalMotionObjectHandle *object,
    uint8_t consistency
);

/*
 * Registers one logical object. The description is borrowed for this call. An
 * initially resident object is leased storage in the pool `initial_pool_id`
 * names; one that is not resident holds no lease until a task publishes into
 * it.
 */
LOCALMOTION_API LocalMotionStatus localmotion_register_object(
    LocalMotionRuntime *runtime,
    const LocalMotionObjectDescription *description
);

/*
 * During setup, give an unused, retained local object the exact persistent
 * spill range of a compound-transfer object. Both have their own execution
 * generations. The plan must serialize mutations after all reads through
 * the other object, and finish with both objects solely in spill.
 */
LOCALMOTION_API LocalMotionStatus localmotion_bind_spill_view(
    LocalMotionRuntime *runtime,
    uint64_t view_id,
    uint64_t source_id,
    uint32_t pool_id
);

/*
 * Removes a SPILL_ONLY or RELEASED object with no live allocation or queued
 * action, reclaiming retained spill storage. Intended for deterministic plan
 * teardown after final writeback.
 */
LOCALMOTION_API LocalMotionStatus localmotion_unregister_object(
    LocalMotionRuntime *runtime,
    uint64_t object_id
);

/*
 * Changes the public identity of one idle SPILL_ONLY or RELEASED object
 * without moving any pool lease or payload. This is used by framework
 * adapters to transfer a preloaded generic lease into and out of a resolved
 * execution plan. No task record or queued action may reference the
 * object while it is rekeyed.
 */
LOCALMOTION_API LocalMotionStatus localmotion_rekey_object(
    LocalMotionRuntime *runtime,
    uint64_t object_id,
    uint64_t replacement_object_id
);

/*
 * Copies one exact object payload into its existing lease in pool_id. The
 * location must be the object's current authoritative generation. Source is
 * borrowed for the call and may be NULL only for a zero-size object. A device
 * pool refuses with LOCALMOTION_STATUS_UNSUPPORTED (see pool_memory.h).
 */
LOCALMOTION_API LocalMotionStatus localmotion_write_object(
    LocalMotionRuntime *runtime,
    uint64_t object_id,
    uint32_t pool_id,
    const void *source,
    uint64_t bytes
);

/*
 * Copies one exact, current object payload from pool_id into caller-owned
 * memory. This function does not wait for transfers; callers first use
 * wait_idle or an equivalent lifecycle boundary. Destination may be NULL only
 * for zero size. A device pool refuses with LOCALMOTION_STATUS_UNSUPPORTED.
 */
LOCALMOTION_API LocalMotionStatus localmotion_read_object(
    LocalMotionRuntime *runtime,
    uint64_t object_id,
    uint32_t pool_id,
    void *destination,
    uint64_t bytes
);

/* Bounded host I/O within one object's physical pool payload. Offsets are
 * object-relative, including for sharded representations. The same idle/current
 * copy requirements as full-payload I/O apply. Range writes are not a transaction:
 * callers must finish initialization before admitting any readers. */
LOCALMOTION_API LocalMotionStatus localmotion_write_object_range(
    LocalMotionRuntime *runtime, uint64_t object_id, uint32_t pool_id,
    const void *source, uint64_t offset, uint64_t bytes
);
LOCALMOTION_API LocalMotionStatus localmotion_read_object_range(
    LocalMotionRuntime *runtime, uint64_t object_id, uint32_t pool_id,
    void *destination, uint64_t offset, uint64_t bytes
);

#ifdef __cplusplus
}
#endif

#endif
