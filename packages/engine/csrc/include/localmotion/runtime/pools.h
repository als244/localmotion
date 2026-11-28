/* Allocating from a pool, and giving it back. */

#ifndef LOCALMOTION_RUNTIME_POOLS_H
#define LOCALMOTION_RUNTIME_POOLS_H

#include <stdint.h>

#include <localmotion/localmotion.h>
#include <localmotion/backend.h>
#include <localmotion/runtime/vocabulary.h>
#include <localmotion/runtime/descriptions.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ------------------------------------------------------------------------
 * Pools and allocation
 *
 * Serving one allocation, freeing it, and naming the stream that
 * used it. Called from whichever thread is dispatching.
 */

/*
 * Synchronously leases an aligned range from the existing slab; it never grows
 * physical storage. The returned pointer remains valid until logical free and
 * all recorded streams retire it. This call may block only when already
 * pending work can make a suitable range available. Otherwise it returns and
 * latches NO_PROGRESS.
 */
LOCALMOTION_API LocalMotionStatus
localmotion_memory_pool_allocate(
    LocalMotionRuntime *runtime,
    uint32_t pool_id,
    uint64_t bytes,
    uint64_t alignment,
    LocalMotionBackendStream stream,
    LocalMotionAllocation *allocation
);

/*
 * Resolves an exact live slab address to its allocation identity and current
 * generation. This read-only lookup exists for framework allocator callbacks
 * whose free/record-stream protocols carry an address rather than an ID.
 */
LOCALMOTION_API LocalMotionStatus
localmotion_memory_pool_allocation_for_pointer(
    LocalMotionRuntime *runtime,
    uint32_t pool_id,
    const void *pointer,
    LocalMotionAllocation *allocation
);

/*
 * Performs logical free immediately. A later allocation on the sole recorded
 * stream may reuse the whole pending block by adding its retirement event as a
 * stream dependency. Reuse from any other stream waits for every recorded
 * stream to retire. Plan-owned allocations ignore framework logical
 * free until a plan action releases or evicts the owning object.
 */
LOCALMOTION_API LocalMotionStatus localmotion_memory_pool_free(
    LocalMotionRuntime *runtime,
    uint32_t pool_id,
    uint64_t allocation_id,
    LocalMotionBackendStream stream
);

/*
 * The address a pool's offset 0 presents, which every lease pointer in the
 * pool is an offset from. For a pool this process cannot dereference it is
 * the same token the lease pointers are built on.
 */
LOCALMOTION_API LocalMotionStatus localmotion_memory_pool_base(
    LocalMotionRuntime *runtime,
    uint32_t pool_id,
    const void **base
);

/* Adds a borrowed stream token to an allocation's retirement set. */
LOCALMOTION_API LocalMotionStatus
localmotion_memory_pool_record_stream(
    LocalMotionRuntime *runtime,
    uint32_t pool_id,
    uint64_t allocation_id,
    LocalMotionBackendStream stream
);

#ifdef __cplusplus
}
#endif

#endif
