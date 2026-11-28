/* What this library offers a runtime: one pool kind, and the lanes that move
   its bytes. */
#include "../internal.h"

#include <localmotion/runtime/library.h>

/*
 * A loader reads this, copies the entries into a runtime config, and that is
 * the whole of the loading story. Nothing here runs when the library is
 * opened: every entry is a function pointer nobody has called yet. So a box
 * with no daemon reachable, or no NIC at all, loads this successfully and fails
 * with a reason the first time a Remote pool is created, where there is
 * somewhere to report it.
 */
static const LocalMotionLibraryDescription description = {
    .abi_version = LOCALMOTION_ABI_VERSION,
    .name = "network",
    .pool_memory = &localmotion_remote_pool_memory,
    .pool_memory_count = 1U,
    /* Both directions for each local pool kind: a route is directed, and a
       spill topology has two; a pinned-host pool may spill to a peer too. */
    .lanes = localmotion_remote_lanes,
    .lane_count = 4U,
};

LOCALMOTION_NETWORK_API const LocalMotionLibraryDescription *
localmotion_library_describe(void) {
    return &description;
}
