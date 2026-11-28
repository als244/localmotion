#include "internal.h"

static const LocalMotionLibraryDescription description = {
    .abi_version = LOCALMOTION_ABI_VERSION,
    .name = "ssd",
    .pool_memory = &localmotion_ssd_pool_memory,
    .pool_memory_count = 1U,
    .lanes = localmotion_ssd_lanes,
    .lane_count = 2U,
};

LOCALMOTION_SSD_API const LocalMotionLibraryDescription *
localmotion_library_describe(void) {
    return &description;
}
