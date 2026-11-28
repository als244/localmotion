/* Mock storage with explicit physical-memory snapshots for startup tests. */
#include <localmotion/backend_mock.h>

#include <stdint.h>

static uint64_t process_bytes;
static uint64_t outside_bytes;
static uint64_t total_bytes = UINT64_C(1) << 40U;

LOCALMOTION_BACKEND_MOCK_API void localmotion_test_device_bytes(uint64_t outside, uint64_t total) {
    outside_bytes = outside;
    total_bytes = total;
}

LOCALMOTION_BACKEND_MOCK_API void localmotion_test_process_bytes(uint64_t value) {
    process_bytes = value;
}

static int physical(void *state, LocalMotionBackendPhysicalMemory *out) {
    if (state == NULL || out == NULL) {
        return -1;
    }
    *out = (LocalMotionBackendPhysicalMemory){
        .process_bytes = process_bytes,
        .device_used_bytes = process_bytes + outside_bytes,
        .device_total_bytes = total_bytes,
    };
    return 0;
}

LOCALMOTION_BACKEND_MOCK_API int localmotion_backend_create(
    const LocalMotionBackendConfig *config, LocalMotionBackend *backend
) {
    if (config == NULL || backend == NULL ||
        config->abi_version != LOCALMOTION_BACKEND_ABI_VERSION) {
        return -1;
    }
    const LocalMotionMockBackendConfig mock = {0};
    if (localmotion_mock_backend_create(&mock, backend) != 0) {
        return -1;
    }
    backend->physical_memory = physical;
    return 0;
}

/* The dependency's localmotion_backend_destroy releases this unchanged mock
   state. dlsym on this library searches that dependency, just as the adapter
   searches an ordinary backend's exported symbols. */
