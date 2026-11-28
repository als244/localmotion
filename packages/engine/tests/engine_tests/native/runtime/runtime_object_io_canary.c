/* Range I/O preserves neighboring bytes and the full-object API's strictness. */
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include <localmotion/backend_mock.h>
#include <localmotion/runtime.h>

#define CHECK(expression) do { if (!(expression)) { \
    fprintf(stderr, "object I/O check failed at line %d\n", __LINE__); \
    return 1; \
} } while (0)

int main(void) {
    LocalMotionBackend backend = {0};
    const LocalMotionMockBackendConfig backend_config = {0};
    CHECK(localmotion_mock_backend_create(&backend_config, &backend) == 0);
    LocalMotionMockRuntimeTopology topology;
    localmotion_mock_runtime_topology(&backend, 4096U, 4096U, 8U, 1000U, &topology);
    LocalMotionRuntime *runtime = NULL;
    CHECK(localmotion_runtime_create(&topology.runtime, &runtime) == LOCALMOTION_STATUS_OK);
    const LocalMotionObjectDescription object = {
        .object_id = 1U, .size_bytes = 32U, .initial_version = 1U,
        .initial_pool_id = 1U, .initially_resident = 1U,
    };
    CHECK(localmotion_register_object(runtime, &object) == LOCALMOTION_STATUS_OK);
    unsigned char original[32], output[32], patch[17];
    memset(original, 0xA5, sizeof(original));
    memset(patch, 0x19, sizeof(patch));
    CHECK(localmotion_write_object(runtime, 1U, 1U, original, sizeof(original)) ==
          LOCALMOTION_STATUS_OK);
    CHECK(localmotion_write_object_range(runtime, 1U, 1U, patch, 3U, sizeof(patch)) ==
          LOCALMOTION_STATUS_OK);
    CHECK(localmotion_read_object(runtime, 1U, 1U, output, sizeof(output)) ==
          LOCALMOTION_STATUS_OK);
    memcpy(original + 3U, patch, sizeof(patch));
    CHECK(memcmp(original, output, sizeof(output)) == 0);
    memset(output, 0, sizeof(output));
    CHECK(localmotion_read_object_range(runtime, 1U, 1U, output, 3U, sizeof(patch)) ==
          LOCALMOTION_STATUS_OK);
    CHECK(memcmp(output, patch, sizeof(patch)) == 0);
    CHECK(localmotion_write_object(runtime, 1U, 1U, patch, sizeof(patch)) !=
          LOCALMOTION_STATUS_OK);
    CHECK(localmotion_read_object(runtime, 1U, 1U, output, sizeof(patch)) !=
          LOCALMOTION_STATUS_OK);
    CHECK(localmotion_write_object_range(runtime, 1U, 1U, patch, 31U, 2U) !=
          LOCALMOTION_STATUS_OK);
    CHECK(localmotion_read_object_range(runtime, 1U, 1U, output, UINT64_MAX, 2U) !=
          LOCALMOTION_STATUS_OK);
    CHECK(localmotion_read_object_range(runtime, 1U, 1U, output, 1U, UINT64_MAX) !=
          LOCALMOTION_STATUS_OK);
    CHECK(localmotion_read_object_range(runtime, 1U, 1U, NULL, 32U, 0U) ==
          LOCALMOTION_STATUS_OK);
    CHECK(localmotion_read_object_range(runtime, 2U, 1U, output, 0U, 1U) !=
          LOCALMOTION_STATUS_OK);
    /* The device pool provides no way in or out, so object I/O there is
       refused rather than copied through a device pointer. */
    const LocalMotionObjectDescription device_object = {
        .object_id = 3U, .size_bytes = 32U, .initial_version = 1U,
        .initial_pool_id = 0U, .initially_resident = 1U,
    };
    CHECK(localmotion_register_object(runtime, &device_object) == LOCALMOTION_STATUS_OK);
    CHECK(localmotion_write_object(runtime, 3U, 0U, original, sizeof(original)) ==
          LOCALMOTION_STATUS_UNSUPPORTED);
    CHECK(localmotion_read_object(runtime, 3U, 0U, output, sizeof(output)) ==
          LOCALMOTION_STATUS_UNSUPPORTED);
    CHECK(localmotion_read_object_range(runtime, 3U, 0U, output, 0U, 1U) ==
          LOCALMOTION_STATUS_UNSUPPORTED);
    localmotion_runtime_destroy(runtime);
    localmotion_backend_destroy(&backend);
    return 0;
}
