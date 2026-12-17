/* A full device weight and a local optimizer shard share one persistent
 * host range. Its lifetime must be independent of registration teardown order. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include "runtime_test.h"

static void context_noop(void *context) { (void)context; }

static int copy_shard(
    void *context, const LocalMotionBackend *backend,
    LocalMotionBackendStream stream, uint8_t fetch,
    void *destination, const void *source,
    LocalMotionTransferCopy copy, void *copy_context
) {
    (void)context; (void)backend; (void)stream; (void)fetch;
    return copy(copy_context, destination, source, 8U);
}

static int exercise(LocalMotionRuntime *runtime, uint64_t first) {
    const LocalMotionObjectTransfer transfer = {
        .spill_size_bytes = 8U, .retain = context_noop,
        .release = context_noop, .enqueue = copy_shard,
    };
    const LocalMotionObjectDescription weight = {
        .object_id = 1U, .size_bytes = 16U, .initial_pool_id = 1U,
        .retain_spill_copy = 1U, .initially_resident = 1U, .transfer = &transfer,
    };
    LocalMotionObjectDescription local = {
        .object_id = 2U, .size_bytes = 8U, .initial_pool_id = 1U,
        .retain_spill_copy = 1U,
    };
    uint64_t a = 51U, b = 102U, observed = 0U;
    if (localmotion_register_object(runtime, &weight) != LOCALMOTION_STATUS_OK ||
        localmotion_register_object(runtime, &local) != LOCALMOTION_STATUS_OK ||
        localmotion_bind_spill_view(runtime, 2U, 2U, 1U) == LOCALMOTION_STATUS_OK ||
        localmotion_bind_spill_view(runtime, 2U, 1U, 0U) == LOCALMOTION_STATUS_OK ||
        localmotion_bind_spill_view(runtime, 2U, 1U, 1U) != LOCALMOTION_STATUS_OK ||
        localmotion_bind_spill_view(runtime, 2U, 1U, 1U) == LOCALMOTION_STATUS_OK) {
        return -1;
    }
    local.object_id = 3U;
    local.size_bytes = 4U;
    if (localmotion_register_object(runtime, &local) != LOCALMOTION_STATUS_OK ||
        localmotion_bind_spill_view(runtime, 3U, 1U, 1U) == LOCALMOTION_STATUS_OK ||
        localmotion_unregister_object(runtime, 3U) != LOCALMOTION_STATUS_OK) {
        return -1;
    }
    if (localmotion_write_object(runtime, 1U, 1U, &a, 8U) != LOCALMOTION_STATUS_OK ||
        localmotion_read_object(runtime, 2U, 1U, &observed, 8U) != LOCALMOTION_STATUS_OK ||
        observed != a ||
        localmotion_write_object(runtime, 2U, 1U, &b, 8U) != LOCALMOTION_STATUS_OK ||
        localmotion_read_object(runtime, 1U, 1U, &observed, 8U) != LOCALMOTION_STATUS_OK ||
        observed != b) {
        return -1;
    }
    /* Only eight bytes fit. Reusing the range early would silently corrupt
       the other registration. The next iteration also needs all eight bytes. */
    local.initially_resident = 1U;
    local.size_bytes = 8U;
    const uint64_t last = 3U - first;
    if (localmotion_unregister_object(runtime, first) != LOCALMOTION_STATUS_OK ||
        localmotion_register_object(runtime, &local) != LOCALMOTION_STATUS_OUT_OF_MEMORY ||
        localmotion_read_object(runtime, last, 1U, &observed, 8U) != LOCALMOTION_STATUS_OK ||
        observed != b ||
        localmotion_unregister_object(runtime, last) != LOCALMOTION_STATUS_OK) {
        return -1;
    }
    return 0;
}

int main(void) {
    LocalMotionBackend mock = {0};
    const LocalMotionMockBackendConfig config = {0};
    LocalMotionRuntime *runtime = NULL;
    if (localmotion_mock_backend_create(&config, &mock) != 0) return EXIT_FAILURE;
    int failed = localmotion_test_create_runtime(
        &mock, 64U, 8U, 8U, 1000U, &runtime
    ) != LOCALMOTION_STATUS_OK;
    for (uint32_t i = 0; !failed && i < 16U; ++i) {
        failed = exercise(runtime, 1U + i % 2U) != 0;
        if (failed) fprintf(stderr, "spill-view lifetime failed at iteration %u\n", i);
    }
    if (runtime != NULL) localmotion_test_destroy_runtime(runtime);
    localmotion_backend_destroy(&mock);
    return failed ? EXIT_FAILURE : EXIT_SUCCESS;
}
