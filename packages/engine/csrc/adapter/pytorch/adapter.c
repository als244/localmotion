#include "internal.h"

LocalMotionPytorchAdapterState adapter = {
    .mutex = PTHREAD_MUTEX_INITIALIZER,
    .device_ordinal = -1,
    .published_device_ordinal = -1,
    .published_allocator_pool_id = UINT32_MAX,
};

/* The bound runtime, for the storage operators: they are C++ and cannot parse
   the adapter struct, so they cannot use the inline accessor. */
LocalMotionRuntime *localmotion_pytorch_bound_runtime(void) {
    return localmotion_pytorch_runtime();
}

LocalMotionStatus localmotion_pytorch_runtime_handle(
    uintptr_t *runtime_handle
) {
    if (runtime_handle == NULL) {
        return LOCALMOTION_STATUS_INVALID_ARGUMENT;
    }
    LocalMotionRuntime *runtime = localmotion_pytorch_runtime();
    *runtime_handle = (uintptr_t)runtime;
    return runtime == NULL ? LOCALMOTION_STATUS_CLOSED : LOCALMOTION_STATUS_OK;
}

LocalMotionStatus localmotion_pytorch_adapter_capabilities(
    LocalMotionPytorchAdapterCapabilities *capabilities
) {
    if (capabilities == NULL) {
        return LOCALMOTION_STATUS_INVALID_ARGUMENT;
    }
    *capabilities = (LocalMotionPytorchAdapterCapabilities){
        .abi_version = LOCALMOTION_PYTORCH_ADAPTER_ABI_VERSION,
        .runtime_abi_version = LOCALMOTION_ABI_VERSION,
        .backend_abi_version = LOCALMOTION_BACKEND_ABI_VERSION,
#ifdef LOCALMOTION_PYTORCH_STORAGE_ADAPTER
        .storage_rebinding = 1U,
#else
        .storage_rebinding = 0U,
#endif
    };
    return LOCALMOTION_STATUS_OK;
}
