#include "internal.h"

#include <dlfcn.h>

LocalMotionStatus localmotion_pytorch_backend_load(
    const char *path,
    int32_t device_ordinal,
    LocalMotionPytorchLoadedBackend *loaded
) {
    void *const library = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    if (library == NULL) {
        return LOCALMOTION_STATUS_BACKEND_FAILURE;
    }
    union {
        void *object;
        LocalMotionBackendCreate create;
    } create = {.object = dlsym(library, LOCALMOTION_BACKEND_CREATE_SYMBOL)};
    union {
        void *object;
        LocalMotionBackendDestroy destroy;
    } destroy = {.object = dlsym(library, LOCALMOTION_BACKEND_DESTROY_SYMBOL)};
    if (create.object == NULL || destroy.object == NULL) {
        (void)dlclose(library);
        return LOCALMOTION_STATUS_BACKEND_FAILURE;
    }
    const LocalMotionBackendConfig config = {
        .abi_version = LOCALMOTION_BACKEND_ABI_VERSION,
        .device_ordinal = device_ordinal,
    };
    *loaded = (LocalMotionPytorchLoadedBackend){
        .library = library,
        .destroy = destroy.destroy,
    };
    if (create.create(&config, &loaded->table) != 0 ||
        !localmotion_backend_is_valid(&loaded->table)) {
        localmotion_pytorch_backend_unload(loaded);
        return LOCALMOTION_STATUS_BACKEND_FAILURE;
    }
    return LOCALMOTION_STATUS_OK;
}

void localmotion_pytorch_backend_unload(
    LocalMotionPytorchLoadedBackend *loaded
) {
    if (loaded->table.state != NULL && loaded->destroy != NULL) {
        loaded->destroy(&loaded->table);
    }
    if (loaded->library != NULL) {
        (void)dlclose(loaded->library);
    }
    *loaded = (LocalMotionPytorchLoadedBackend){0};
}
