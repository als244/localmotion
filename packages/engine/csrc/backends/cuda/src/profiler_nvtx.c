#define _GNU_SOURCE
#include "backend_cuda_internal.h"

#include <nvtx3/nvToolsExt.h>
#include <nvtx3/nvToolsExtCuda.h>
#include <stdint.h>
#include <sys/syscall.h>
#include <unistd.h>

void localmotion_cuda_name_thread(void *state, const char *name) {
    (void)state;
    if (name != NULL) {
        nvtxNameOsThreadA((uint32_t)syscall(SYS_gettid), name);
    }
}

void localmotion_cuda_name_stream(
    void *state,
    LocalMotionBackendStream stream,
    const char *name
) {
    (void)state;
    if (name != NULL) {
        nvtxNameCuStreamA((CUstream)stream, name);
    }
}

void localmotion_cuda_profiler_enable(void *state, uint8_t enabled) {
    LocalMotionCudaBackend *backend = state;
    if (backend != NULL) {
        atomic_store_explicit(
            &backend->profiler_enabled, enabled != 0U, memory_order_release
        );
    }
}

LocalMotionProfilerRange localmotion_cuda_range_begin(void *state, const char *name) {
    const LocalMotionCudaBackend *backend = state;
    return name == NULL || backend == NULL ||
            !atomic_load_explicit(&backend->profiler_enabled, memory_order_acquire)
        ? 0U
        : (LocalMotionProfilerRange)nvtxRangeStartA(name);
}

void localmotion_cuda_range_end(void *state, LocalMotionProfilerRange range) {
    (void)state;
    if (range != 0U) {
        nvtxRangeEnd((nvtxRangeId_t)range);
    }
}
