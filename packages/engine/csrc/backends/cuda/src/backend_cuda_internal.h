/* Private to the CUDA backend: the provider object and the profiler entries
 * profiler_nvtx.c contributes to the table. */
#ifndef LOCALMOTION_BACKEND_CUDA_INTERNAL_H
#define LOCALMOTION_BACKEND_CUDA_INTERNAL_H

#include <localmotion/backend.h>

#include <cuda.h>
#include <nvml.h>
#include <pthread.h>
#include <stdatomic.h>

#if defined(_WIN32)
#define LOCALMOTION_BACKEND_CUDA_API __declspec(dllexport)
#else
#define LOCALMOTION_BACKEND_CUDA_API __attribute__((visibility("default")))
#endif

typedef struct LocalMotionCudaBackend {
    pthread_mutex_t mutex;
    CUdevice device;
    CUcontext context;
    CUcontext creator_previous_context;
    nvmlDevice_t nvml_device;
    uint8_t nvml_initialized;
    pthread_t creator_thread;
    int32_t device_ordinal;
    LocalMotionBackendStatistics statistics;
    _Atomic uint8_t profiler_enabled;
    CUresult last_error;
    nvmlReturn_t last_nvml_error;
} LocalMotionCudaBackend;

void localmotion_cuda_name_thread(void *state, const char *name);
void localmotion_cuda_name_stream(
    void *state,
    LocalMotionBackendStream stream,
    const char *name
);
void localmotion_cuda_profiler_enable(void *state, uint8_t enabled);
LocalMotionProfilerRange localmotion_cuda_range_begin(void *state, const char *name);
void localmotion_cuda_range_end(void *state, LocalMotionProfilerRange range);

#endif
