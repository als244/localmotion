#ifndef LOCALMOTION_BACKEND_MOCK_H
#define LOCALMOTION_BACKEND_MOCK_H

#include <stdint.h>

#include <localmotion/backend.h>
#include <localmotion/runtime.h>

#if defined(_WIN32)
#if defined(LOCALMOTION_BACKEND_MOCK_BUILDING)
#define LOCALMOTION_BACKEND_MOCK_API __declspec(dllexport)
#else
#define LOCALMOTION_BACKEND_MOCK_API __declspec(dllimport)
#endif
#else
#define LOCALMOTION_BACKEND_MOCK_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

/*
 * The accelerator-free backend: host memory stands in for the device, and
 * streams, events, and copies are simulated with delays on a monotonic clock.
 * A stream is a real ordered queue -- an entry behind an unsatisfied wait has
 * not happened yet, which is what a lane whose bytes do not move on a stream
 * depends on. A framework stream handle of 0 wraps its default stream.
 * It implements the backend contract like any provider, and adds the test
 * hooks below for driving streams and injecting failures.
 */

typedef struct LocalMotionMockBackend LocalMotionMockBackend;

typedef struct LocalMotionMockBackendConfig {
    uint64_t fetch_delay_nanoseconds;
    uint64_t evict_delay_nanoseconds;
    uint64_t event_delay_nanoseconds;
} LocalMotionMockBackendConfig;

/* Every operation the mock performed, in order, for failure injection. */
typedef struct LocalMotionMockBackendStatistics {
    uint64_t operation_count;
} LocalMotionMockBackendStatistics;

typedef struct LocalMotionMockRuntimeTopology {
    LocalMotionBackend backend;
    LocalMotionMemoryPoolDescription pools[2];
    LocalMotionTransferRouteDescription routes[2];
    LocalMotionRuntimeConfig runtime;
} LocalMotionMockRuntimeTopology;

/* A mock with configured delays; localmotion_backend_create() makes one with
   no delays. Either way localmotion_backend_destroy() releases it. */
LOCALMOTION_BACKEND_MOCK_API int localmotion_mock_backend_create(
    const LocalMotionMockBackendConfig *config,
    LocalMotionBackend *backend
);

/* One device pool, one pinned-host pool, and the fetch and evict routes
   between them, ready for localmotion_runtime_create(). */
LOCALMOTION_BACKEND_MOCK_API void localmotion_mock_runtime_topology(
    const LocalMotionBackend *backend,
    uint64_t execution_pool_bytes,
    uint64_t spill_pool_bytes,
    uint64_t minimum_alignment,
    uint64_t worker_poll_nanoseconds,
    LocalMotionMockRuntimeTopology *topology
);

/* Test hooks. Compute work on a stream is a delay; failures are counted in
   operations and fire once. */
LOCALMOTION_BACKEND_MOCK_API int localmotion_mock_enqueue_compute(
    const LocalMotionBackend *backend,
    LocalMotionBackendStream stream,
    uint64_t duration_nanoseconds
);
LOCALMOTION_BACKEND_MOCK_API void localmotion_mock_fail_operation(
    const LocalMotionBackend *backend,
    uint64_t operation_number
);
LOCALMOTION_BACKEND_MOCK_API void localmotion_mock_fail_next_operation(
    const LocalMotionBackend *backend
);
LOCALMOTION_BACKEND_MOCK_API void localmotion_mock_backend_statistics(
    const LocalMotionBackend *backend,
    LocalMotionMockBackendStatistics *statistics
);

#ifdef __cplusplus
}
#endif

#endif
