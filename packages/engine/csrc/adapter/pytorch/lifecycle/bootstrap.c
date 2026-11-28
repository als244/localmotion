#include "internal.h"
#include "../failure/internal.h"

#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>

/* Registered with on_exit once, on the first bootstrap of the process. */
static uint8_t process_exit_registered;

static int bootstrap_config_is_valid(
    const LocalMotionPytorchAdapterConfig *config
) {
    if (config == NULL ||
        config->abi_version != LOCALMOTION_PYTORCH_ADAPTER_ABI_VERSION ||
        config->backend_library == NULL || config->backend_library[0] == '\0' ||
        config->device_ordinal < 0 || config->device_budget_bytes == 0U ||
        (config->physical_limit_bytes == 0U &&
            config->unattributed_reservation_bytes != 0U) ||
        config->external_headroom_bytes >= config->device_budget_bytes ||
        config->external_baseline_bytes >=
            config->device_budget_bytes - config->external_headroom_bytes ||
        config->reject_overbudget > 1U || config->disable_numa_binding > 1U ||
        config->pools == NULL || config->pool_count == 0U ||
        config->allocator_pool_id >= config->pool_count ||
        (config->routes == NULL && config->route_count != 0U)) {
        return 0;
    }
    uint32_t device_pool_count = 0U;
    for (uint32_t index = 0U; index < config->pool_count; ++index) {
        const LocalMotionPytorchPoolConfig *pool = &config->pools[index];
        /*
         * Nothing here judges the kind. Which kinds exist is what the loaded
         * libraries say, and the runtime's lookup is the one place that knows
         * -- a bound check here would have to be widened for every kind added,
         * and until it was it would refuse a pool the runtime could serve
         * perfectly, before anything that could explain why.
         */
        if (pool->pool_id != index) {
            return 0;
        }
        if (pool->kind == LOCALMOTION_POOL_DEVICE) {
            ++device_pool_count;
            if (index != config->allocator_pool_id) {
                return 0;
            }
        } else if (pool->capacity_bytes == 0U) {
            return 0;
        }
    }
    if (device_pool_count != 1U) {
        return 0;
    }
    for (uint32_t index = 0U; index < config->route_count; ++index) {
        const LocalMotionPytorchRouteConfig *route = &config->routes[index];
        if (route->route_id != index || route->name == NULL ||
            route->source_pool_id >= config->pool_count ||
            route->destination_pool_id >= config->pool_count ||
            route->source_pool_id == route->destination_pool_id) {
            return 0;
        }
        const uint8_t source_kind =
            config->pools[route->source_pool_id].kind;
        const uint8_t destination_kind =
            config->pools[route->destination_pool_id].kind;
        if (source_kind == destination_kind) {
            return 0;
        }
    }
    return 1;
}

static uint64_t effective_limit(
    const LocalMotionPytorchAdapterConfig *config,
    const LocalMotionBackendPhysicalMemory *physical
) {
    uint64_t limit = config->device_budget_bytes;
    if (config->physical_limit_bytes != 0U) {
        const uint64_t available = physical->device_total_bytes -
            physical->device_used_bytes + physical->process_bytes;
        const uint64_t current = available > config->unattributed_reservation_bytes
            ? available - config->unattributed_reservation_bytes : 0U;
        if (current < limit) limit = current;
        if (config->physical_limit_bytes < limit)
            limit = config->physical_limit_bytes;
    }
    return limit;
}

/* Reserve the larger of the observed cold process and the mature external
   footprint, plus headroom. Align the usable pool to the backend's contract,
   not an assumed physical page size: discarding a partial page can remove
   storage that offline admission counted. Driver allocation padding remains
   visible to the physical ledger and consumes external headroom. */
static uint64_t allocator_pool_bytes(
    const LocalMotionPytorchAdapterConfig *config,
    const LocalMotionBackendPhysicalMemory *physical,
    uint64_t alignment
) {
    const uint64_t limit = effective_limit(config, physical);
    const uint64_t baseline = physical->process_bytes >
        config->external_baseline_bytes
        ? physical->process_bytes : config->external_baseline_bytes;
    if (config->device_budget_bytes > physical->device_total_bytes ||
        config->external_headroom_bytes >= limit ||
        baseline >= limit - config->external_headroom_bytes) {
        return 0U;
    }
    const uint64_t available = limit -
        baseline - config->external_headroom_bytes;
    return available - available % alignment;
}

static LocalMotionStatus build_runtime_topology(
    const LocalMotionPytorchAdapterConfig *config,
    const LocalMotionBackend *backend,
    const LocalMotionBackendCapabilities *capabilities,
    const LocalMotionPytorchLoadedLibrary *libraries,
    uint64_t allocator_pool_bytes,
    LocalMotionRuntime **runtime
) {
    LocalMotionMemoryPoolDescription *pools = calloc(
        config->pool_count, sizeof(*pools)
    );
    LocalMotionTransferRouteDescription *routes = config->route_count == 0U
        ? NULL : calloc(config->route_count, sizeof(*routes));
    if (pools == NULL || (config->route_count != 0U && routes == NULL)) {
        free(routes);
        free(pools);
        return LOCALMOTION_STATUS_INTERNAL_FAILURE;
    }
    for (uint32_t index = 0U; index < config->pool_count; ++index) {
        const LocalMotionPytorchPoolConfig *source = &config->pools[index];
        const int is_device = source->kind == LOCALMOTION_POOL_DEVICE;
        pools[index] = (LocalMotionMemoryPoolDescription){
            .pool_id = index,
            .kind = source->kind,
            .capacity_bytes = is_device
                ? allocator_pool_bytes : source->capacity_bytes,
            .minimum_alignment = is_device
                ? capabilities->minimum_alignment : 1U,
            .configuration = source->configuration,
        };
    }
    for (uint32_t index = 0U; index < config->route_count; ++index) {
        const LocalMotionPytorchRouteConfig *source = &config->routes[index];
        routes[index] = (LocalMotionTransferRouteDescription){
            .route_id = index,
            .name = source->name,
            .source_pool_id = source->source_pool_id,
            .destination_pool_id = source->destination_pool_id,
        };
    }
    LocalMotionPoolMemoryDescription *pool_memory = NULL;
    LocalMotionLaneDescription *lanes = NULL;
    uint32_t pool_memory_count = 0U;
    uint32_t lane_count = 0U;
    LocalMotionStatus status = localmotion_pytorch_library_entries(
        libraries, config->library_count, &pool_memory, &pool_memory_count,
        &lanes, &lane_count
    );
    if (status == LOCALMOTION_STATUS_OK) {
        const LocalMotionRuntimeConfig runtime_config = {
            .abi_version = LOCALMOTION_ABI_VERSION,
            .backend = backend,
            .pools = pools,
            .pool_count = config->pool_count,
            .routes = routes,
            .route_count = config->route_count,
            .lanes = lanes,
            .lane_count = lane_count,
            .pool_memory = pool_memory,
            .pool_memory_count = pool_memory_count,
            .worker_poll_nanoseconds = config->worker_poll_nanoseconds,
            .disable_numa_binding = config->disable_numa_binding,
        };
        status = localmotion_runtime_create(&runtime_config, runtime);
    }
    /* The runtime copied both lists; the libraries they point into stay open,
       which is what a pool's release and a lane's destroy need at close. */
    free(lanes);
    free(pool_memory);
    free(routes);
    free(pools);
    return status;
}

/* Size the pool against what the device holds now, and create the runtime
   over it. */
static LocalMotionStatus create_runtime(
    const LocalMotionPytorchAdapterConfig *config,
    const LocalMotionBackend *backend,
    const LocalMotionPytorchLoadedLibrary *libraries,
    LocalMotionBackendPhysicalMemory *baseline,
    uint64_t *pool_bytes,
    LocalMotionRuntime **runtime
) {
    LocalMotionBackendCapabilities capabilities = {0};
    if (backend->capabilities(backend->state, &capabilities) != 0 ||
        capabilities.minimum_alignment == 0U ||
        backend->physical_memory(backend->state, baseline) != 0) {
        return LOCALMOTION_STATUS_BACKEND_FAILURE;
    }
    if (baseline->process_bytes > baseline->device_used_bytes ||
        baseline->device_used_bytes > baseline->device_total_bytes ||
        baseline->device_total_bytes == 0U) {
        return LOCALMOTION_STATUS_BACKEND_FAILURE;
    }
    *pool_bytes = allocator_pool_bytes(
        config, baseline, capabilities.minimum_alignment
    );
    if (*pool_bytes == 0U) {
        /* The device is usually far from full here: the budget less what the
           process already holds, mostly its accelerator context, and less the
           headroom leaves no pool. Latch those numbers against the allocator
           pool, so the refusal can say so instead of reading as "out of
           memory". */
        pthread_mutex_lock(&adapter.mutex);
        if (adapter.failure.status == LOCALMOTION_STATUS_OK) {
            localmotion_pytorch_failure_latch_physical_locked(
                LOCALMOTION_STATUS_OUT_OF_MEMORY,
                baseline->process_bytes,
                effective_limit(config, baseline)
            );
            adapter.failure.runtime.pool_id = config->allocator_pool_id;
        }
        pthread_mutex_unlock(&adapter.mutex);
        return LOCALMOTION_STATUS_OUT_OF_MEMORY;
    }
    return build_runtime_topology(
        config, backend, &capabilities, libraries, *pool_bytes, runtime
    );
}

/* The pools exist now; the process must still fit the budget.
 *
 * A refusal here is a policy refusal and not a device failure: the device may have
 * most of its memory free and the process still have passed the cap the caller
 * declared. The two numbers that decide it are latched so the caller is told which
 * it was, because a bare status reads as "the device is full" when it means "your
 * budget is smaller than what this process now holds".
 *
 * Failing to read the memory at all is a backend failure rather than a refusal; the
 * two were reported identically before, which made an unreadable device look like an
 * exhausted one. */
static LocalMotionStatus confirm_budget(
    const LocalMotionPytorchAdapterConfig *config,
    const LocalMotionBackend *backend,
    LocalMotionBackendPhysicalMemory *bootstrapped
) {
    if (backend->physical_memory(backend->state, bootstrapped) != 0) {
        return LOCALMOTION_STATUS_BACKEND_FAILURE;
    }
    if (bootstrapped->process_bytes <= config->device_budget_bytes) {
        return LOCALMOTION_STATUS_OK;
    }
    if (config->reject_overbudget == 0U) {
        /* Enforcement is independent of the headroom used to size the pool.
           Keep measuring and reporting memory when overruns are allowed. */
        (void)fprintf(
            stderr,
            "LocalMotion: the process holds %llu bytes on device %d against a "
            "declared execution budget of %llu, exceeding it by %llu. "
            "reject_overbudget is false, so the budget is reported and not "
            "enforced.\n",
            (unsigned long long)bootstrapped->process_bytes,
            config->device_ordinal,
            (unsigned long long)config->device_budget_bytes,
            (unsigned long long)(
                bootstrapped->process_bytes - config->device_budget_bytes
            )
        );
        (void)fflush(stderr);
        return LOCALMOTION_STATUS_OK;
    }
    pthread_mutex_lock(&adapter.mutex);
    localmotion_pytorch_failure_latch_physical_locked(
        LOCALMOTION_STATUS_OUT_OF_MEMORY,
        bootstrapped->process_bytes,
        config->device_budget_bytes
    );
    pthread_mutex_unlock(&adapter.mutex);
    return LOCALMOTION_STATUS_OUT_OF_MEMORY;
}

/* Everything the rest of the adapter reads, written under the lock, with the
   runtime published last so a reader that sees it sees all of it. */
static LocalMotionStatus publish(
    const LocalMotionPytorchAdapterConfig *config,
    const LocalMotionPytorchLoadedBackend *backend,
    LocalMotionPytorchLoadedLibrary *libraries,
    LocalMotionRuntime *runtime,
    const LocalMotionBackendPhysicalMemory *baseline,
    const LocalMotionBackendPhysicalMemory *bootstrapped,
    uint64_t pool_bytes
) {
    pthread_mutex_lock(&adapter.mutex);
    if (adapter.runtime != NULL) {
        pthread_mutex_unlock(&adapter.mutex);
        return LOCALMOTION_STATUS_INVALID_STATE;
    }
    if (!process_exit_registered) {
        if (on_exit(localmotion_pytorch_process_exit, NULL) != 0) {
            pthread_mutex_unlock(&adapter.mutex);
            return LOCALMOTION_STATUS_INTERNAL_FAILURE;
        }
        process_exit_registered = 1U;
    }
    adapter.backend = *backend;
    adapter.libraries = libraries;
    adapter.library_count = config->library_count;
    adapter.runtime = runtime;
    adapter.bootstrapped = 1U;
    adapter.closed = 0U;
    adapter.device_ordinal = config->device_ordinal;
    adapter.allocator_pool_id = config->allocator_pool_id;
    adapter.admission = (LocalMotionPytorchPhysicalAdmission){
        .abi_version = LOCALMOTION_PYTORCH_ADAPTER_ABI_VERSION,
        .device_ordinal = config->device_ordinal,
        .device_budget_bytes = config->device_budget_bytes,
        .baseline_bytes = baseline->process_bytes,
        .external_headroom_bytes = config->external_headroom_bytes,
        .reject_overbudget = config->reject_overbudget,
        .reserved_baseline_bytes = baseline->process_bytes >
            config->external_baseline_bytes
            ? baseline->process_bytes : config->external_baseline_bytes,
        .allocator_pool_id = config->allocator_pool_id,
        .pool_count = config->pool_count,
        .allocator_pool_bytes = pool_bytes,
        .bootstrap_process_bytes = bootstrapped->process_bytes,
        .device_used_bytes = bootstrapped->device_used_bytes,
        .device_total_bytes = bootstrapped->device_total_bytes,
        .physical_limit_bytes = config->physical_limit_bytes,
        .unattributed_reservation_bytes = config->unattributed_reservation_bytes,
        .available_process_bytes = baseline->device_total_bytes -
            baseline->device_used_bytes + baseline->process_bytes,
        .effective_limit_bytes = effective_limit(config, baseline),
    };
    adapter.physical_checks = 1U;
    adapter.peak_process_physical_bytes = bootstrapped->process_bytes;
    adapter.observed_external_high_water_bytes =
        bootstrapped->process_bytes > baseline->process_bytes + pool_bytes
        ? bootstrapped->process_bytes - baseline->process_bytes - pool_bytes
        : 0U;
    adapter.physical_budget_sealed = 0U;
    localmotion_pytorch_failure_clear_locked(config->device_ordinal);
    atomic_store_explicit(
        &adapter.published_device_ordinal,
        config->device_ordinal,
        memory_order_relaxed
    );
    atomic_store_explicit(
        &adapter.published_allocator_pool_id,
        config->allocator_pool_id,
        memory_order_relaxed
    );
    atomic_store_explicit(
        &adapter.published_runtime, runtime, memory_order_release
    );
    pthread_mutex_unlock(&adapter.mutex);
    return LOCALMOTION_STATUS_OK;
}

LocalMotionStatus localmotion_pytorch_allocator_bootstrap(
    const LocalMotionPytorchAdapterConfig *config
) {
    if (!bootstrap_config_is_valid(config)) {
        return LOCALMOTION_STATUS_INVALID_ARGUMENT;
    }
    pthread_mutex_lock(&adapter.mutex);
    const int bootstrapped_already = adapter.bootstrapped;
    pthread_mutex_unlock(&adapter.mutex);
    if (bootstrapped_already) {
        return LOCALMOTION_STATUS_INVALID_STATE;
    }
    LocalMotionPytorchLoadedBackend backend = {0};
    LocalMotionStatus status = localmotion_pytorch_backend_load(
        config->backend_library, config->device_ordinal, &backend
    );
    if (status != LOCALMOTION_STATUS_OK) {
        return status;
    }
    LocalMotionPytorchLoadedLibrary *libraries = NULL;
    status = localmotion_pytorch_libraries_load(
        config->libraries, config->library_count, &libraries
    );
    if (status != LOCALMOTION_STATUS_OK) {
        localmotion_pytorch_backend_unload(&backend);
        return status;
    }
    LocalMotionBackendPhysicalMemory baseline = {0};
    LocalMotionBackendPhysicalMemory bootstrapped = {0};
    uint64_t pool_bytes = 0U;
    LocalMotionRuntime *runtime = NULL;
    status = create_runtime(
        config, &backend.table, libraries, &baseline, &pool_bytes, &runtime
    );
    if (status == LOCALMOTION_STATUS_OK) {
        status = confirm_budget(config, &backend.table, &bootstrapped);
    }
    if (status == LOCALMOTION_STATUS_OK) {
        status = publish(
            config, &backend, libraries, runtime, &baseline, &bootstrapped,
            pool_bytes
        );
    }
    if (status != LOCALMOTION_STATUS_OK) {
        /* Reverse of the order above: the runtime's pools and lanes call into
           the libraries as they close, so those go last. */
        if (runtime != NULL) {
            localmotion_runtime_destroy(runtime);
        }
        localmotion_pytorch_libraries_unload(libraries, config->library_count);
        free(libraries);
        localmotion_pytorch_backend_unload(&backend);
    }
    return status;
}
