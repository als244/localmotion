#include <localmotion/backend_mock.h>
#include <localmotion/runtime.h>

#include <stdint.h>
#include <stdio.h>

int main(void) {
    const LocalMotionMockBackendConfig mock_config = {
        .fetch_delay_nanoseconds = 1000U,
        .evict_delay_nanoseconds = 2000U,
    };
    LocalMotionBackend mock = {0};
    if (localmotion_mock_backend_create(&mock_config, &mock) != 0) {
        return 1;
    }
    LocalMotionMockRuntimeTopology topology;
    localmotion_mock_runtime_topology(&mock, 4096U, 4096U, 8U, 1000U, &topology
    );
    LocalMotionRuntime *runtime = NULL;
    if (localmotion_runtime_create(&topology.runtime, &runtime) !=
        LOCALMOTION_STATUS_OK) {
        localmotion_backend_destroy(&mock);
        return 2;
    }
    const LocalMotionTransferCalibrationConfig calibration = {
        .abi_version = LOCALMOTION_ABI_VERSION,
        .small_copy_bytes = 32U,
        .large_copy_bytes = 512U,
        .warmup_copies = 1U,
        .measured_copies = 3U,
        .provenance = LOCALMOTION_TRANSFER_PROFILE_RECALIBRATION,
    };
    if (localmotion_runtime_calibrate_transfer_capabilities(
            runtime, &calibration, NULL, 0U
        ) != LOCALMOTION_STATUS_OK) {
        fprintf(stderr, "all-route calibration failed\n");
        return 3;
    }
    LocalMotionTransferProfile measurements[4] = {0};
    uint32_t count = 0U;
    uint64_t generation = 0U;
    if (localmotion_runtime_transfer_profiles(
            runtime, measurements, 4U, &count, &generation
        ) != LOCALMOTION_STATUS_OK || count != 4U || generation != 1U) {
        fprintf(stderr, "invalid first matrix snapshot\n");
        return 4;
    }
    for (uint32_t index = 0U; index < count; ++index) {
        if (!measurements[index].available || !measurements[index].calibrated ||
            measurements[index].generation != generation ||
            (measurements[index].source_pool_id !=
                 measurements[index].destination_pool_id &&
             (measurements[index].bandwidth_bytes_per_second == 0U ||
              measurements[index].solo_bandwidth_bytes_per_second == 0U ||
              measurements[index].concurrent_bandwidth_bytes_per_second == 0U ||
              measurements[index].calibration_mode !=
                  LOCALMOTION_TRANSFER_CALIBRATION_BIDIRECTIONAL ||
              measurements[index].concurrent_route_count != 2U))) {
            fprintf(stderr, "invalid matrix cell %u\n", index);
            return 5;
        }
    }
    const LocalMotionTransferRouteKey selected = {
        .source_pool_id = 1U,
        .destination_pool_id = 0U,
    };
    if (localmotion_runtime_calibrate_transfer_capabilities(
            runtime, &calibration, &selected, 1U
        ) != LOCALMOTION_STATUS_OK ||
        localmotion_runtime_transfer_profiles(
            runtime, measurements, 4U, &count, &generation
        ) != LOCALMOTION_STATUS_OK || generation != 2U) {
        fprintf(stderr, "selected-route recalibration failed\n");
        return 6;
    }
    const uint32_t selected_index =
        selected.source_pool_id * 2U + selected.destination_pool_id;
    if (measurements[selected_index].calibration_mode !=
            LOCALMOTION_TRANSFER_CALIBRATION_SOLO ||
        measurements[selected_index].concurrent_route_count != 1U ||
        measurements[selected_index].concurrent_bandwidth_bytes_per_second != 0U ||
        measurements[selected_index].bandwidth_bytes_per_second !=
            measurements[selected_index].solo_bandwidth_bytes_per_second) {
        fprintf(stderr, "selected route did not publish a solo measurement\n");
        return 7;
    }
    localmotion_runtime_destroy(runtime);
    localmotion_backend_destroy(&mock);
    return 0;
}
