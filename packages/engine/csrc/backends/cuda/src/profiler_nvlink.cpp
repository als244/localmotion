// Read device-wide payload counters without resetting them or submitting GPU work.
#include <nvml.h>
#include <nvtx3/nvToolsExtCounters.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <climits>
#include <cstdint>
#include <memory>
#include <thread>

namespace {
using Clock = std::chrono::steady_clock;

struct Reading {
    Clock::time_point time;
    uint64_t tx;
    uint64_t rx;
};

nvmlReturn_t read_payload_kib(nvmlDevice_t device, Reading &reading) {
    nvmlFieldValue_t fields[2]{};
    fields[0].fieldId = NVML_FI_DEV_NVLINK_THROUGHPUT_DATA_TX;
    fields[1].fieldId = NVML_FI_DEV_NVLINK_THROUGHPUT_DATA_RX;
    fields[0].scopeId = fields[1].scopeId = UINT_MAX; // Aggregate across links.
    const auto status = nvmlDeviceGetFieldValues(device, 2, fields);
    if (status != NVML_SUCCESS) return status;
    for (const auto &field : fields) {
        if (field.nvmlReturn != NVML_SUCCESS) return field.nvmlReturn;
        if (field.valueType != NVML_VALUE_TYPE_UNSIGNED_LONG_LONG)
            return NVML_ERROR_NOT_SUPPORTED;
    }
    reading = {Clock::now(), fields[0].value.ullVal, fields[1].value.ullVal};
    return NVML_SUCCESS;
}

struct Sampler {
    nvmlDevice_t device{};
    std::atomic<bool> running{true};
    nvmlReturn_t status = NVML_SUCCESS;
    std::thread thread;

    void run(Reading previous) {
        const auto domain = nvtxDomainCreateA("LocalMotion NVLink");
        nvtxCounterAttr_t attr{};
        attr.structSize = sizeof(attr);
        attr.schemaId = NVTX_PAYLOAD_ENTRY_TYPE_DOUBLE;
        attr.scopeId = NVTX_SCOPE_CURRENT_SW_PROCESS;
        attr.name = "NVML NVLink TX (GB/s)";
        const auto tx = nvtxCounterRegister(domain, &attr);
        attr.name = "NVML NVLink RX (GB/s)";
        const auto rx = nvtxCounterRegister(domain, &attr);
        auto next = Clock::now();
        while (running.load(std::memory_order_relaxed)) {
            Reading current{};
            status = read_payload_kib(device, current);
            if (status != NVML_SUCCESS) break;
            // NVTX stamps each rate at submission. Use elapsed time between
            // completed reads and skip intervals spanning a counter reset.
            const std::chrono::duration<double> elapsed = current.time - previous.time;
            if (elapsed.count() > 0 && current.tx >= previous.tx &&
                current.rx >= previous.rx) {
                const double scale = 1024.0 / elapsed.count() / 1e9; // KiB to GB/s.
                nvtxCounterSampleFloat64(domain, tx, (current.tx - previous.tx) * scale);
                nvtxCounterSampleFloat64(domain, rx, (current.rx - previous.rx) * scale);
            }
            previous = current;
            next = std::max(next + std::chrono::milliseconds(1), Clock::now());
            std::this_thread::sleep_until(next);
        }
        nvtxDomainDestroy(domain);
    }
};
} // namespace

extern "C" __attribute__((visibility("default"))) const char *
localmotion_nvlink_start(const char *uuid, void **out) noexcept {
    auto result = nvmlInit_v2();
    if (result != NVML_SUCCESS) return nvmlErrorString(result);
    try {
        auto sampler = std::make_unique<Sampler>();
        result = nvmlDeviceGetHandleByUUID(uuid, &sampler->device);
        Reading initial{};
        if (result == NVML_SUCCESS) result = read_payload_kib(sampler->device, initial);
        if (result == NVML_SUCCESS) {
            sampler->thread = std::thread(&Sampler::run, sampler.get(), initial);
            *out = sampler.release();
            return nullptr;
        }
    } catch (...) {
        nvmlShutdown();
        return "could not start NVLink sampling thread";
    }
    nvmlShutdown();
    return nvmlErrorString(result);
}

extern "C" __attribute__((visibility("default"))) const char *
localmotion_nvlink_stop(void *handle) noexcept {
    std::unique_ptr<Sampler> sampler(static_cast<Sampler *>(handle));
    sampler->running.store(false, std::memory_order_relaxed);
    sampler->thread.join();
    nvmlShutdown();
    return sampler->status == NVML_SUCCESS ? nullptr : nvmlErrorString(sampler->status);
}
