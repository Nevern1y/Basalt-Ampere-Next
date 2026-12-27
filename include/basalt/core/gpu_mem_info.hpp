// include/basalt/core/gpu_mem_info.hpp - the current device's free and total memory, as a plan may spend it.
//
// Header-only, like device_copy.hpp; the host's available memory comes from `platform`.
#pragma once

#include "basalt/core/device_copy.hpp"
#include "basalt/platform/dynlib.hpp"
#include "basalt/platform/memory.hpp"
#include "basalt/platform/system.hpp"

#include <cuda_runtime_api.h>

#include <algorithm>
#include <cstddef>
#include <string>

namespace basalt::core {

/// Whether the current device is an integrated GPU (cudaDevAttrIntegrated); false when the runtime cannot say.
inline bool current_device_integrated() {
    if (!any_integrated_device()) return false;
    int d = 0, integrated = 0;
    if (cudaGetDevice(&d) != cudaSuccess || cudaDeviceGetAttribute(&integrated, cudaDevAttrIntegrated, d) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    return integrated != 0;
}

/// The current device's memory as NVML reports it; false where NVML gives it no size.
inline bool nvml_device_memory(size_t& free_bytes, size_t& total_bytes) {
    static const basalt::platform::DynLib lib = basalt::platform::DynLib::open_nvml();
    static const auto init = lib.sym<int (*)()>("nvmlInit_v2");
    static const bool ready = init != nullptr && init() == 0;
    const auto by_bus = lib.sym<int (*)(const char*, void**)>("nvmlDeviceGetHandleByPciBusId_v2");
    const auto mem = lib.sym<int (*)(void*, unsigned long long*)>("nvmlDeviceGetMemoryInfo");
    int d = 0;
    char bus[32] = {};
    void* h = nullptr;
    unsigned long long m[3] = {};   // nvmlMemory_t: total, free, used
    if (!ready || !by_bus || !mem || cudaGetDevice(&d) != cudaSuccess || cudaDeviceGetPCIBusId(bus, (int) sizeof bus, d) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    if (by_bus(bus, &h) != 0 || mem(h, m) != 0 || m[0] == 0) return false;
    total_bytes = (size_t) m[0];
    free_bytes = (size_t) m[1];
    return true;
}

/// cudaMemGetInfo, with an integrated GPU's free memory as the host's MemAvailable (at most the total).
///
/// An integrated GPU's memory is the machine's. Its driver reports MemFree as free, so the page cache counts as
/// used: right after a large download or file read it reports little free while most of the memory is available, and
/// every plan refuses. Its allocations take page cache back on demand, so MemAvailable is what a plan can spend.
///
/// A discrete card is reported as the runtime reports it.  Upstream's NVML reading for a driver that pages device
/// memory out to system memory (04702735) is deliberately not taken here: on a WDDM desktop the NVML-minus-runtime
/// gap IS that fallback - an allocation in it succeeds but pages - so a plan that spends it under-spills the
/// experts by exactly the gap and then fails its own pool check once the card is truly full.  The models keep the
/// driver's room beside the plan (`driver_floor`, --vram-reserve-mib); the card's spendable bytes are the runtime's.
///
/// An integrated GPU with a carve-out of its own, which the OS does not see, has its size in NVML: cudaMemGetInfo adds
/// a shared segment of the OS's RAM to it and leaves out what the virtual memory API maps, so each figure is at most NVML's.
inline cudaError_t gpu_mem_info(size_t* free_bytes, size_t* total_bytes) {
    const cudaError_t e = cudaMemGetInfo(free_bytes, total_bytes);
    if (e != cudaSuccess || !current_device_integrated()) return e;
    size_t own_free = 0, own_total = 0;
    if (nvml_device_memory(own_free, own_total)) {
        *total_bytes = std::min(*total_bytes, own_total);
        *free_bytes = std::min({*free_bytes, own_free, *total_bytes});
        return e;
    }
    *free_bytes = std::min(*total_bytes, std::max<size_t>(*free_bytes, (size_t) basalt::platform::available_memory()));
    return e;
}

/// Pure cap helper shared across adapters and CPU unit tests.
inline uint64_t gpu_budget_cap(size_t cuda_free, uint64_t wddm_local, uint64_t physical_free = UINT64_MAX) noexcept {
    return std::min<uint64_t>({cuda_free, wddm_local, physical_free});
}

/// Snapshot of device memory availability as a planner or adapter may safely spend it.
struct GpuBudget {
    size_t cuda_free = 0;
    size_t total = 0;
    uint64_t wddm_local = UINT64_MAX;
    uint64_t physical_free = UINT64_MAX;
    uint64_t spendable = 0;
};

/// Spendable VRAM on the current device: on Windows WDDM (`kBoundHostRegistration`), capped by the adapter's
/// DXGI local segment budget so allocations stay inside physical VRAM rather than paging to shared system RAM.
inline uint64_t gpu_spendable_room(size_t cuda_free, uint64_t* wddm_local_out = nullptr) {
    uint64_t wddm = UINT64_MAX;
    if constexpr (basalt::platform::kBoundHostRegistration) {
        cudaDeviceProp prop{};
        int dev = 0;
        uint64_t room = 0;
        std::string note;
        if (cudaGetDevice(&dev) == cudaSuccess && cudaGetDeviceProperties(&prop, dev) == cudaSuccess &&
            basalt::platform::pin_budget(room, note, prop.luid, prop.luidDeviceNodeMask, false, true)) {
            wddm = room;
        }
    }
    if (wddm_local_out != nullptr) *wddm_local_out = wddm;
    return gpu_budget_cap(cuda_free, wddm);
}

/// Unified spendable VRAM query: combines `gpu_mem_info` (iGPU MemAvailable / NVML cap) with
/// `gpu_spendable_room` (Windows WDDM DXGI local segment budget).
inline cudaError_t gpu_spendable_mem_info(size_t* spendable_free, size_t* total_bytes = nullptr,
                                          uint64_t* wddm_local_out = nullptr) {
    size_t raw_free = 0, total = 0;
    const cudaError_t e = gpu_mem_info(&raw_free, &total);
    if (e != cudaSuccess) return e;
    const uint64_t room = gpu_spendable_room(raw_free, wddm_local_out);
    if (spendable_free != nullptr) *spendable_free = (size_t) room;
    if (total_bytes != nullptr) *total_bytes = total;
    return e;
}

/// Cold placement only. A paging driver's initial per-process budget can include memory still held by the
/// desktop, then contract during the load. NVML may lower the ceiling, never grant extra room over CUDA/DXGI.
inline GpuBudget gpu_placement_budget() {
    GpuBudget b;
    if (gpu_mem_info(&b.cuda_free, &b.total) != cudaSuccess) return {};
    b.spendable = gpu_spendable_room(b.cuda_free, &b.wddm_local);
    if (platform::gpu_memory_pages() && !current_device_integrated()) {
        size_t physical = 0, capacity = 0;
        if (nvml_device_memory(physical, capacity)) {
            b.physical_free = physical;
            b.spendable = gpu_budget_cap(b.cuda_free, b.wddm_local, physical);
        }
    }
    return b;
}

/// Returns whether `bytes` fit in spendable VRAM; never refuses when the runtime cannot report free memory.
inline bool gpu_room_for(size_t bytes) {
    size_t free_b = 0, total_b = 0;
    return gpu_spendable_mem_info(&free_b, &total_b) != cudaSuccess || free_b >= bytes;
}

}  // namespace basalt::core
