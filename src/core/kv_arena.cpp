// src/core/kv_arena.cpp - elastic VMM-backed KV pools (device or pinned host).  Read the header first.
#include "basalt/core/device_copy.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/kv_arena.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/core/vmm.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <utility>

namespace basalt::core {

KvArena::~KvArena() { close(); }

bool KvArena::open_impl(bool host_vmm, const std::vector<uint64_t>& page_bytes, int64_t pages, int64_t page_cells,
                        std::string& err, const std::vector<uint64_t>& tail_bytes) {
    close();
    if (pages <= 0 || page_cells <= 0 || page_bytes.empty()) {
        err = "KvArena: empty layout";
        return false;
    }
    if (host_vmm) {
        if ((gran_ = vmm::host_granularity()) == 0) {
            err = "KvArena: host virtual memory management is not supported on this GPU or driver";
            return false;
        }
    } else if (!vmm::supported() || (gran_ = vmm::granularity()) == 0) {
        err = "KvArena: the elastic KV needs the driver's virtual memory management, which this GPU or driver does "
              "not offer";
        return false;
    }
    pages_ = pages;
    page_cells_ = page_cells;
    host_vmm_ = host_vmm;
    cudaGetDevice(&device_);
    for (size_t i = 0; i < page_bytes.size(); ++i) {
        const uint64_t pb = page_bytes[i];
        Array a;
        a.page_bytes = pb;
        a.tail_bytes = i < tail_bytes.size() ? tail_bytes[i] : 0;
        a.reserved = (pb * (uint64_t) pages + a.tail_bytes + gran_ - 1) / gran_ * gran_;
        a.base = vmm::reserve(a.reserved);
        if (a.base == nullptr) {
            err = host_vmm ? "KvArena: cannot reserve the host address range of a KV pool"
                           : "KvArena: cannot reserve the address range of a KV pool";
            close();
            return false;
        }
        arrays_.push_back(a);
    }
    return true;
}

bool KvArena::open(const std::vector<uint64_t>& page_bytes, int64_t pages, int64_t page_cells, std::string& err,
                   const std::vector<uint64_t>& tail_bytes) {
    return open_impl(false, page_bytes, pages, page_cells, err, tail_bytes);
}

bool KvArena::open_host(const std::vector<uint64_t>& page_bytes, int64_t pages, int64_t page_cells, std::string& err,
                        const std::vector<uint64_t>& tail_bytes) {
    return open_impl(true, page_bytes, pages, page_cells, err, tail_bytes);
}

void KvArena::set_contents(size_t i, std::vector<uint8_t> bytes) {
    if (i < arrays_.size()) arrays_[i].contents = std::move(bytes);
}

void KvArena::close() {
    if (!arrays_.empty()) {
        const OnDevice on_device(device_);
        cudaDeviceSynchronize();
        for (Array& a : arrays_) {
            for (const Extent& x : a.extents) vmm::unmap(a.base + x.off, x.bytes, x.handle);
            vmm::release_range(a.base, a.reserved);
        }
    }
    arrays_.clear();
    cells_ = 0;
    pages_ = 0;
    host_vmm_ = false;
    device_ = -1;
}

uint64_t KvArena::need(const Array& a, int64_t cells) const {
    const int64_t want = cells > 0 ? cells + margin_ : 0;
    const int64_t pages = std::min<int64_t>(pages_, (want + page_cells_ - 1) / page_cells_);
    if (pages == 0) return 0;
    return std::min(a.reserved, ((uint64_t) pages * a.page_bytes + a.tail_bytes + gran_ - 1) / gran_ * gran_);
}

void KvArena::recount() {
    int64_t pages = pages_;
    for (const Array& a : arrays_)
        pages = std::min<int64_t>(pages, (int64_t) ((a.mapped() > a.tail_bytes ? a.mapped() - a.tail_bytes : 0) / a.page_bytes));
    cells_ = ring_ && pages >= pages_ ? INT64_MAX / 4 : std::max<int64_t>(pages * page_cells_ - margin_, 0);
}

uint64_t KvArena::mapped_bytes() const {
    uint64_t b = 0;
    for (const Array& a : arrays_) b += a.mapped();
    return b;
}

uint64_t KvArena::bytes_for(int64_t cells) const {
    uint64_t b = 0;
    for (const Array& a : arrays_) b += need(a, cells);
    return b;
}

uint64_t KvArena::grow_bytes(int64_t cells) const {
    uint64_t b = 0;
    for (const Array& a : arrays_) b += std::max(need(a, cells), a.mapped()) - a.mapped();
    return b;
}

bool KvArena::map(int64_t cells, std::string& err) {
    const OnDevice on_device(device_);
    std::vector<size_t> prev_extents;
    if (host_vmm_) {
        prev_extents.reserve(arrays_.size());
        for (const Array& a : arrays_) prev_extents.push_back(a.extents.size());
    }
    bool any = false;
    for (Array& a : arrays_) {
        const uint64_t want = need(a, cells);
        for (uint64_t at = a.mapped(); at < want; at = a.mapped()) {
            // this mapping ends at the first grid line past `at`; lines finer than a page are a page apart
            uint64_t end = want;
            const int64_t step = extent_cells_ > 0 ? std::max(extent_cells_, page_cells_) : 0;
            for (int64_t c = step; c > 0 && c < max_cells(); c += step)
                if (need(a, c) > at) { end = std::min(end, need(a, c)); break; }
            uint64_t span = end - at;
            if (host_vmm_) {
                if (span > vmm::kHostPieceBytes) span = vmm::kHostPieceBytes;
                const unsigned long long h = vmm::map_host(a.base + at, span);
                if (h == 0) {
                    (void) cudaGetLastError();
                    for (size_t k = 0; k < arrays_.size(); ++k) {
                        Array& ak = arrays_[k];
                        while (ak.extents.size() > prev_extents[k]) {
                            const Extent x = ak.extents.back();
                            vmm::unmap(ak.base + x.off, x.bytes, x.handle);
                            ak.extents.pop_back();
                        }
                    }
                    recount();
                    err = std::string(kKvNoHostRam) + " (" + std::to_string(span >> 20) + " MiB wanted)";
                    return false;
                }
                a.extents.push_back({at, span, h});
                const uint64_t have = at < a.contents.size() ? std::min<uint64_t>(span, a.contents.size() - at) : 0;
                std::memset(a.base + at, 0, (size_t) span);
                if (have > 0) std::memcpy(a.base + at, a.contents.data() + at, (size_t) have);
                any = true;
                continue;
            }
            const unsigned long long h = vmm::map(a.base + at, span);
            if (h == 0) {
                (void) cudaGetLastError();
                recount();
                size_t fb = 0, tb = 0;
                (void) basalt::core::gpu_mem_info(&fb, &tb);
                err = std::string(kKvNoVram) + " (" + std::to_string(fb >> 20) + " MiB free, " +
                      std::to_string(span >> 20) + " MiB wanted)";
                return false;
            }
            a.extents.push_back({at, span, h});
            const uint64_t have = at < a.contents.size() ? std::min<uint64_t>(span, a.contents.size() - at) : 0;
            if (cudaMemset(a.base + at, 0, (size_t) span) != cudaSuccess ||
                (have > 0 && basalt::core::device_copy(a.base + at, a.contents.data() + at, (size_t) have, cudaMemcpyHostToDevice) != cudaSuccess)) {
                recount();
                err = std::string("zeroing new KV pages failed: ") + cudaGetErrorString(cudaGetLastError());
                return false;
            }
            any = true;
        }
    }
    recount();
    // the zeroing is ordered before work on any stream that follows
    if (!host_vmm_ && any && cudaDeviceSynchronize() != cudaSuccess) {
        err = std::string("zeroing new KV pages failed: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    return true;
}

bool KvArena::unmap(int64_t cells, std::string& err) {
    const OnDevice on_device(device_);
    bool synced = false;
    for (Array& a : arrays_) {
        const uint64_t want = need(a, cells);
        while (!a.extents.empty() && a.extents.back().off >= want) {
            if (!synced) {
                if (cudaDeviceSynchronize() != cudaSuccess) {
                    err = std::string("the device failed before the KV pools shrank: ") +
                          cudaGetErrorString(cudaGetLastError());
                    return false;
                }
                synced = true;
            }
            const Extent x = a.extents.back();
            if (!vmm::unmap(a.base + x.off, x.bytes, x.handle)) {
                recount();
                err = "the driver refused to release a KV pool mapping";
                return false;
            }
            a.extents.pop_back();
        }
    }
    recount();
    return true;
}

}  // namespace basalt::core
