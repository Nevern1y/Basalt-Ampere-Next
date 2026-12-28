#pragma once

#include "common.hpp"
#include "stream_copy.hpp"
#include "basalt/models/qwen4exp/prefill/prefill.hpp"
#include "basalt/models/qwen4exp/decode/mtp.hpp"
#include "basalt/core/progress.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/models/qwen4exp/geometry.hpp"
#include "basalt/kernels/cpu/pool.hpp"
#include "basalt/models/qwen4exp/decode/layer.hpp"
#include "basalt/models/qwen4exp/decode/native_head.hpp"
#include "basalt/core/peer_experts.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/memory.hpp"
#include "basalt/log.hpp"
#include <algorithm>
#include <atomic>
#include <cstring>
#include <thread>
#include <utility>
#include <vector>
#include <memory>
#include <mutex>
#include <condition_variable>
#include <cerrno>

namespace basalt::prefill {
using namespace detail;

// The experts the arena could not pin are copied into pinned buffers by these threads, ahead of the launches.  Copied
// in line by the launching thread they would leave the GPU without queued work while each memcpy runs.  Job j - a layer's
// j-th unpinned expert, in launch order - lands in host buffer j % kRing, which is free again once the DMA of job
// j - kRing (recorded by the launching thread, `issued`) is done.
struct Stager {
    // the pinned ring's depth: how far the host copies can run ahead of the DMAs of the unpinned experts' blobs
    int kRing = 32;
    // how many jobs ahead of the one being copied the OS is asked to read from the file
    static constexpr size_t kAhead = 64;
    // a job whose bytes are only in the model file (fd >= 0) is read into the buffer with pread at `off`; the others
    // are copied from `src`
    struct Job { const uint8_t* src; size_t bytes; int fd = -1; uint64_t off = 0; };
    // reader threads for the file-backed jobs: each blocks in its read, so the threads are the reads in flight
    static constexpr int kIoThreads = basalt::platform::kDefaultDiskReadConcurrency;
    std::vector<uint8_t*> buf;
    std::vector<char> pinned;
    std::vector<std::vector<uint8_t>> pageable;   // the fallback when no more RAM can be pinned
    std::vector<cudaEvent_t> dma_done;
    std::vector<Job> jobs;
    std::unique_ptr<std::atomic<int>[]> ready;
    size_t ready_cap = 0;
    // A worker joins a generation under mu, not once per expert. finish drains
    // all members before start can recycle jobs, buffers or completion flags.
    std::atomic<size_t> next{0};
    StreamProgress issued;
    uint64_t gen = 0;
    size_t active = 0;
    bool quit = false;
    std::mutex mu;
    std::condition_variable cv;
    std::vector<std::thread> threads;
    int device = -1;

    bool init(size_t blob_bytes, int nthreads) {
        cudaGetDevice(&device);
        buf.assign((size_t) kRing, nullptr);
        pinned.assign((size_t) kRing, 0);
        dma_done.assign((size_t) kRing, nullptr);
        pageable.resize(kRing);
        for (int i = 0; i < kRing; ++i) {
            pinned[i] = cudaHostAlloc((void**) &buf[i], blob_bytes, cudaHostAllocDefault) == cudaSuccess;
            if (!pinned[i]) {
                cudaGetLastError();
                pageable[(size_t) i].resize(blob_bytes);
                buf[i] = pageable[(size_t) i].data();
            }
            if (cudaEventCreateWithFlags(&dma_done[i], cudaEventDisableTiming | cudaEventBlockingSync) != cudaSuccess) return false;
        }
        for (int t = 0; t < nthreads; ++t) threads.emplace_back([this] { work(); });
        return true;
    }
    ~Stager() {
        finish();
        { std::lock_guard<std::mutex> lk(mu); quit = true; }
        cv.notify_all();
        for (auto& t : threads) t.join();
        const core::OnDevice od(device);
        for (size_t i = 0; i < dma_done.size(); ++i)
            if (dma_done[i]) cudaEventDestroy(dma_done[i]);
        for (size_t i = 0; i < buf.size(); ++i)
            if (buf[i] && i < pinned.size() && pinned[i]) cudaFreeHost(buf[i]);
    }
    void work() {
        cudaSetDevice(device);
        uint64_t seen = 0;
        for (;;) {
            {
                std::unique_lock<std::mutex> lk(mu);
                cv.wait(lk, [&] { return quit || gen != seen; });
                if (quit) return;
                seen = gen;
                if (issued.cancelled()) continue;  // finish may have drained before this thread woke
                ++active;
            }
            for (;;) {
                const size_t j = next.fetch_add(1, std::memory_order_relaxed);
                if (j >= jobs.size() || !issued.wait_for(j < (size_t) kRing ? 0 : j - kRing + 1)) break;
                const size_t b = j % kRing;
                // Wait for completion, too. For the first ring this is the previous generation's last DMA from
                // the buffer, which nothing else waits for when a chunk ends without a sync (no MTP) or the DMA
                // was a ring entry the routing skipped (an event never recorded returns at once)
                cudaEventSynchronize(dma_done[b]);
                const Job& jb = jobs[(size_t) j];
                if (jb.fd >= 0) {
                    if (!read_file(jb, buf[b])) std::memcpy(buf[b], jb.src, jb.bytes);   // the mapping as the fallback
                } else {
                    const size_t a = (size_t) j + kAhead;
                    if (a < jobs.size() && jobs[a].fd < 0) basalt::platform::advise_willneed(jobs[a].src, jobs[a].bytes);
                    std::memcpy(buf[b], jb.src, jb.bytes);
                }
                ready[j].store(1, std::memory_order_release);
                ready[j].notify_one();
                core::progress_beat();   // an expert's blob is on its way: the drive is behind us, not stopped
            }
            std::lock_guard<std::mutex> lock(mu);
            if (--active == 0) cv.notify_all();
        }
    }
    static bool read_file(const Job& jb, uint8_t* dst) {
        size_t done = 0;
        while (done < jb.bytes) {
            // One chunk per call, so a count short of the rest is normal and this loop picks up where it stopped.
            const int64_t n = basalt::platform::pread(jb.fd, dst + done, jb.bytes - done, jb.off + done);
            if (n < 0 && errno == EINTR) continue;
            if (n <= 0) return false;
            done += (size_t) n;
        }
        return true;
    }
    /// A layer's jobs; the previous layer's are finished (finish()).
    void start(std::vector<Job>&& js) {
        if (js.empty()) return;
        std::lock_guard<std::mutex> lk(mu);
        jobs = std::move(js);
        if (ready_cap < jobs.size()) {
            ready_cap = jobs.size() * 2;
            ready.reset(new std::atomic<int>[ready_cap]);
        }
        for (size_t i = 0; i < jobs.size(); ++i) ready[i].store(0, std::memory_order_relaxed);
        bool any_file = false;
        for (size_t i = 0; i < jobs.size(); ++i) {
            if (jobs[i].fd >= 0) any_file = true;
            else if (i < kAhead) basalt::platform::advise_willneed(jobs[i].src, jobs[i].bytes);
        }
        while (any_file && (int) threads.size() < kIoThreads) threads.emplace_back([this] { work(); });
        next.store(0, std::memory_order_relaxed);
        issued.reset();
        ++gen;
        cv.notify_all();
    }
    /// Job j's bytes, in a pinned buffer (waits for the copy).
    const uint8_t* wait(int j) {
        ready[(size_t) j].wait(0, std::memory_order_acquire);
        return buf[j % kRing];
    }
    /// The launching thread queued job j's DMA on `copy`: its buffer is free once that is done.
    void issued_one(int j, cudaStream_t copy) {
        cudaEventRecord(dma_done[j % kRing], copy);
        issued.publish((size_t) j + 1);
    }
    /// No job is running after this (the end of a layer, or an early return in the middle of one).
    void finish() {
        std::unique_lock<std::mutex> lock(mu);
        issued.cancel();
        cv.wait(lock, [&] { return active == 0; });
    }
};
// A stager job for the expert's blob `b`: read from the model file when that is where it lives.
inline Stager::Job make_job(core::ExpertSource& src, int64_t l, int32_t e, const uint8_t* b, size_t bytes) {
    Stager::Job j{b, bytes};
    int fd = -1;
    uint64_t off = 0;
    if (src.file_extent(l, e, fd, off)) { j.fd = fd; j.off = off; }
    return j;
}


}  // namespace basalt::prefill
