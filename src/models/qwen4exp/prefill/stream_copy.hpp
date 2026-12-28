#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>

namespace basalt::prefill::detail {

// Single publisher, ordered ring. Cancellation must change the word the reader
// sleeps on: notifying an unchanged atomic does not unblock atomic::wait.
class StreamProgress {
public:
    void reset() { count_.store(0, std::memory_order_relaxed); }  // after the previous readers have drained
    void publish(size_t count) {
        count_.store(count, std::memory_order_release);
        count_.notify_all();  // staging workers may be waiting for different slots
    }
    void cancel() { publish(SIZE_MAX); }
    bool cancelled() const { return count_.load(std::memory_order_acquire) == SIZE_MAX; }
    bool reached(size_t count) const { return count_.load(std::memory_order_acquire) >= count; }
    bool wait_for(size_t count) const {
        for (;;) {
            const size_t n = count_.load(std::memory_order_acquire);
            if (n >= count) return n != SIZE_MAX;
            count_.wait(n, std::memory_order_relaxed);
        }
    }
private:
    std::atomic<size_t> count_{0};
};

struct StreamEntry {
    int32_t l, e;
    const uint8_t* blob;
    int job;
    const uint8_t* pdev;
};

class PinnedCopyDecision {
public:
    template<class WaitForSlot, class RecordedLayer, class ReadyCounts>
    bool skip(const StreamEntry& entry, bool has_snapshot, bool slot_live,
              WaitForSlot wait_for_slot, RecordedLayer recorded_layer, ReadyCounts ready_counts) {
        if (!has_snapshot || entry.job >= 0 || entry.pdev != nullptr) return false;
        if (layer_ != entry.l) {
            layer_ = entry.l;
            counts_ = nullptr;
        }
        // A reused slot already depends on its previous consumer. Wait there before probing routing.
        if (!counts_ && slot_live) wait_for_slot();
        if (!counts_ && layer_ <= recorded_layer()) counts_ = ready_counts(layer_);
        return counts_ && counts_[entry.e] == 0;
    }

private:
    int32_t layer_ = -1;
    const uint32_t* counts_ = nullptr;
};

}  // namespace basalt::prefill::detail
