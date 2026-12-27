// src/models/inkling2/copy_reserve.cpp - elastic expert-copy reserves, VRAM lending, and rollback for Inkling 2.
#include "basalt/core/device_copy.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/core/phase_budget.hpp"
#include "basalt/core/vmm.hpp"
#include "basalt/log.hpp"
#include "models/inkling2/copy_heat.hpp"
#include "models/inkling2/model.hpp"
#include "models/inkling2/plan_charge.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <string>
#include <utility>
#include <vector>

namespace basalt::models::inkling2 {
namespace {
constexpr uint64_t kGiB = 1ull << 30;
constexpr uint64_t kMiB = 1ull << 20;
constexpr uint64_t kCardSpare = 1024 * kMiB;
// with --vram-reserve-mib: what loads after the copies are placed (kernels at their first launch, the windows' graphs),
// kept free beside the reserve until that much has loaded
constexpr uint64_t kLateRoom = 256 * kMiB;

// A log line that cannot be written (out of host memory) is left out: the placement step it reports stands.
template <class F>
void quiet(F&& f) noexcept {
    try {
        f();
    } catch (...) {
    }
}
}  // namespace

bool InklingModel::copy_range() {
    if (copies_va_) return true;
    const uint64_t gran = core::vmm::granularity();
    if (spill_.ram.empty() || !gran) return false;
    std::vector<uint64_t> strides;
    for (const auto& [l, e] : spill_.ram) strides.push_back(layers_[(size_t) l].expert_stride);
    copy_lay_.gran = gran;
    copy_reserved_ = copy_layout(strides, gran).bytes();
    copy_slots_.reserve(strides.size());
    copy_lay_.at.reserve(strides.size());
    copy_lay_.end.reserve(strides.size());
    copies_va_ = core::vmm::reserve(copy_reserved_);
    return copies_va_ != nullptr;
}

// The granules past the last copy go back to the driver. One that could not be unmapped (or whose handle could not be
// released) leaves the range in an unknown state: it stays tracked for the end, and the engine stops (wedge).
bool InklingModel::trim_copies() {
    const uint64_t gran = copy_lay_.gran, keep = copy_lay_.pages(promoted());
    while (copy_maps_.size() > keep) {
        if (!core::vmm::unmap(copies_va_ + (copy_maps_.size() - 1) * gran, gran, copy_maps_.back())) {
            copies_retired_ = true;
            wedge();
            basalt::log::error("basalt inkling2", "a granule of the expert copies could not be released; restart the engine");
            return false;
        }
        copy_maps_.pop_back();
        room_ += (int64_t) gran;
    }
    return true;
}

uint64_t InklingModel::late_room() const { return spare_ ? kLateRoom : 0; }

model::Result InklingModel::settle_start() {
    if (!loaded_ || start_settled_ || wedged()) return {};
    const bool recount = copies() && !lent_ && !copies_retired_ && loaned() == 0;
    if (!recount && !spare_) {
        start_settled_ = true;
        return {};
    }
    size_t free_b = 0, total_b = 0;
    if (basalt::core::gpu_mem_info(&free_b, &total_b) != cudaSuccess) {   // the count stays as it was
        (void) cudaGetLastError();
        return {model::Status::Error, "inkling2: the card's free memory could not be read after the server took its buffers"};
    }
    uint64_t free_now = basalt::core::gpu_spendable_room(free_b);
    if (recount) {
        const int64_t before = card_copies();
        room_ = (int64_t) free_now;
        if (!give_back(held_free(kCardSpare) + late_room(), [&] { return room(); }, [&] { return promoted(); },
                       [&](uint64_t bytes, uint64_t& freed) { return demote(bytes, freed); })) {
            log_copy_change("serving start failed", before);
            return {model::Status::Error, "inkling2: expert copies could not go back to RAM for the server's buffers"};
        }
        log_copy_change("serving start", before, 0, true);
        free_now = room();
    }
    if (spare_ && free_now < spare_)
        return {model::Status::Error, "inkling2: --vram-reserve-mib " + std::to_string(spare_ / kMiB) +
                                          " MiB cannot be met beside the server's buffers: only " + std::to_string(free_now / kMiB) +
                                          " MiB free; lower --max-context or --spec, or use a bigger card"};
    start_settled_ = true;   // only a start that succeeded: a failed one reads the card again when called again
    return {};
}

void InklingModel::sync_room() {
    size_t free_b = 0, total_b = 0;
    room_ = basalt::core::gpu_mem_info(&free_b, &total_b) == cudaSuccess
                ? (int64_t) basalt::core::gpu_spendable_room(free_b)
                : 0;
}

std::vector<size_t> InklingModel::copy_candidates() const {
    const size_t ne = geo().n_expert;
    std::vector<size_t> pairs;
    for (const auto& [l, e] : spill_.ram) {
        const size_t pair = (size_t) l * ne + e;
        if (!copy_[pair]) pairs.push_back(pair);
    }
    return pairs;
}

void InklingModel::learn(const std::vector<uint32_t>& lookups, int64_t rows) { heat_.learn(lookups, rows); }

uint64_t InklingModel::copy_stride(size_t pair) const {
    return layers_[pair / (size_t) geo().n_expert].expert_stride;
}

const uint8_t* InklingModel::copy_source(size_t pair) const {
    const size_t ne = geo().n_expert, l = pair / ne, e = pair % ne;
    const LayerWeights& w = layers_[l];
    if (peer_held((int) l, (int) e)) return peer_->slot_ptr(peer_slot_[pair]);
    const int slot = spill_.slot[l][e] - (geo().n_expert - w.n_spill);
    return w.spill_host + (uint64_t) slot * w.expert_stride;
}

bool InklingModel::join_placement() {
    if (wedged()) return false;
    // every reader of the tables and copies (the sessions' streams, the CPU experts' merge, the loan's uploads) is done
    if (cudaDeviceSynchronize() == cudaSuccess) return true;
    wedge();
    basalt::log::error("basalt inkling2", "expert copy placement could not be confirmed; restart the engine");
    return false;
}

bool InklingModel::publish_copy(size_t pair, const void* ptr) {
    const size_t ne = geo().n_expert, l = pair / ne, e = pair % ne;
    const unsigned long long addr = ptr ? (unsigned long long) ptr : 0;
    if (basalt::core::device_copy(layers_[l].blob_table + e, &addr, sizeof(addr), cudaMemcpyHostToDevice) == cudaSuccess) return true;
    wedge();
    basalt::log::error("basalt inkling2", "an expert copy table update failed; restart the engine");
    return false;
}

uint64_t InklingModel::promote(uint64_t keep_free) {
    if (copies_retired_ || wedged() || (size_t) promoted() == spill_.ram.size()) return 0;
    return promote_pairs(by_score_desc(heat_, copy_candidates()), keep_free + late_room());
}

uint64_t InklingModel::copy_room_wanted(uint64_t keep_free) const {
    if (!copies() || lent_ || copies_retired_ || wedged()) return 0;
    // Count the pages still missing, not a new granule on every consultation. The entire
    // range is already sized for all RAM experts; prompt-loaned copies have separate backing.
    uint64_t growth = 0;
    if (copies_va_ && !loaned()) {
        growth = copy_reserved_ - copy_maps_.size() * copy_lay_.gran;
    } else {
        const auto ne = (size_t) geo().n_expert;
        uint64_t end = copy_lay_.end.empty() ? 0 : copy_lay_.end.back();
        for (const auto& [l, e] : spill_.ram) {
            const size_t pair = (size_t) l * ne + e;
            if (!copy_[pair]) end = CopyLayout::aligned(end) + copy_stride(pair);
        }
        growth = copy_lay_.growth(end);
    }
    return core::PhaseBudget{room(), keep_free}.shortfall(growth + late_room());
}

uint64_t InklingModel::promote_pairs(const std::vector<size_t>& pairs, uint64_t keep_free) {
    if (copies_retired_ || wedged() || pairs.empty()) return 0;
    if (!copy_range()) {   // no address range for the copies (with virtual memory management): placement leaves its rule
        map_short_ = copy_lay_.gran != 0;
        return 0;
    }
    if (!join_placement()) return 0;
    const size_t ne = geo().n_expert;
    const uint64_t gran = copy_lay_.gran;
    uint64_t moved = 0;
    for (const size_t pair : pairs) {
        const uint64_t stride = copy_stride(pair);
        const uint64_t start = copy_lay_.end.empty() ? 0 : CopyLayout::aligned(copy_lay_.end.back());
        const uint64_t mapped = (uint64_t) copy_maps_.size() * gran, end = start + stride;
        const uint64_t grow = copy_lay_.growth(end);
        if (core::PhaseBudget{room(), keep_free}.shortfall(grow)) break;
        bool mapped_ok = true, out_of_memory = false;
        for (uint64_t g = 0; g < grow && mapped_ok; g += gran) {
            const unsigned long long h = core::vmm::map(copies_va_ + mapped + g, gran, &out_of_memory);
            if (h) {
                copy_maps_.push_back(h);
                room_ -= (int64_t) gran;
            } else {
                mapped_ok = false;
            }
        }
        if (!mapped_ok && !out_of_memory) {   // the range may hold a mapping nothing tracks
            wedge();
            basalt::log::error("basalt inkling2", "an expert copy's page could not be mapped; restart the engine");
            return moved;
        }
        if (!mapped_ok) {   // the card had less free memory than counted: the copies stop here and the count follows the card
            map_short_ = true;
            break;
        }
        uint8_t* ptr = copies_va_ + start;
        if (basalt::core::device_copy(ptr, copy_source(pair), stride, cudaMemcpyDefault) != cudaSuccess) {
            wedge();
            basalt::log::error("basalt inkling2", "an expert copy upload failed; restart the engine");
            return moved;
        }
        if (!publish_copy(pair, ptr)) return moved;
        copy_lay_.append(stride);
        copy_slots_.push_back(pair);
        copy_[pair] = ptr;
        ++layer_copies_[pair / ne];
        moved += stride;
    }
    if (join_placement()) trim_copies();   // a step that stopped part-way leaves no granule behind
    if (map_short_) {   // the count follows the card, and copies go back until it keeps `keep_free` free again
        sync_room();
        give_back(keep_free, [&] { return room(); }, [&] { return promoted(); },
                  [&](uint64_t bytes, uint64_t& freed) { return demote(bytes, freed); });
    }
    return moved;
}

void InklingModel::note_shortage(const std::string& where) {
    if (std::exchange(map_short_, false))
        basalt::log::warn("basalt inkling2", "elastic spill: placement changed by a memory shortage at %s", where.c_str());
}

void InklingModel::log_copy_change(const char* event, int64_t before, uint64_t to_map, bool always, bool warning) const {
    const int64_t after = card_copies();
    if (before == after && !always && !wedged()) return;
    size_t free_b = 0, total_b = 0;
    const std::string free_mib = basalt::core::gpu_mem_info(&free_b, &total_b) == cudaSuccess
        ? std::to_string(free_b / kMiB) : "unknown";
    const auto log = warning || wedged() ? basalt::log::warn : basalt::log::info;
    // which experts have a copy, paid or loaned, as one number: equal runs log equal sets
    uint64_t set = 1469598103934665603ull;
    for (size_t pair = 0; pair < copy_.size(); ++pair)
        if (copy_[pair]) set = (set ^ (pair * 2 + (loan_flag_.empty() ? 0 : loan_flag_[pair]))) * 1099511628211ull;
    log("basalt inkling2", "elastic spill: %s; expert copies %lld -> %lld%s (%lld loaned after); "
        "%s MiB free, %.2f MiB paid mapped, %.2f MiB to map; copy set %016llx",
        event, (long long) before, (long long) after, wedged() ? " (tracked; placement unconfirmed)" : "",
        (long long) loaned(), free_mib.c_str(), (double) copy_maps_.size() * copy_lay_.gran / kMiB, (double) to_map / kMiB,
        (unsigned long long) set);
}

bool InklingModel::resize_reserve(uint64_t free_bytes) {
    sync_room();   // a resize is an order to look at the card again
    const uint64_t free_b = room();
    const uint64_t want = std::max(spare_ ? spare_ : kCardSpare, free_bytes);
    if (!has_spill_) {
        if (free_b < want || wedged()) return false;
        reserve_ = free_bytes;
        return true;
    }
    const int64_t before = card_copies();
    const std::string event = "VRAM reserve " + std::to_string(free_bytes / kMiB) + " MiB";
    if (free_b < want) {
        const uint64_t needed = want - free_b;
        const uint64_t reclaimable = promoted() > 0 && !lent_ && !copies_retired_ && !wedged()
            ? (uint64_t) copy_maps_.size() * copy_lay_.gran : 0;
        if (needed > reclaimable) {
            log_copy_change((event + " refused").c_str(), before, 0, true, true);
            return false;
        }
        uint64_t freed = 0;
        if (!demote(needed, freed)) {
            log_copy_change((event + " failed").c_str(), before);
            return false;
        }
    } else if (!lent_) {
        promote(want);
        note_shortage(event);
    }
    log_copy_change(event.c_str(), before, 0, reserve_ != free_bytes);
    if (wedged()) return false;
    reserve_ = free_bytes;
    return true;
}

bool InklingModel::lend(bool low) {
    const int64_t before = card_copies();
    if (low) {
        if (loaned() > 0) return false;
        uint64_t freed = 0;
        if (!demote(~0ull, freed)) {
            log_copy_change("sleep failed", before);
            return false;
        }
        lent_ = true;
    } else {
        lent_ = false;
        sync_room();   // the driver brought the rest back: the card as it is now
        promote(held_free(kCardSpare));
        note_shortage("wake");
    }
    log_copy_change(low ? "sleep" : "wake", before);
    return !wedged();
}

bool InklingModel::demote(uint64_t bytes, uint64_t& freed) {
    freed = 0;
    if (wedged()) return false;
    if (copy_slots_.empty() || bytes == 0) return true;
    const size_t ne = geo().n_expert;
    const uint64_t mapped = copy_maps_.size(), gran = copy_lay_.gran;
    const std::vector<size_t> held = by_score_desc(heat_, copy_slots_);
    // The aligned sizes add up to the same granule count in rank order and in packed slot order.
    CopyLayout ranked;
    ranked.gran = gran;
    for (const size_t pair : held) ranked.append(copy_stride(pair));
    const size_t count = (size_t) ranked.keep_for((int64_t) held.size(), mapped, bytes);
    std::vector<uint8_t> evict(copy_.size(), 0);
    for (size_t i = count; i < held.size(); ++i) evict[held[i]] = 1;

    if (!join_placement()) return false;
    // Clear evicted entries first. Keep the survivors in slot order so each moves only left and cannot overwrite a later source.
    for (const size_t pair : copy_slots_)
        if (evict[pair] && !publish_copy(pair, nullptr)) return false;

    size_t keep = 0;
    uint64_t end = 0;
    for (const size_t pair : copy_slots_) {
        if (evict[pair]) {
            copy_[pair] = nullptr;
            --layer_copies_[pair / ne];
            continue;
        }
        const uint64_t start = CopyLayout::aligned(end), stride = copy_stride(pair);
        uint8_t* dst = copies_va_ + start;
        if (dst != copy_[pair]) {
            // Device copies cannot overlap; the original RAM blob is still available.
            const bool overlaps = dst + stride > static_cast<uint8_t*>(copy_[pair]);
            if (basalt::core::device_copy(dst, overlaps ? copy_source(pair) : copy_[pair], stride, cudaMemcpyDefault) != cudaSuccess) {
                wedge();
                basalt::log::error("basalt inkling2", "expert copy compaction failed; restart the engine");
                return false;
            }
            if (!publish_copy(pair, dst)) return false;
            copy_[pair] = dst;
        }
        end = start + stride;
        copy_slots_[keep] = pair;
        copy_lay_.at[keep] = start;
        copy_lay_.end[keep++] = end;
    }
    if (keep != copy_slots_.size()) ++epoch_;
    copy_slots_.resize(keep);
    copy_lay_.at.resize(keep);
    copy_lay_.end.resize(keep);
    if (!join_placement()) return false;
    const bool ok = trim_copies();
    freed = (mapped - (uint64_t) copy_maps_.size()) * gran;
    return ok;
}

int InklingModel::rebalance(int max_swaps) {
    if (!copies() || lent_ || wedged() || copies_retired_ || copy_slots_.empty() || max_swaps <= 0) return 0;
    const size_t ne = geo().n_expert;
    const auto plan = plan_swaps(heat_, copy_slots_, copy_candidates(),
                                 [&](size_t pair) { return copy_stride(pair); }, max_swaps);
    if (plan.empty() || !join_placement()) return 0;
    int done = 0;
    for (const CopySwap& swap : plan) {
        uint8_t* ptr = static_cast<uint8_t*>(copy_[swap.out]);
        const auto at = std::lower_bound(copy_lay_.at.begin(), copy_lay_.at.end(), (uint64_t) (ptr - copies_va_));
        if (!publish_copy(swap.out, nullptr)) break;
        if (basalt::core::device_copy(ptr, copy_source(swap.in), copy_stride(swap.in), cudaMemcpyDefault) != cudaSuccess) {
            wedge();
            basalt::log::error("basalt inkling2", "an expert copy swap failed; restart the engine");
            break;
        }
        if (!publish_copy(swap.in, ptr)) break;
        copy_slots_[(size_t) (at - copy_lay_.at.begin())] = swap.in;
        copy_[swap.out] = nullptr;
        copy_[swap.in] = ptr;
        --layer_copies_[swap.out / ne];
        ++layer_copies_[swap.in / ne];
        ++done;
    }
    if (done > 0) ++epoch_;
    join_placement();
    return done;
}

bool InklingModel::give_room(uint64_t bytes) noexcept {
    room_ += (int64_t) bytes;
    if (wedged()) return false;
    if (wide_out_.empty()) return true;
    const int64_t before = card_copies();
    bool back = false;
    try {   // the copies' vectors keep the capacity the copies had, so their return allocates nothing
        promote_pairs(wide_out_, 0);
        back = restored(wide_out_, [&](size_t pair) { return copy_[pair] != nullptr; }, !wedged());
    } catch (...) {
        back = false;
    }
    wide_out_.clear();
    quiet([&] {
        note_shortage("prompt wide chunk back");
        log_copy_change("prompt wide chunk back", before, 0, false, !back);
    });
    return back;
}

// [vision] ENC runs between requests and windows: once every stream is idle, nothing reads the experts until refill.
bool InklingModel::lend_room(uint64_t bytes, std::string& err) {
    const core::OnDevice on(device_);
    const auto t0 = std::chrono::steady_clock::now();
    if (!join_placement()) {
        err = "the card failed before the image encoder";
        return false;
    }
    const uint64_t room0 = room();
    if (lend_keep_ == 0) lend_keep_ = std::max<uint64_t>(room0, 1);
    const uint64_t clamp = image_lend_clamp(spare_ != 0, elastic_keep());
    const uint64_t want = bytes + image_lend_keep(held_free(clamp), room0, clamp);
    size_t free_b = 0, total_b = 0;
    basalt::core::gpu_spendable_mem_info(&free_b, &total_b);
    if (has_spill_ && room0 < want && promoted() > 0) {
        const int64_t before = promoted();
        const int64_t before_total = card_copies();
        uint64_t freed = 0;
        const bool ok = demote(want - room0, freed);
        lend_copies_ += before - promoted();
        log_copy_change("image encoder lend", before_total, bytes);
        if (!ok) {
            refill();
            err = "the expert copies could not go back to RAM for the image encoder";
            return false;
        }
        basalt::core::gpu_spendable_mem_info(&free_b, &total_b);
    }
    for (size_t i = ranges_.size(); i-- > 0 && free_b < want;) {
        Range& r = ranges_[i];
        if (!r.handle) continue;
        std::unique_ptr<uint8_t[]> keep(new (std::nothrow) uint8_t[r.own]);
        if (!keep || basalt::core::device_copy(keep.get(), r.va, r.own, cudaMemcpyDeviceToHost) != cudaSuccess) {
            err = "no RAM for the experts the image encoder borrows from";
            break;
        }
        if (!core::vmm::unmap(r.va, r.own, r.handle)) {
            err = "cannot lend expert memory to the image encoder";
            break;
        }
        r.handle = 0;
        lent_ranges_.push_back({i, std::move(keep)});
        basalt::core::gpu_spendable_mem_info(&free_b, &total_b);
    }
    lend_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (free_b >= want) return true;
    refill();
    if (err.empty())
        err = "no device memory for the image encoder (" + std::to_string((unsigned long long) (bytes >> 20)) +
              " MiB) even with the experts' memory lent";
    return false;
}

void InklingModel::refill() {
    const core::OnDevice on(device_);
    const auto t0 = std::chrono::steady_clock::now();
    uint64_t back = 0;
    for (auto it = lent_ranges_.rbegin(); it != lent_ranges_.rend(); ++it) {
        Range& r = ranges_[it->range];
        if (!(r.handle = core::vmm::map(r.va, r.own)) ||
            basalt::core::device_copy(r.va, it->bytes.get(), r.own, cudaMemcpyHostToDevice) != cudaSuccess) {
            // Controlled failure instead of abort(): mark model wedged so subsequent requests return an error cleanly.
            wedge();
            basalt::log::error("basalt inkling2", "the experts lent to the image encoder cannot come back to the card; restart the engine");
            lent_ranges_.clear();
            lend_ms_ = 0;
            lend_copies_ = 0;
            lend_keep_ = 0;
            return;
        }
        back += r.own;
    }
    const size_t layers = lent_ranges_.size();
    lent_ranges_.clear();
    const int64_t before = copies() ? promoted() : 0;
    if (copies() && !lent_) {
        const int64_t before_total = card_copies();
        uint64_t keep = held_free(elastic_keep());
        if (lend_keep_) {
            const uint64_t late = late_room();
            const uint64_t prior = lend_keep_ > late ? lend_keep_ - late : 0;
            keep = std::max(prior, reserve_);
        }
        promote(keep);
        note_shortage("image encoder refill");
        log_copy_change("image encoder refill", before_total);
    }
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (layers > 0 || lend_copies_ > 0)
        basalt::log::info("basalt inkling2", "image encoder: borrowed %lld expert copies and %zu layers' experts (%.2f GiB) in %.0f ms, "
                          "back in %.0f ms (%lld copies)",
                          (long long) lend_copies_, layers, (double) back / (double) kGiB, lend_ms_, ms, (long long) (promoted() - before));
    lend_ms_ = 0;
    lend_copies_ = 0;
    lend_keep_ = 0;
}

}  // namespace basalt::models::inkling2
