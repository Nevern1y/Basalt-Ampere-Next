#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace basalt::core::balance {

// A base round gets at most two milliseconds of one-way DMA. The existing
// saturation multiplier and the RAM spare plan both use this same base.
inline int migration_limit(int maximum, double gbps, uint64_t blob) {
    if (maximum <= 0 || !(gbps > 0) || !blob) return maximum;
    return (int) std::clamp(2e6 * gbps / (double) blob, 1.0, (double) maximum);
}

// Scale host-planned staging blocks to the GPU's SM count so small laptop GPUs
// (28-36 SMs) do not lose half their SMs while resident VRAM GEMV runs concurrently.
inline int default_stage_blocks(int sm_count) noexcept {
    if (sm_count <= 0) return 8;
    return std::clamp(sm_count / 4, 4, 16);
}

// The time is wall time for the whole pool, including the host thread. Dividing by the
// worker count again would price the same parallelism twice. Reused rows share the blob.
inline double units(int jobs, int entries) { return jobs + 0.30 * (entries - jobs); }

struct Estimate {
    double us = 0;
    int samples = 0;
    double deviation = 0;
    bool stable() const { return samples >= 4 && deviation <= 0.35 * us; }
    void update(double sample) {
        if (!(sample > 0) || !std::isfinite(sample)) return;
        if (!samples) us = sample;
        else {
            const double delta = std::clamp(sample, us * 0.5, us * 2) - us;
            const int n = std::min(samples + 1, 8);
            deviation += (std::abs(delta) - deviation) / n;
            us += delta / n;
        }
        if (samples < 8) ++samples;
    }
};

struct LayerCost {
    Estimate cpu[3], setup[3], small[3];
    Estimate disk;
    Estimate pressure;
    int workers = 0;
    void select_pool(int n) {
        if (workers != n) { *this = {}; workers = n; }
    }
    Estimate& prep(int width) { return setup[width == 1 ? 0 : width <= 4 ? 1 : 2]; }
    Estimate& bucket(int width) { return cpu[width == 1 ? 0 : width <= 4 ? 1 : 2]; }
    Estimate& thin(int width) { return small[width == 1 ? 0 : width <= 4 ? 1 : 2]; }
    const Estimate& prediction(int width, int misses) {
        // В малых очередях все ядра обрабатывают части одного-двух экспертов.
        // Не переносим на них цену длинных очередей с одновременным DMA.
        if (misses <= 3 && thin(width).stable()) return thin(width);
        return bucket(width);
    }
    void observe(int width, int jobs, int entries, double elapsed, int staged, double transfer, int disk_jobs = 0) {
        if (jobs) {
            const double sample = elapsed / units(jobs, entries);
            if (disk_jobs == 0) {
                bucket(width).update(sample);
                if (jobs + staged <= 3) thin(width).update(sample);
            } else if (bucket(width).samples > 0) {
                const double ram_est = bucket(width).us * units(jobs, entries);
                if (elapsed > ram_est) disk.update((elapsed - ram_est) / disk_jobs);
            } else {
                bucket(width).update(sample);
                if (jobs + staged <= 3) thin(width).update(sample);
            }
        }
        // Jobs that cannot be mapped must still be paid for. A layer that usually finishes
        // on the CPU benefits from retaining a hot expert even if its PCIe queue is short.
        if (jobs + staged) pressure.update(std::max(elapsed, staged * transfer) / (jobs + staged));
    }
};

// Repeated routes within a window are cheaper than the same number of separate visits.
inline float value(float routes, float repeats, float price) {
    return (routes - 0.5f * std::min(routes, repeats)) * std::clamp(price, 0.75f, 1.5f);
}

// Быстрый прогрев только при длинных подтверждённых сериях. Порог зависит от
// ширины verifier. В одном слоте раунды eviction и promotion не перекрываются.
struct MigrationPace {
    int useful = 0;
    void observe(int width, int kept, int maximum) {
        if (width >= 4 && width * 4 >= 3 * maximum && kept == width)
            useful = std::min(6, useful + 1);
        else useful = std::max(0, useful - 2);
    }
    int interval(int normal, bool saturated) const {
        return saturated && useful >= 3 && normal > 3 ? normal - 1 : normal;
    }
};

struct Forecast {
    double cpu = 0, gpu = 0;
    int transfers = 0;
    double finish() const { return std::max(cpu, gpu); }
};

// Short verify windows only. Every distinct expert fits in one staging group, so for any
// transfer count the longest copyable groups give the minimum remaining CPU work. Score
// all prefixes including zero, retaining router order on ties. No heap or stream calls.
inline Forecast choose(const int* rows, const uint8_t* mapped, int n, int capacity,
                       double pool_us, double copy_us, double gpu_start_us, uint8_t* selected,
                       double setup_us = 0, int prior_groups = -1, double tolerance = 0, double extra_cpu_us = 0) {
    int counts[9] = {}, entries = 0;
    for (int i = 0; i < n; ++i) {
        entries += rows[i];
        if (mapped[i]) ++counts[rows[i]];
    }
    Forecast best{pool_us * units(n, entries) + extra_cpu_us + (n ? setup_us : 0), gpu_start_us, 0};
    Forecast prior = best;
    int taken = 0, moved = 0;
    // fetch_blobs stages on stage_s_ beside the resident hit kernels; the grouped PCIe GEMV waits for both.
    for (int r = 8; r > 0 && taken < capacity; --r) {
        for (int j = 0; j < counts[r] && taken < capacity; ++j) {
            ++taken;
            moved += r;
            const double gpu_finish = std::max(gpu_start_us, taken * copy_us) + taken * 5.0 + moved;
            const Forecast candidate{pool_us * units(n - taken, entries - moved) + extra_cpu_us + (taken < n ? setup_us : 0),
                                     gpu_finish, taken};
            if (taken == prior_groups) prior = candidate;
            if (candidate.finish() < best.finish()) best = candidate;
        }
    }
    if (prior_groups >= 0 && prior.transfers == prior_groups && prior.finish() <= best.finish() * (1 + tolerance))
        best = prior;
    int left = best.transfers;
    for (int r = 8; r > 0; --r) {
        counts[r] = std::min(counts[r], left);
        left -= counts[r];
    }
    for (int i = 0; i < n; ++i) {
        const bool pick = mapped[i] && counts[rows[i]] > 0;
        selected[i] = (uint8_t) pick;
        if (pick) --counts[rows[i]];
    }
    return best;
}

}  // namespace basalt::core::balance
