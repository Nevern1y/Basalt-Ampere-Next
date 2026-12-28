// Force backpressure, cancel a full host ring and reuse it before the last DMA has drained.
#include "models/qwen4exp/prefill/staging.hpp"

#include <cstdio>
#include <vector>

int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || !n) return 77;
    using basalt::prefill::Stager;
    constexpr int width = 67, ring = 3, rounds = 48;
    cudaStream_t copy = nullptr;
    uint8_t* device = nullptr;
    std::vector<uint8_t> expected, actual;
    constexpr size_t capacity = rounds * (5 * ring + 1) * width;
    if (cudaStreamCreateWithFlags(&copy, cudaStreamNonBlocking) != cudaSuccess ||
        cudaMalloc(&device, capacity) != cudaSuccess) return 1;
    {
        Stager st;
        st.kRing = ring;
        if (!st.init(width, 4)) return 1;
        for (int r = 0; r < rounds; ++r) {
            // The old packed queue truncated the count at 65536. Only read its first ring.
            const int count = r == 0 ? 65536 : 5 * ring + 1;
            const int take = r % 3 == 0 ? ring : r % 3 == 1 ? 0 : count;
            std::vector<uint8_t> source((size_t) count * width);
            std::vector<Stager::Job> jobs;
            jobs.reserve(count);
            for (int j = 0; j < count; ++j) {
                auto* p = source.data() + (size_t) j * width;
                const size_t bytes = width - (j % 5);
                for (size_t k = 0; k < bytes; ++k) p[k] = (uint8_t) (r * 31 + j * 11 + k);
                jobs.push_back({p, bytes});
            }
            st.start(std::move(jobs));
            for (int j = 0; j < take; ++j) {
                const size_t bytes = width - (j % 5);
                if (cudaMemcpyAsync(device + expected.size(), st.wait(j), bytes, cudaMemcpyHostToDevice, copy) != cudaSuccess)
                    return 1;
                st.issued_one(j, copy);
                const auto* p = source.data() + (size_t) j * width;
                expected.insert(expected.end(), p, p + bytes);
            }
            st.finish();
        }
        actual.resize(expected.size());
        if (cudaStreamSynchronize(copy) != cudaSuccess ||
            cudaMemcpy(actual.data(), device, actual.size(), cudaMemcpyDeviceToHost) != cudaSuccess) return 1;
    }
    cudaFree(device);
    cudaStreamDestroy(copy);
    if (actual != expected) { std::fprintf(stderr, "stale staging buffer after wrap or cancel\n"); return 1; }
    std::printf("%d generations: %zu bytes match\n", rounds, actual.size());
    return 0;
}
