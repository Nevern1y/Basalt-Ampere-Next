#include "basalt/core/diag.hpp"
#include "basalt/models/qwen4exp/decode/dflash2.hpp"
#include "basalt/models/qwen4exp/kernels/draft_index.hpp"
#include "basalt/kernels/native_mmvq.hpp"

#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <vector>

namespace di = basalt::kernels::draft_index;
#define REQUIRE(x) do { if (!(x)) { std::fprintf(stderr, "failed line %d: %s\n", __LINE__, #x); return 1; } } while (0)

int main() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0 || !basalt::kernels::native_mmvq_mma_available()) return 77;
    using basalt::core::Dflash2HeadBuffers;
    basalt::core::diagnostics().exp["q8_index"] = 1;
    const auto plan = Dflash2HeadBuffers::of(8, 248320, 2048, 8);
    REQUIRE(!plan.screened && plan.index_bytes == (248320 + di::postings) * 4);
    REQUIRE(plan.rows == 8 * plan.map_bytes && plan.map_bytes == (di::prefix + di::suffix + 1024 + di::extra_rows(7)) * 4);
    REQUIRE(Dflash2HeadBuffers::of(8, 248320, 2048, 8, 4000).map_bytes == (1000 + 1024 + di::extra_rows(7)) * 4);
    REQUIRE(!Dflash2HeadBuffers::of(14, 248320, 2048, 8).index_bytes);
    REQUIRE(!Dflash2HeadBuffers::of(8, 248320, 2560, 8).index_bytes);
    REQUIRE(!Dflash2HeadBuffers::of(8, 248320, 2048, 16).index_bytes);
    REQUIRE(!Dflash2HeadBuffers::of(8, 1024, 2048, 8).index_bytes);
    REQUIRE(plan.total() < basalt::kernels::native_mmvq_weight_bytes(8, 2048, 248320) / 100);
    struct Block { uint16_t scale; int8_t code[32]; };
    static_assert(sizeof(Block) == 34);
    constexpr int vocab = 273, ctx = 3, columns = 6, n = ctx + di::extra_rows(columns);
    std::vector<Block> w(vocab * di::width / 32);
    const auto weight = [&](int token, int dim, uint16_t scale, int8_t code) {
        Block& b = w[token * (di::width / 32) + dim / 32];
        b.scale = scale;
        b.code[dim % 32] = code;
    };
    weight(1, 0, 0x3c00, 120);    // base: must be excluded
    weight(17, 0, 0x3800, 9);     // 4.5, smaller than 5 despite the larger code
    weight(33, 0, 0x3c00, 5);
    weight(161, 0, 0x3c00, 5);    // tied across iterations
    weight(49, 0, 0x3c00, 5);     // tied across warps
    weight(50, 0, 0x3c00, 7);     // context: must not be returned twice
    weight(65, 0, 0x3c00, -6);
    weight(272, di::width - 1, 0xbc00, 8);
    const int32_t base[] = {1, 271};
    std::vector<float> h(columns * di::width);
    h[0] = h[di::width] = 2;
    h[2 * di::width] = -1;
    h[columns * di::width - 1] = -3;
    Block* head;
    float* hidden;
    int32_t *ids, *index, *owner, *tail;
    cudaStream_t s;
    REQUIRE(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking) == cudaSuccess);
    REQUIRE(cudaMalloc(&head, w.size() * sizeof(Block)) == cudaSuccess);
    REQUIRE(cudaMalloc(&hidden, h.size() * 4) == cudaSuccess);
    REQUIRE(cudaMalloc(&ids, sizeof base) == cudaSuccess);
    REQUIRE(cudaMalloc(&index, di::postings * 4) == cudaSuccess);
    REQUIRE(cudaMalloc(&owner, vocab * 4) == cudaSuccess);
    REQUIRE(cudaMalloc(&tail, (n + 1) * 4) == cudaSuccess);
    REQUIRE(cudaMemcpyAsync(head, w.data(), w.size() * sizeof(Block), cudaMemcpyHostToDevice, s) == cudaSuccess);
    REQUIRE(cudaMemcpyAsync(ids, base, sizeof base, cudaMemcpyHostToDevice, s) == cudaSuccess);
    REQUIRE(di::build(head, vocab, ids, 2, index, owner, s));
    std::vector<int32_t> want(n + 1, -1), got(n + 1);
    want[0] = 50; want[n] = 42;
    REQUIRE(cudaMemcpyAsync(tail, want.data(), want.size() * 4, cudaMemcpyHostToDevice, s) == cudaSuccess);
    REQUIRE(cudaMemcpyAsync(hidden, h.data(), h.size() * 4, cudaMemcpyHostToDevice, s) == cudaSuccess);
    REQUIRE(cudaStreamSynchronize(s) == cudaSuccess);
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    REQUIRE(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal) == cudaSuccess);
    REQUIRE(di::query(hidden, columns, index, owner, vocab, tail, ctx, s));
    REQUIRE(cudaStreamEndCapture(s, &graph) == cudaSuccess);
    REQUIRE(cudaGraphInstantiate(&exec, graph, 0) == cudaSuccess);
    want[ctx + 1] = 33;
    want[ctx + di::extra_rows(2) + 1] = 65;
    want[n - di::shards] = 272;
    for (int pass = 0; pass < 2; ++pass) {
        REQUIRE(cudaGraphLaunch(exec, s) == cudaSuccess);
        REQUIRE(cudaMemcpyAsync(got.data(), tail, got.size() * 4, cudaMemcpyDeviceToHost, s) == cudaSuccess);
        REQUIRE(cudaStreamSynchronize(s) == cudaSuccess);
        REQUIRE(got == want);
        REQUIRE(cudaMemsetAsync(hidden, 0, h.size() * 4, s) == cudaSuccess);
        std::fill(want.begin() + ctx, want.begin() + n, -1);
    }
    cudaGraphExecDestroy(exec);
    cudaGraphDestroy(graph);
    cudaStreamDestroy(s);
    cudaFree(head); cudaFree(hidden); cudaFree(ids); cudaFree(index); cudaFree(owner); cudaFree(tail);
    std::printf("draft_index_parity: PASS (plans, signs, scales, ties, sparse ids, graph replay)\n");
    return 0;
}
