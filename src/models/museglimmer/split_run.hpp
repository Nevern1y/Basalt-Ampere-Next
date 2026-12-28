// src/models/museglimmer/split_run.hpp - what a split's sessions share on the cards (split.hpp): each later card's forward
// scratch, prompt path and stream, and the hand-off between the cards. Each graph runs after the
// preceding card's event. The main card runs the head after the last card returns its rows.
// Without peer access, prompt chunks cross through mapped host slots, one per in-flight chunk.
#pragma once

#include "basalt/core/cuda_error.hpp"
#include "basalt/core/graph.hpp"
#include "basalt/model/batch_window.hpp"
#include "models/museglimmer/model.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace basalt::models::museglimmer {

inline void split_check(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) throw std::runtime_error(std::string(operation) + ": " + core::cuda_error_text(status));
}

// Only enqueue a wait after the corresponding graph and its completion event were submitted.
template<class Launch, class Wait>
bool launch_split(int cards, Launch launch, Wait wait) {
    for (int c = 0; c < cards; ++c)
        if (!launch(c) || !wait(c, (c + 1) % cards)) return false;
    return launch(cards);   // optional head and drafter taps back on the main card
}

struct Shared;

struct SplitTap {
    float* host = nullptr;   // BF16 pairs, used only for a tap on the second card
};

struct PromptStaging {
    size_t slots, plane, scales, tap_bytes, taps;
    size_t bytes() const { return slots * (2 * plane + scales + taps * tap_bytes); }
};

inline PromptStaging prompt_staging(int cards, bool peer, int remote_taps, int rows, int width) {
    const bool pipe = split_pipeline(cards, peer);
    const size_t slots = peer || cards < 2 ? 0 : pipe ? 2 : 1;
    const size_t plane = (size_t) rows * width * sizeof(float);
    return {slots, plane, (size_t) rows * sizeof(float), plane / 2, (size_t) (pipe ? remote_taps : (remote_taps > 0))};
}

// Every interior chunk reaches the canonical boundary. Only the final chunk can need a decode window.
inline bool pipeline_chunks(int64_t pos, int rows, int chunk) {
    return rows > chunk - pos % chunk && (pos + rows - 1) % chunk >= kRows;
}

// Both streams must be drained even if the first reports a deferred error.
template<class Others, class Main>
bool drain_split(Others others, Main main) {
    const bool ok = others();
    return main() && ok;
}

struct SplitShared {
    struct Card {
        int dev = 0;
        cudaStream_t stream = nullptr;     ///< the card's windows and prompt chunks
        std::unique_ptr<Shared> sh;        ///< its forward scratch (no head) and its prompt path
        cudaEvent_t done = nullptr;        ///< the next card can read this card's rows
    };
    std::vector<Card> cards;               ///< [card]; [0] the main card's: its event only (the sessions' scratch is Shared)
    /// Mapped residual [rows][n_embd] fp32 and attention input [rows][n_embd] bf16.
    struct Hand {
        float* x = nullptr;
        float* act = nullptr;
    };
    std::vector<Hand> into;
    float* ret = nullptr;                  ///< the last card's final-normed rows [rows][n_embd] fp32, back to the main card
    /// With a drafter: tap j's rows [rows][n_embd] fp32 when its layer is on a later card (the main card runs its block after
    /// the rows come back, in j order); else null.
    std::vector<float*> tap;
    std::vector<void*> host;               ///< the page-locked allocations
    /// Without peer access between the cards (GeForce, no P2P) the prompt hand-off and a later card's drafter tap go
    /// through page-locked mapped host buffers instead of cudaMemcpyPeerAsync.
    bool peer = true;
    float* host_x[2] = {nullptr, nullptr};   ///< [chunk][n_embd] fp32: the residual rows (two slots: chunk pipeline)
    float* host_aux[2] = {nullptr, nullptr}; ///< [chunk][n_embd] fp32: the normed rows, or the fp4 activation plane
    float* host_gs[2] = {nullptr, nullptr};  ///< [chunk]: the fp4 token scales
    float* host_tap = nullptr;             ///< serial chunks reuse the first remote tap slot
    SplitTap deferred[2][kTaps]{};
    /// One graph per card plus the main card's optional final graph.
    model::GraphLru<std::vector<core::CapturedGraph>> batch{128};

    ~SplitShared();
    bool init(const MuseGlimmerModel& m, int rows, std::string& err);
    /// Every card's work done.
    bool sync() const;
};

}  // namespace basalt::models::museglimmer
