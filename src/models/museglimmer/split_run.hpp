// src/models/museglimmer/split_run.hpp - what a split's sessions share on the cards (split.hpp): each later card's forward
// scratch, prompt path and stream, and the hand-off between the cards. Each graph runs after the
// preceding card's event. The main card runs the head after the last card returns its rows.
// A prompt chunk or picture crosses the split by a peer copy (staged by the driver without peer access).
#pragma once

#include "basalt/core/cuda_error.hpp"
#include "basalt/core/graph.hpp"
#include "basalt/model/batch_window.hpp"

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

class MuseGlimmerModel;
struct Shared;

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
    float* host_tap = nullptr;             ///< [chunk][n_embd] bf16: a later card's drafter tap
    float* host_tap_pipe = nullptr;        ///< [2][kTaps][chunk][n_embd] bf16: pipelined taps from the last card
    int64_t host_tap_tap_elems = 0;        ///< one tap slot in floats (chunk * n_embd / 2)
    int64_t host_tap_slot_elems = 0;       ///< one chunk parity's slots in floats (kTaps of them)
    /// Chunk pipeline across two cards: slot i is refilled by card 0 only after the last card has read it.
    cudaEvent_t pipe_done[2] = {nullptr, nullptr};   ///< card 0 filled the slot (its stream)
    cudaEvent_t pipe_free[2] = {nullptr, nullptr};   ///< the last card read the slot (its stream)
    bool pipe_used[2] = {false, false};
    /// One graph per card plus the main card's optional final graph.
    model::GraphLru<std::vector<core::CapturedGraph>> batch{128};

    ~SplitShared();
    bool init(const MuseGlimmerModel& m, int rows, std::string& err);
    /// Every card's work done.
    bool sync() const;
};

}  // namespace basalt::models::museglimmer
