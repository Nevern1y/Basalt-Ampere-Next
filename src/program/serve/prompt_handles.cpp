// src/program/serve/prompt_handles.cpp - prompts held by handle, and what the idle slots hold of them (the slots).
#include "prefix_anchor.hpp"
#include "state.hpp"
#include <sstream>

namespace basalt::program::serve {

const std::vector<int32_t>* Runtime::idle_ids(int b) const {
    if (b < 0 || (size_t) b >= bs.size() || bs[(size_t) b].active) return nullptr;
    // slot 0 beside a solo session holds that session's conversation in place
    if (b == 0 && slot0_solo() && live_ok && !live.empty()) return &live;
    return bs[(size_t) b].cached && !bs[(size_t) b].ids.empty() ? &bs[(size_t) b].ids : nullptr;
}

std::vector<Runtime::SlotMeet> Runtime::slot_meets(const std::vector<int32_t>& prompt, bool media) const {
    std::vector<SlotMeet> out(bs.size());
    const auto bytes = [this](int32_t id) { return token_bytes(id); };
    for (size_t b = 0; b < bs.size(); ++b) {
        const std::vector<int32_t>* h = idle_ids((int) b);
        if (h == nullptr) continue;
        out[b].held = (int64_t) h->size();
        const int64_t n = (int64_t) prompt.size();
        const int64_t shared = shared_start(prompt.data(), n, h->data(), (int64_t) h->size());
        int64_t match = slot_cover(prompt.data(), n, h->data(), (int64_t) h->size(), shared,
                                   !media && text_tokenizer_note.empty(), bytes);
        // a checkpoint the prompt continues: the slot's canonical history, past the reply the model wrote in tokens
        // the client never sends back (its thinking), so the ids part but the bytes of the reply do not.  Counted only
        // inside what the slot's ids share, so a system prompt both conversations start with names neither.
        const auto& cks = b == 0 && slot0_solo() && live_ok && !live.empty() ? checks : bs[b].checks;
        for (const ConvCheckpoint& c : cks) {
            const int64_t cl = (int64_t) c.ids.size();
            if (cl > match && cl <= shared && cl < n &&
                basalt::core::conversation_ids_equal(c.ids.data(), c.ids.size(), prompt.data()))
                match = cl;
        }
        out[b].match = match;
    }
    return out;
}

uint64_t Runtime::hold_prompt(HeldPrompt&& p) {
    std::lock_guard<std::mutex> lk(gent_mu);
    const uint64_t handle = ++gent_seq;
    while (prompts.size() >= prompts_cap()) prompts.erase(prompts.begin());   // a request that never freed its prompt
    prompts[handle] = std::move(p);
    return handle;
}

void Runtime::take_prompt_ids(const std::string& cmd) {
    HeldPrompt p;
    const char* at = cmd.c_str() + 7;
    while (*at == ' ') ++at;
    if (std::strncmp(at, "img", 3) == 0) {
        p.media = true;
        at += 3;
    }
    std::vector<int64_t> v;
    std::string pe;
    if (!cli::parse_i64_list(at, v, pe)) {
        std::printf("PROMPT ERR bad request: %s\n", pe.c_str());
        std::fflush(stdout);
        return;
    }
    p.ids.assign(v.begin(), v.end());
    const size_t n = p.ids.size();
    const uint64_t handle = hold_prompt(std::move(p));
    std::printf("PROMPT %llu %zu\n", (unsigned long long) handle, n);
    std::fflush(stdout);
}

void Runtime::prompt_command(const std::string& cmd) {
    const uint64_t handle = std::strtoull(cmd.c_str() + 6, nullptr, 10);
    if (cmd.rfind("PFREE ", 0) == 0) {
        std::lock_guard<std::mutex> lk(gent_mu);
        prompts.erase(handle);
        return;
    }
    std::string reply = "PMATCH " + std::to_string((unsigned long long) handle);
    {
        // The reader owns insertion. Borrow the existing token vectors for comparison only;
        // neither disk, GPU nor pipe I/O runs with gent_mu held.
        std::lock_guard<std::mutex> lk(gent_mu);
        if (handle == 0 && cmd.starts_with("PMATCH 0 ")) {
            // Scheduling hints for a single idle slot. No cache entry is touched or mounted.
            // A missing handle or media with unknown identity gets no discount.
            std::istringstream handles(cmd.substr(9));
            uint64_t id;
            while (handles >> id) {
                int64_t hot = 0, parked = 0;
                const auto it = prompts.find(id);
                if (it != prompts.end() && !it->second.media && o.prompt_cache > 0 && bs.size() == 1 && !bs[0].active) {
                    const auto& ids = it->second.ids;
                    const bool solo = slot0_solo() && live_ok && !live.empty();
                    if (solo ? live_imgs.empty() && cvec_cached : bs[0].imgs.empty() && bs[0].cvec)
                        hot = slot_meets(ids, false)[0].match;
                    parked = conversations->best(ids, {}, true).tokens;
                }
                reply += " " + std::to_string(hot) + ":" + std::to_string(parked);
            }
        } else {
            const auto it = prompts.find(handle);
            if (it == prompts.end()) reply = "ERR the held prompt is gone";
            else for (const SlotMeet& m : slot_meets(it->second.ids, it->second.media))
                reply += " " + std::to_string((long long) m.match) + ":" + std::to_string((long long) m.held);
        }
    }
    std::printf("%s\n", reply.c_str());
    std::fflush(stdout);
}

}  // namespace basalt::program::serve
