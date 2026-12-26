// include/basalt/kernels/pdl.hpp - programmatic dependent launch.
//
// Ada fork: griddepcontrol needs compute capability 9.0+, so on this build's only capability (8.9) pdl_wait() and
// pdl_launch_dependents() were already empty device functions and launch_pdl always fell through to the plain
// <<<>>> launch: the plain launch is the behavior, not a change of it. What this file no longer carries is the
// cudaLaunchKernelEx path with the programmatic attribute, the per-device kernel cache (pdl_kernel_ok) and the
// map/mutex guarding it, and pdl_launch_wanted for the hand-made cluster launches - all Blackwell-era machinery
// whose 8.9 outcome was the ordinary stream-ordered launch. The scope bookkeeping stays: the verify chains set
// and read it, and the parity tests bound the attribute count at zero, which is what it is.
#pragma once

namespace basalt::kernels {

inline constexpr bool pdl_requested() { return true; }

/// The decode chain's kernels start their dependents early (pdl_launch_dependents) and stage their first weights
/// before pdl_wait, so each stage's weight reads begin during the previous stage's tail. (9.0+ only; here they
/// simply order the stream the plain way.)
inline constexpr bool pdl2_requested() { return true; }
struct PdlState {
    bool on = false;
    int plain = 0;   // launches still to go the plain way
};
inline PdlState& pdl_state() {
    thread_local PdlState s;
    return s;
}
/// Consumes one pending plain-launch slot from the current PdlScope; true when one was consumed.
inline bool pdl_consume_plain() {
    PdlState& ps = pdl_state();
    if (ps.on && ps.plain > 0) {
        --ps.plain;
        return true;
    }
    return false;
}
/// Launches this thread made with the attribute (the caller resets it). On 8.9 nothing increments it.
inline long& pdl_count() {
    thread_local long n = 0;
    return n;
}

/// The launch_pdl calls of this thread while it lives may use the attribute; on this build the flag changes no
/// launch - it is kept so the chains that bracket stretches with PdlScope(false) and PdlScope(true) read the same.
class PdlScope {
public:
    explicit PdlScope(bool on, bool first_plain = false) : prev_(pdl_state()) {
        pdl_state().on = on && pdl_requested();
        pdl_state().plain = first_plain ? 1 : 0;
    }
    ~PdlScope() { pdl_state() = prev_; }
    PdlScope(const PdlScope&) = delete;
    PdlScope& operator=(const PdlScope&) = delete;

private:
    PdlState prev_;
};

}  // namespace basalt::kernels

#if defined(__CUDACC__)
#include <cuda_runtime.h>

namespace basalt::kernels {

__device__ __forceinline__ void pdl_wait() {}

/// A scheduling call on 9.0+ hardware; nowhere to start early from here.
__device__ __forceinline__ void pdl_launch_dependents() {}

/// `kernel<<<grid, block, smem, stream>>>(args...)`, the only launch form of this build. The scope's plain-count
/// bookkeeping is kept exactly as the attribute path did it on 8.9 (the first launch of a PdlScope(true, true)
/// consumes the plain flag): the inkling reader reads pdl.on/pdl.plain to size its priming window.
template <typename... KArgs, typename... Args>
inline void launch_pdl(void (*kernel)(KArgs...), dim3 grid, dim3 block, size_t smem, cudaStream_t stream,
                       Args... args) {
    PdlState& ps = pdl_state();
    if (ps.on && ps.plain > 0) --ps.plain;
    kernel<<<grid, block, smem, stream>>>(args...);
}

}  // namespace basalt::kernels
#endif
