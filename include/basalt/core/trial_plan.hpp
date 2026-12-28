#pragma once
#include <atomic>

// Private, opt-in split tests only. Written between complete batches. Both split
// drivers read this value; nothing mutates the process environment or the model.
namespace basalt::core::trial {
inline std::atomic<unsigned> plan{0};
inline unsigned current() { return plan.load(std::memory_order_relaxed); }
inline bool frozen() { return (current() & 1) != 0; }
inline bool refresh_rates() { return (current() & 64) != 0; }
inline unsigned pool_policy() { return (current() >> 7) & 3; }
inline int helpers() { return int((current() >> 1) & 3) - 1; } // -1 use environment, 0 large only, 1 small, 2 reuse
inline int rows() { return int((current() >> 3) & 3); }
inline bool gpu_first(bool fallback) { const auto v = current(); return v ? (v & 32) != 0 : fallback; }
}
