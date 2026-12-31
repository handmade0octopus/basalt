// One Q8_0 weight allocation per physical GPU when TP heads own the output
// projection and both shared-expert shards live on the residual owner.
#pragma once

#include <cstddef>

namespace basalt::models::deepseek41 {

struct TpQ8Layout {
    static constexpr std::size_t layers = 40;
    static constexpr std::size_t ob = 5120 * (4096 / 32 * 34);
    static constexpr std::size_t qb = 16384 * (1280 / 32 * 34);
    static constexpr std::size_t oa = 4096 * (4096 / 32 * 34);
    static constexpr std::size_t stride = ob + qb + oa;
    static constexpr std::size_t shared = 3 * 2304 * (5120 / 32 * 34);
    static constexpr std::size_t attention = layers * stride;

    static constexpr std::size_t capacity(int rank) {
        return attention + (rank == 0 ? layers * shared : 0);
    }

    // Gate, up and down are appended in load order, with two asymmetric
    // shards each. The down product has the same byte count as the gate.
    std::size_t cursor = attention;
    bool append(std::size_t bytes, std::size_t& offset) {
        if (!bytes || bytes % 4096 || bytes > capacity(0) - cursor) return false;
        offset = cursor;
        cursor += bytes;
        return true;
    }
};
static_assert((TpQ8Layout::ob | TpQ8Layout::qb | TpQ8Layout::oa) % 4096 == 0);

} // namespace basalt::models::deepseek41
