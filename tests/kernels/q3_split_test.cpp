// Standalone AVX2/FMA/F16C regression. Link with src/kernels/cpu/fp16_split.cpp.
#include "basalt/kernels/cpu/native_expert.hpp"
#define GGML_COMMON_DECL_CPP
#include "basalt/ggml/ggml_common.h"
#include <array>
#include <cstdint>
#include <cstdio>
#include <immintrin.h>
#include <random>

namespace basalt::kernels::cpu::fp16 {
void down(const NativeFmt&, const uint8_t*, const void* const*, int, float* const*, int, int);
}

// Small integer inputs and d = 1 make every partial sum exact in FP32.
// Decode each code and signed scale by its logical column, independently of SIMD packing.
static int weight(const block_q3_K& b, int col) {
    const int i = col / 16;
    const int low = (b.scales[i % 8] >> (i / 8 * 4)) & 15;
    const int high = (b.scales[8 + i % 4] >> (i / 4 * 2)) & 3;
    const int bits = (b.qs[col / 128 * 32 + col % 32] >> (col / 32 % 4 * 2)) & 3;
    const int q = bits - ((b.hmask[col % 32] >> (col / 32)) & 1 ? 0 : 4);
    return (low + 16 * high - 32) * q;
}

int main() {
    namespace cpu = basalt::kernels::cpu;
    constexpr int rows = 65, cols = 2304, blocks = cols / 256;
    std::array<std::array<block_q3_K, blocks>, rows> matrix{};
    std::mt19937 rng(1214);
    for (int row = 0; row < rows; ++row) {
        for (auto& b : matrix[row]) {
            b.d = 0x3c00;
            for (auto& x : b.hmask) x = uint8_t(rng());
            for (auto& x : b.qs) x = uint8_t(rng());
            for (auto& x : b.scales) x = uint8_t(rng());
            if (row < 64) {  // All scale values at every nibble position.
                for (int i = 0; i < 8; ++i) b.scales[i] = uint8_t((row & 15) * 17);
                for (int i = 8; i < 12; ++i) b.scales[i] = uint8_t((row >> 4) * 85);
            }
        }
    }
    uint16_t input[3][cols];
    float result[3][rows], expected[3][rows]{};
    const void* in[3];
    float* out[3];
    for (int t = 0; t < 3; ++t) {
        in[t] = input[t];
        out[t] = result[t];
        for (int c = 0; c < cols; ++c) {
            const int v = int(rng() % 17) - 8;
            input[t][c] = _mm_cvtsi128_si32(_mm_cvtps_ph(_mm_set_ss(float(v)), 0));
            for (int r = 0; r < rows; ++r)
                expected[t][r] += float(v * weight(matrix[r][c / 256], c % 256));
        }
    }
    cpu::NativeFmt fmt{};
    fmt.d_type = 11;
    fmt.d_row = sizeof(matrix[0]);
    fmt.down_off = 0;
    int checks = 0;
    for (int split : {1024, 1280}) {
        fmt.fp16_split = split;
        for (int n : {1, 2, 3}) {
            for (auto& group : result)
                for (auto& value : group) value = 1e20f;
            cpu::fp16::down(fmt, reinterpret_cast<const uint8_t*>(matrix.data()), in, n, out, 0, rows);
            for (int t = 0; t < 3; ++t) {
                for (int r = 0; r < rows; ++r) {
                    if (result[t][r] != (t < n ? expected[t][r] : 1e20f)) {
                        std::fprintf(stderr, "split=%d n=%d input=%d row=%d\n", split, n, t, r);
                        return 1;
                    }
                    ++checks;
                }
            }
        }
    }
    std::printf("Q3_K: %d scalar and untouched-row checks passed\n", checks);
}
