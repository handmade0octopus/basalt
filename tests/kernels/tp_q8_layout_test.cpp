// Standalone CPU test: enumerate all dense slices in upload order.
#include "models/deepseek41/tp_q8_layout.hpp"
#include <cstdio>
#include <initializer_list>
#include <limits>

int main() {
    using Layout = basalt::models::deepseek41::TpQ8Layout;
    static_assert(Layout::capacity(0) == 3999662080ULL);
    static_assert(Layout::capacity(1) == 2495610880ULL);
    Layout layout;
    size_t offset = 0;
    if (layout.append(0, offset) || layout.append(1, offset) ||
        layout.append(std::numeric_limits<size_t>::max() - 4095, offset)) return 1;
    for (int rank : {0, 1}) {
        size_t end = 0;
        for (int layer = 0; layer < 40; ++layer) {
            if (end != layer * Layout::stride) return 2;
            for (size_t size : {Layout::ob, Layout::qb, Layout::oa}) {
                if (end % 4096 || end + size > Layout::capacity(rank)) return 3;
                end += size;
            }
        }
        if (end != Layout::attention) return 4;
        if (rank == 0) {
            for (int part = 0; part < 40 * 3; ++part) {
                for (size_t width : {1280, 1024}) {
                    const size_t size = width * (5120 / 32 * 34);
                    if (!layout.append(size, offset) || offset != end) return 5;
                    end += size;
                }
            }
        }
        if (end != Layout::capacity(rank)) return 6;
    }
    if (layout.append(4096, offset) || layout.cursor != Layout::capacity(0)) return 7;
    std::puts("TP Q8: 480 slices checked");
}
