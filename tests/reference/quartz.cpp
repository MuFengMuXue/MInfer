// Optional CPU comparison, using the unmodified Quartz TP2 mapping from a11603c.
#include "models/qwen4_moe/config.hpp"
#include <cstdio>
#include <cstring>
#include <stdexcept>

namespace quartz {
constexpr int QZ_NC = 2, NL = 40, MTP = 40, NRECR = 30, ATT_EVERY = 4;
constexpr int AQ = 8192, AKV = 512, HQ = 16, HD = 256;
constexpr int HK = 16, HV = 32, SS = 128, CCH = 8192;
constexpr int NE = 256, FFE = 512, FFS = 512;
struct qz_slice {
    std::vector<int32_t> rows, cols;
};
#include "quartz/arch/qwen4/qwen4_tp.h"
} // namespace quartz

int main() {
    using namespace minfer::model;
    auto weights = qwen4();
    if (weights.size() != 912)
        throw std::runtime_error("unexpected tensor count");
    for (const auto &[t, slice] : weights) {
        for (unsigned rank : {0u, 1u}) {
            quartz::qz_slice ref;
            const char *name = t.name.c_str();
            const bool sliced = quartz::q40_tp_slice(name, rank, t.rows(), ref);
            const bool host = quartz::q40_host_tensor(name);
            const bool rows = !ref.rows.empty();
            auto expected = host ? Placement::host : Placement::replicated;
            if (sliced)
                expected = rows ? Placement::rows : Placement::columns;
            if (slice.placement != expected)
                throw std::runtime_error(t.name + " placement mismatch");
            const auto &indices = rows ? ref.rows : ref.cols;
            const unsigned unit = rows ? 1 : format(t.type).block;
            size_t index = 0;
            for (auto r : slice.ranges[rank]) {
                for (unsigned i = 0; i < r.count; i += unit) {
                    if (indices.at(index++) != int((r.start + i) / unit))
                        throw std::runtime_error(t.name + " source index mismatch");
                }
            }
            if (index != indices.size())
                throw std::runtime_error(t.name + " slice length mismatch");
        }
    }
    std::puts("Quartz TP2: 912 tensors x 2 ranks, identical placements and index order");
}
