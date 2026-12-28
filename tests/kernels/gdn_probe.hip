// GDN scan probe using the production gdn::apply path. Emits KI protocol lines
// consumed by tools/probe/measure.py and screen.py.

#include "models/blocks/gdn/gdn.hpp"
#include "probe.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

using namespace minfer;

namespace {
void ck(hipError_t e, const char *what) {
    if (e != hipSuccess) {
        std::fprintf(stderr, "%s: %s\n", what, hipGetErrorString(e));
        std::exit(1);
    }
}

struct Rng {
    uint32_t s = 0x12345678u;
    float uniform() {
        s ^= s << 13;
        s ^= s >> 17;
        s ^= s << 5;
        return (float(s >> 8) / 16777216.0f) * 2.0f - 1.0f;
    }
};

struct Buffers {
    float *qkvz{}, *ba{}, *conv{}, *core{}, *gated{}, *matrix{}, *history{};
    float *wconv{}, *wbias{}, *wa{}, *wnorm{};
    float *matrix0{}, *history0{}, *scratch{};
    size_t qkvz_n{}, ba_n{}, conv_n{}, core_n{}, gated_n{}, matrix_n{}, history_n{};
};

std::vector<unsigned> load_visits(const std::string &path) {
    std::vector<unsigned> v;
    std::ifstream f(path);
    std::string line;
    while (std::getline(f, line)) {
        if (line.empty() || line[0] == '#')
            continue;
        std::istringstream ss(line);
        unsigned n = 0;
        if (ss >> n && n)
            v.push_back(n);
    }
    if (v.empty())
        v = {256, 2048};
    return v;
}

gdn::Scan make_scan(const std::string &arm, unsigned tokens, float *scratch) {
    gdn::Scan s;
    s.scratch = scratch;
    s.tile_conv = true;
    s.lanes_per_column = 8;
    if (arm == "lpc4")
        s.lanes_per_column = 4;
    else if (arm == "lpc8")
        s.lanes_per_column = 8;
    else if (arm == "lpc16")
        s.lanes_per_column = 16;
    else if (arm == "ct")
        s.colthread = true;
    else if (arm == "ct16") {
        s.colthread = true;
        s.colthread_columns = 16;
    } else if (arm == "ct32") {
        s.colthread = true;
        s.colthread_columns = 32;
    } else {
        std::fprintf(stderr, "unknown arm: %s\n", arm.c_str());
        std::exit(2);
    }
    (void)tokens;
    return s;
}

const gdn::Shape shape{8, 16, 1e-6f};

std::vector<float> read_all(const Buffers &b, size_t tokens) {
    const size_t conv = tokens * shape.channels();
    const size_t core = tokens * shape.values * gdn::Shape::width;
    std::vector<float> out(conv + 2 * core + b.matrix_n + b.history_n);
    size_t at = 0;
    ck(hipMemcpy(out.data() + at, b.conv, conv * sizeof(float), hipMemcpyDeviceToHost), "read conv");
    at += conv;
    ck(hipMemcpy(out.data() + at, b.core, core * sizeof(float), hipMemcpyDeviceToHost), "read core");
    at += core;
    ck(hipMemcpy(out.data() + at, b.gated, core * sizeof(float), hipMemcpyDeviceToHost), "read gated");
    at += core;
    ck(hipMemcpy(out.data() + at, b.matrix, b.matrix_n * sizeof(float), hipMemcpyDeviceToHost), "read matrix");
    at += b.matrix_n;
    ck(hipMemcpy(out.data() + at, b.history, b.history_n * sizeof(float), hipMemcpyDeviceToHost), "read history");
    return out;
}

__global__ void reset_state_kernel(float *matrix, const float *matrix0, size_t matrix_n,
                                   float *history, const float *history0, size_t history_n) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = size_t(gridDim.x) * blockDim.x;
    for (size_t j = i; j < matrix_n; j += stride)
        matrix[j] = matrix0[j];
    for (size_t j = i; j < history_n; j += stride)
        history[j] = history0[j];
}

void reset_state(const Buffers &b, hipStream_t stream) {
    reset_state_kernel<<<256, 128, 0, stream>>>(b.matrix, b.matrix0, b.matrix_n,
                                               b.history, b.history0, b.history_n);
    ck(hipGetLastError(), "reset state kernel");
}
} // namespace

int main(int argc, char **argv) {
    std::string visit_file = "visits.txt";
    std::string proj = "gdn";
    std::string base = "lpc8";
    std::string cands = "lpc16";
    unsigned reps = 9, warmup = 2;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (++i >= argc) {
                std::fprintf(stderr, "missing value for %s\n", a.c_str());
                std::exit(2);
            }
            return argv[i];
        };
        if (a == "--visit-file") visit_file = next();
        else if (a == "--proj") proj = next();
        else if (a == "--base") base = next();
        else if (a == "--cands") cands = next();
        else if (a == "--reps") reps = unsigned(std::stoul(next()));
        else if (a == "--warmup") warmup = unsigned(std::stoul(next()));
        else {
            std::fprintf(stderr, "unknown option %s\n", a.c_str());
            return 2;
        }
    }

    const auto visits = load_visits(visit_file);
    const unsigned max_tokens = *std::max_element(visits.begin(), visits.end());
    const unsigned values = shape.values, keys = shape.keys, width = gdn::Shape::width;
    const unsigned channels = shape.channels();
    const unsigned stride = channels + values * width;

    ck(hipSetDevice(0), "set device");
    hipStream_t stream{};
    ck(hipStreamCreate(&stream), "stream");

    Buffers b;
    b.qkvz_n = size_t(max_tokens) * stride;
    b.ba_n = size_t(max_tokens) * 2 * values;
    b.conv_n = size_t(max_tokens) * channels;
    b.core_n = size_t(max_tokens) * values * width;
    b.gated_n = b.core_n;
    b.matrix_n = size_t(values) * width * width;
    b.history_n = size_t(3) * channels;

    auto alloc = [&](float **p, size_t n) {
        ck(hipMalloc(p, n * sizeof(float)), "malloc");
    };
    alloc(&b.qkvz, b.qkvz_n); alloc(&b.ba, b.ba_n);
    alloc(&b.conv, b.conv_n); alloc(&b.core, b.core_n); alloc(&b.gated, b.gated_n);
    alloc(&b.matrix, b.matrix_n); alloc(&b.history, b.history_n);
    alloc(&b.matrix0, b.matrix_n); alloc(&b.history0, b.history_n);
    alloc(&b.wconv, size_t(channels) * 4); alloc(&b.wbias, values);
    alloc(&b.wa, values); alloc(&b.wnorm, width);
    const size_t scratch_n = gdn::Scan{.lanes_per_column = 8}.floats(shape, max_tokens);
    alloc(&b.scratch, scratch_n);

    Rng rng;
    auto upload = [&](float *dst, size_t n, auto gen) {
        std::vector<float> h(n);
        for (size_t i = 0; i < n; ++i) h[i] = gen(i);
        ck(hipMemcpy(dst, h.data(), n * sizeof(float), hipMemcpyHostToDevice), "upload");
    };
    upload(b.qkvz, b.qkvz_n, [&](size_t) { return rng.uniform() * 0.5f; });
    upload(b.ba, b.ba_n, [&](size_t) { return rng.uniform() * 0.5f; });
    upload(b.wconv, size_t(channels) * 4, [&](size_t) { return rng.uniform() * 0.1f; });
    upload(b.wbias, values, [&](size_t) { return 0.0f; });
    upload(b.wa, values, [&](size_t) { return -0.1f; });
    upload(b.wnorm, width, [&](size_t) { return 1.0f; });
    std::vector<float> init_m(b.matrix_n), init_h(b.history_n);
    for (auto &x : init_m) x = rng.uniform() * 0.01f;
    for (auto &x : init_h) x = rng.uniform() * 0.01f;
    ck(hipMemcpy(b.matrix0, init_m.data(), b.matrix_n * sizeof(float), hipMemcpyHostToDevice), "matrix0");
    ck(hipMemcpy(b.history0, init_h.data(), b.history_n * sizeof(float), hipMemcpyHostToDevice), "history0");

    std::vector<std::string> arms;
    {
        std::stringstream ss(cands);
        std::string item;
        while (std::getline(ss, item, ','))
            if (!item.empty() && item != base)
                arms.push_back(item);
    }

    const gdn::Weights w{b.wconv, b.wbias, b.wa, b.wnorm};
    const gdn::Outputs out{b.conv, b.core, b.gated};
    const gdn::State st{b.history, b.matrix};

    double total_ms = 0;
    unsigned measured = 0;
    for (size_t vi = 0; vi < visits.size(); ++vi) {
        const unsigned tokens = visits[vi];
        const auto scan_base = make_scan(base, tokens, b.scratch);

        // Reference output from the base arm with fresh state.
        reset_state(b, stream);
        ck(gdn::apply(shape, w, st, b.qkvz, b.ba, out, tokens, stream, scan_base), "base ref");
        ck(hipStreamSynchronize(stream), "base ref sync");
        const auto ref = read_all(b, tokens);

        auto measure_arm = [&](const std::string &arm) {
            const auto scan = make_scan(arm, tokens, b.scratch);
            return probe::measure(
                [&] { ck(gdn::apply(shape, w, st, b.qkvz, b.ba, out, tokens, stream, scan), "apply"); },
                stream, warmup, reps, [&] { reset_state(b, stream); });
        };

        const probe::Stats b1 = measure_arm(base);
        struct Result { std::string arm; probe::Stats s; bool exact{}; double maxabs{}; };
        std::vector<Result> results;
        for (const auto &arm : arms)
            results.push_back({arm, measure_arm(arm)});
        const probe::Stats b2 = measure_arm(base);
        for (auto &r : results) {
            const auto scan = make_scan(r.arm, tokens, b.scratch);
            reset_state(b, stream);
            ck(gdn::apply(shape, w, st, b.qkvz, b.ba, out, tokens, stream, scan), "check run");
            ck(hipStreamSynchronize(stream), "check sync");
            const auto got = read_all(b, tokens);
            r.exact = got.size() == ref.size() &&
                      std::memcmp(got.data(), ref.data(), got.size() * sizeof(float)) == 0;
            for (size_t i = 0; i < got.size() && i < ref.size(); ++i)
                r.maxabs = std::max(r.maxabs, std::abs(double(got[i]) - double(ref[i])));
            std::printf("INFO v=%zu arm=%s maxabs=%.9g\n", vi, r.arm.c_str(), r.maxabs);
        }
        const double base_med = 0.5 * (b1.median + b2.median);
        total_ms += base_med;
        ++measured;
        probe::emit_row(unsigned(vi), 0, proj.c_str(), base.c_str(), b1, true, "base1");
        for (const auto &r : results)
            probe::emit_row(unsigned(vi), 0, proj.c_str(), r.arm.c_str(), r.s, r.exact, "cand");
        probe::emit_row(unsigned(vi), 0, proj.c_str(), base.c_str(), b2, true, "base2");
        for (const auto &r : results)
            probe::emit_pair(unsigned(vi), 0, proj.c_str(), r.arm.c_str(), base_med, r.s.median);
    }
    probe::emit_summary(unsigned(visits.size()), measured, total_ms, 0.0);
    ck(hipStreamSynchronize(stream), "final sync");
    return 0;
}
