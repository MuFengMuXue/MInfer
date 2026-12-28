// Probe for inject_rms_norm_grouped<2048> variants.  Emits KI protocol lines
// consumed by tools/probe/measure.py and screen.py.

#include "probe.hpp"
#include "models/blocks/residual/residual.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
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
        v = {256, 512, 1024, 2048};
    return v;
}

__global__ void reset_kernel(float *dst, const float *src, size_t n) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = size_t(gridDim.x) * blockDim.x;
    for (size_t j = i; j < n; j += stride)
        dst[j] = src[j];
}

struct Buffers {
    float *injection{}, *block{}, *residual{}, *residual0{}, *weight{}, *output{};
    int8_t *values{};
    float *scales{};
    size_t max_tokens{};
};

void reset_residual(const Buffers &b, unsigned tokens, hipStream_t stream) {
    reset_kernel<<<256, 128, 0, stream>>>(b.residual, b.residual0,
                                          size_t(tokens) * 4 * 2048);
    ck(hipGetLastError(), "reset kernel");
}

struct Snapshot {
    std::vector<float> residual, output, scales;
    std::vector<int8_t> values;
};

Snapshot read_all(const Buffers &b, unsigned tokens, hipStream_t stream) {
    Snapshot s;
    const size_t elems = size_t(tokens) * 4 * 2048;
    const size_t nscales = size_t(tokens) * 4 * 64;
    const size_t nvalues = size_t(tokens) * 8192;
    s.residual.resize(elems);
    s.output.resize(elems);
    s.scales.resize(nscales);
    s.values.resize(nvalues);
    ck(hipMemcpyAsync(s.residual.data(), b.residual, elems * sizeof(float),
                      hipMemcpyDeviceToHost, stream), "read residual");
    ck(hipMemcpyAsync(s.output.data(), b.output, elems * sizeof(float),
                      hipMemcpyDeviceToHost, stream), "read output");
    ck(hipMemcpyAsync(s.scales.data(), b.scales, nscales * sizeof(float),
                      hipMemcpyDeviceToHost, stream), "read scales");
    ck(hipMemcpyAsync(s.values.data(), b.values, nvalues, hipMemcpyDeviceToHost, stream),
       "read values");
    ck(hipStreamSynchronize(stream), "read sync");
    return s;
}

struct Compare {
    bool exact{};
    double maxabs{};
    size_t diff_count{};
    size_t residual_diff{}, output_diff{}, scale_diff{}, value_diff{};
    double output_max{}, scale_max{};
    bool finite{};
};

Compare compare_snaps(const Snapshot &ref, const Snapshot &got) {
    Compare c;
    c.exact = ref.residual.size() == got.residual.size() &&
              ref.output.size() == got.output.size() &&
              ref.scales.size() == got.scales.size() &&
              ref.values.size() == got.values.size() &&
              std::memcmp(ref.residual.data(), got.residual.data(),
                          ref.residual.size() * sizeof(float)) == 0 &&
              std::memcmp(ref.output.data(), got.output.data(),
                          ref.output.size() * sizeof(float)) == 0 &&
              std::memcmp(ref.scales.data(), got.scales.data(),
                          ref.scales.size() * sizeof(float)) == 0 &&
              std::memcmp(ref.values.data(), got.values.data(), ref.values.size()) == 0;
    c.finite = true;
    for (size_t i = 0; i < ref.residual.size(); ++i) {
        if (!std::isfinite(got.residual[i])) c.finite = false;
        if (ref.residual[i] != got.residual[i]) {
            ++c.residual_diff;
            ++c.diff_count;
            c.maxabs = std::max(c.maxabs, std::abs(double(got.residual[i]) - ref.residual[i]));
        }
    }
    for (size_t i = 0; i < ref.output.size(); ++i) {
        if (!std::isfinite(got.output[i])) c.finite = false;
        if (ref.output[i] != got.output[i]) {
            ++c.output_diff;
            ++c.diff_count;
            const double e = std::abs(double(got.output[i]) - ref.output[i]);
            c.output_max = std::max(c.output_max, e);
            c.maxabs = std::max(c.maxabs, e);
        }
    }
    for (size_t i = 0; i < ref.scales.size(); ++i) {
        if (!std::isfinite(got.scales[i])) c.finite = false;
        if (ref.scales[i] != got.scales[i]) {
            ++c.scale_diff;
            ++c.diff_count;
            const double e = std::abs(double(got.scales[i]) - ref.scales[i]);
            c.scale_max = std::max(c.scale_max, e);
            c.maxabs = std::max(c.maxabs, e);
        }
    }
    for (size_t i = 0; i < ref.values.size(); ++i)
        if (ref.values[i] != got.values[i]) {
            ++c.value_diff;
            ++c.diff_count;
        }
    return c;
}

void set_arm(const std::string &arm) {
    const bool legacy = arm.empty() || arm == "base" || arm == "0" || arm == "legacy" ||
                        arm == "copy";
    ck(hipError_t(setenv("MINFER_INJECT_NORM", legacy ? "0" : "1", 1)), "setenv");
}

void launch(const Buffers &b, unsigned tokens, hipStream_t stream) {
    const Groups groups{2048, 4, 1e-6f};
    const quant::Activations x{b.values, b.scales};
    ck(residual::inject_rms_norm_grouped(groups, tokens, b.injection, b.block, b.residual, b.weight,
                               b.output, x, stream), "inject_rms_norm_grouped");
}
} // namespace

int main(int argc, char **argv) {
    std::string visit_file = "visits.txt";
    std::string proj = "inorm";
    std::string base = "legacy";
    std::string cands = "copy,optimized";
    std::string check_arg = "1,3,7,31,32,65,257";
    unsigned reps = 9, warmup = 5, heater_ms = 250;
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
        else if (a == "--check-tokens") check_arg = next();
        else if (a == "--reps") reps = unsigned(std::stoul(next()));
        else if (a == "--warmup") warmup = unsigned(std::stoul(next()));
        else if (a == "--heater-ms") heater_ms = unsigned(std::stoul(next()));
        else {
            std::fprintf(stderr, "unknown option %s\n", a.c_str());
            return 2;
        }
    }

    const auto visits = load_visits(visit_file);
    std::vector<unsigned> checks;
    {
        std::stringstream ss(check_arg);
        std::string item;
        while (std::getline(ss, item, ','))
            if (!item.empty()) checks.push_back(unsigned(std::stoul(item)));
    }
    unsigned max_tokens = 0;
    for (unsigned t : visits) max_tokens = std::max(max_tokens, t);
    for (unsigned t : checks) max_tokens = std::max(max_tokens, t);
    if (!max_tokens) max_tokens = 2048;

    ck(hipSetDevice(0), "set device");
    hipStream_t stream{};
    ck(hipStreamCreate(&stream), "stream");

    Buffers b;
    b.max_tokens = max_tokens;
    auto allocf = [&](float **p, size_t n) { ck(hipMalloc(p, n * sizeof(float)), "malloc"); };
    allocf(&b.injection, size_t(max_tokens) * 4);
    allocf(&b.block, size_t(max_tokens) * 2048);
    const size_t elems = size_t(max_tokens) * 4 * 2048;
    allocf(&b.residual, elems);
    allocf(&b.residual0, elems);
    allocf(&b.weight, 4 * 2048);
    allocf(&b.output, elems);
    allocf(&b.scales, size_t(max_tokens) * 4 * 64);
    ck(hipMalloc(&b.values, size_t(max_tokens) * 8192), "malloc values");

    Rng rng;
    auto upload = [&](float *dst, size_t n, float lo, float hi) {
        std::vector<float> h(n);
        for (size_t i = 0; i < n; ++i)
            h[i] = lo + (hi - lo) * (0.5f * (rng.uniform() + 1.0f));
        ck(hipMemcpy(dst, h.data(), n * sizeof(float), hipMemcpyHostToDevice), "upload");
    };
    upload(b.injection, size_t(max_tokens) * 4, -2.0f, 2.0f);
    upload(b.block, size_t(max_tokens) * 2048, -0.5f, 0.5f);
    upload(b.residual0, elems, -1.0f, 1.0f);
    upload(b.residual, elems, -1.0f, 1.0f);
    upload(b.weight, 4 * 2048, 0.5f, 1.5f);
    ck(hipStreamSynchronize(stream), "initial sync");

    std::vector<std::string> arms;
    {
        std::stringstream ss(cands);
        std::string item;
        while (std::getline(ss, item, ','))
            if (!item.empty() && item != base)
                arms.push_back(item);
    }

    // Warm clocks before any timing and verify the base kernel is finite.
    set_arm(base);
    reset_residual(b, max_tokens, stream);
    for (unsigned i = 0; i < 100; ++i)
        launch(b, max_tokens, stream);
    ck(hipStreamSynchronize(stream), "warmup sync");

    double total_ms = 0;
    unsigned measured = 0;
    bool all_ok = true;
    for (size_t vi = 0; vi < visits.size(); ++vi) {
        const unsigned tokens = visits[vi];
        set_arm(base);
        reset_residual(b, tokens, stream);
        launch(b, tokens, stream);
        ck(hipStreamSynchronize(stream), "ref sync");
        const Snapshot ref = read_all(b, tokens, stream);

        auto measure_arm = [&](const std::string &arm) {
            set_arm(arm);
            // Keep the GPU continuously busy before timing so clocks are at
            // steady state even after host-side comparison work.
            if (heater_ms) {
                const auto start = std::chrono::steady_clock::now();
                for (;;) {
                    for (int k = 0; k < 8; ++k) {
                        reset_residual(b, tokens, stream);
                        launch(b, tokens, stream);
                    }
                    ck(hipStreamSynchronize(stream), "heater sync");
                    const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                        std::chrono::steady_clock::now() - start).count();
                    if (ms >= long(heater_ms))
                        break;
                }
            }
            return probe::measure(
                [&] { launch(b, tokens, stream); },
                stream, warmup, reps,
                [&] { reset_residual(b, tokens, stream); });
        };
        const probe::Stats b1 = measure_arm(base);
        struct Result { std::string arm; probe::Stats s; Compare c; };
        std::vector<Result> results;
        for (const auto &arm : arms)
            results.push_back({arm, measure_arm(arm), {}});
        const probe::Stats b2 = measure_arm(base);
        for (auto &r : results) {
            set_arm(r.arm);
            reset_residual(b, tokens, stream);
            ck(hipMemsetAsync(b.output, 0xFF, size_t(tokens) * 4 * 2048 * sizeof(float),
                              stream), "poison output");
            ck(hipMemsetAsync(b.values, 0xFF, size_t(tokens) * 8192, stream), "poison values");
            ck(hipMemsetAsync(b.scales, 0xFF, size_t(tokens) * 4 * 64 * sizeof(float),
                              stream), "poison scales");
            launch(b, tokens, stream);
            ck(hipStreamSynchronize(stream), "check sync");
            const Snapshot got = read_all(b, tokens, stream);
            r.c = compare_snaps(ref, got);
            if (!r.c.finite) all_ok = false;
            std::printf("INFO v=%zu arm=%s tokens=%u exact=%d maxabs=%.9g diffs=%zu "
                        "rdiff=%zu odiff=%zu omax=%.9g sdiff=%zu smax=%.9g vdiff=%zu finite=%d\n",
                        vi, r.arm.c_str(), tokens, r.c.exact ? 1 : 0, r.c.maxabs,
                        r.c.diff_count, r.c.residual_diff, r.c.output_diff, r.c.output_max,
                        r.c.scale_diff, r.c.scale_max, r.c.value_diff, r.c.finite ? 1 : 0);
        }
        const double base_med = 0.5 * (b1.median + b2.median);
        total_ms += base_med / 1000.0;
        ++measured;
        probe::emit_row(unsigned(vi), 0, proj.c_str(), base.c_str(), b1, true, "base1");
        for (const auto &r : results)
            probe::emit_row(unsigned(vi), 0, proj.c_str(), r.arm.c_str(), r.s, r.c.exact, "cand");
        probe::emit_row(unsigned(vi), 0, proj.c_str(), base.c_str(), b2, true, "base2");
        for (const auto &r : results)
            probe::emit_pair(unsigned(vi), 0, proj.c_str(), r.arm.c_str(), base_med, r.s.median);
    }

    // Tail / odd token correctness checks, compared with the base kernel.
    for (unsigned tokens : checks) {
        set_arm(base);
        reset_residual(b, tokens, stream);
        launch(b, tokens, stream);
        ck(hipStreamSynchronize(stream), "check ref sync");
        const Snapshot ref = read_all(b, tokens, stream);
        for (const auto &arm : arms) {
            set_arm(arm);
            reset_residual(b, tokens, stream);
            ck(hipMemsetAsync(b.output, 0xFF, size_t(tokens) * 4 * 2048 * sizeof(float),
                              stream), "poison output");
            ck(hipMemsetAsync(b.values, 0xFF, size_t(tokens) * 8192, stream), "poison values");
            ck(hipMemsetAsync(b.scales, 0xFF, size_t(tokens) * 4 * 64 * sizeof(float),
                              stream), "poison scales");
            launch(b, tokens, stream);
            ck(hipStreamSynchronize(stream), "check arm sync");
            const Snapshot got = read_all(b, tokens, stream);
            const Compare c = compare_snaps(ref, got);
            if (!c.finite) all_ok = false;
            std::printf("CHECK tokens=%u arm=%s exact=%d maxabs=%.9g diffs=%zu rdiff=%zu "
                        "odiff=%zu omax=%.9g sdiff=%zu smax=%.9g vdiff=%zu finite=%d\n",
                        tokens, arm.c_str(), c.exact ? 1 : 0, c.maxabs, c.diff_count,
                        c.residual_diff, c.output_diff, c.output_max, c.scale_diff,
                        c.scale_max, c.value_diff, c.finite ? 1 : 0);
        }
    }
    probe::emit_summary(unsigned(visits.size()), measured, total_ms, 0.0);
    ck(hipStreamSynchronize(stream), "final sync");
    return all_ok ? 0 : 3;
}
