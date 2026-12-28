#pragma once

// Small helper for standalone MInfer kernel probes. The probe links a HIP stream, loads its inputs
// once, runs baseline/candidate arms in ABBA order, and prints the KI protocol consumed by
// tools/probe/measure.py.

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace minfer::probe {

struct Stats {
    double median = 0;
    double lo = 0;
    double hi = 0;
    double p10 = 0;
    double p90 = 0;
};

inline void check(hipError_t status, const char *what) {
    if (status != hipSuccess)
        throw std::runtime_error(std::string(what) + ": " + hipGetErrorString(status));
}

inline double quantile(const std::vector<double> &sorted, double q) {
    if (sorted.empty())
        return 0;
    if (sorted.size() == 1)
        return sorted.front();
    const double pos = std::clamp(q, 0.0, 1.0) * double(sorted.size() - 1);
    const auto lo = size_t(pos);
    const auto hi = std::min(lo + 1, sorted.size() - 1);
    const double t = pos - double(lo);
    return sorted[lo] * (1.0 - t) + sorted[hi] * t;
}

inline Stats summarize(std::vector<double> samples) {
    if (samples.empty())
        return {};
    std::sort(samples.begin(), samples.end());
    return {quantile(samples, 0.5), samples.front(), samples.back(),
            quantile(samples, 0.1), quantile(samples, 0.9)};
}

template <class Launch, class Flush>
Stats measure_impl(Launch &&launch, hipStream_t stream, unsigned warmup, unsigned reps,
                   Flush &&flush) {
    for (unsigned i = 0; i < warmup; ++i) {
        flush();
        launch();
        check(hipGetLastError(), "probe warmup launch");
    }
    check(hipStreamSynchronize(stream), "probe warmup sync");

    hipEvent_t start{}, end{};
    check(hipEventCreate(&start), "create start event");
    check(hipEventCreate(&end), "create end event");
    std::vector<double> samples;
    samples.reserve(reps);
    for (unsigned i = 0; i < reps; ++i) {
        flush();
        check(hipEventRecord(start, stream), "record start event");
        launch();
        check(hipGetLastError(), "probe launch");
        check(hipEventRecord(end, stream), "record end event");
        check(hipEventSynchronize(end), "sync end event");
        float ms = 0;
        check(hipEventElapsedTime(&ms, start, end), "elapsed probe event");
        samples.push_back(double(ms) * 1000.0);
    }
    check(hipEventDestroy(start), "destroy start event");
    check(hipEventDestroy(end), "destroy end event");
    return summarize(std::move(samples));
}

// Measures `launch` in microseconds. If `flush` is provided it runs before each launch, outside
// the event interval, so kernel time stays comparable across arms.
template <class Launch>
Stats measure(Launch &&launch, hipStream_t stream, unsigned warmup, unsigned reps) {
    return measure_impl(std::forward<Launch>(launch), stream, warmup, reps, [] {});
}

template <class Launch, class Flush>
Stats measure(Launch &&launch, hipStream_t stream, unsigned warmup, unsigned reps,
              Flush &&flush) {
    return measure_impl(std::forward<Launch>(launch), stream, warmup, reps,
                        std::forward<Flush>(flush));
}

inline void emit_row(unsigned visit, unsigned layer, const char *proj, const char *arm,
                     const Stats &s, bool exact, const char *role) {
    std::printf("KI v=%u L=%u P=%s arm=%s us=%.3f lo=%.3f hi=%.3f p10=%.3f p90=%.3f exact=%d "
                "role=%s\n",
                visit, layer, proj, arm, s.median, s.lo, s.hi, s.p10, s.p90, exact ? 1 : 0,
                role);
}

inline void emit_pair(unsigned visit, unsigned layer, const char *proj, const char *arm,
                      double base_us, double cand_us) {
    std::printf("KI_PAIR v=%u L=%u P=%s arm=%s b=%.3f c=%.3f\n", visit, layer, proj, arm,
                base_us, cand_us);
}

inline void emit_summary(unsigned visits, unsigned measured, double total_ms,
                         double preempt_frac) {
    std::printf("#KISUM visits=%u measured=%u total_ms=%.3f preempt=%.4f\n", visits, measured,
                total_ms, preempt_frac);
}

inline bool equal_bytes(const void *a, const void *b, size_t bytes) {
    return std::memcmp(a, b, bytes) == 0;
}

template <class T> inline bool all_finite(const std::vector<T> &values) {
    return std::all_of(values.begin(), values.end(),
                       [](const T &v) { return std::isfinite(double(v)); });
}

// Fills an output buffer with a sentinel so an unwritten region fails the finite/exact check.
template <class T> inline void poison(std::vector<T> &values) {
    std::memset(values.data(), 0xFF, values.size() * sizeof(T));
}

} // namespace minfer::probe
