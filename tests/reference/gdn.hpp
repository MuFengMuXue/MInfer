#pragma once

#include "models/qwen4_moe/config.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>

namespace reference {
using namespace minfer;
namespace q4 = model::q4;
using Floats = std::vector<float>;
constexpr unsigned d = q4::state, heads = q4::value_heads / 2, keys = q4::key_heads / 2;
constexpr unsigned channels = q4::conv / 2, values = heads * d, hidden = q4::hidden;
constexpr float epsilon = 1e-6f;

struct Random {
    uint32_t seed;
    unsigned byte() {
        seed = seed * 1664525u + 1013904223u;
        return seed >> 24;
    }
    float value() { return (int(byte()) - 128) / 128.f; }
};

struct Quantized {
    std::vector<int8_t> bytes;
    Floats scales;

    explicit Quantized(std::span<const float> x) : bytes(x.size()), scales(x.size() / 32) {
        for (unsigned b = 0; b < scales.size(); ++b) {
            auto block = x.subspan(32 * b, 32);
            float peak = 0;
            for (float v : block)
                peak = std::max(peak, std::abs(v));
            // gfx906 quantize_value uses reciprocal multiplication and an FMA
            // for the fractional part of roundf. Rounding the quotient first
            // can move a value just below a half-integer onto the tie.
            scales[b] = peak * (1.f / 127.f);
            const float inv = scales[b] ? 1.f / scales[b] : 0.f;
            for (unsigned i = 0; i < 32; ++i) {
                const float whole = std::trunc(block[i] * inv);
                const float fraction = std::fma(block[i], inv, -whole);
                bytes[b * 32 + i] = int8_t(whole + std::round(fraction));
            }
        }
    }
};

// Keep a full, unsliced GGUF tensor. The scalar path derives global head
// indices independently of the loader's range lists and packed layout.
struct Projection {
    model::Weight weight;
    std::string raw;
    unsigned group;

    Projection(model::Weight w, quant::Type type, unsigned group_width, Random &rng)
        : weight(std::move(w)), group(group_width) {
        weight.source.type = type;
        raw.resize(weight.source.bytes());
        const unsigned size = model::format(type).bytes;
        for (size_t i = 0; i < raw.size(); i += size) {
            const uint16_t scale = rng.byte() < 128 ? 0x0c00 : 0x1000;
            std::memcpy(raw.data() + i, &scale, 2);
            for (unsigned j = 2; j < size; ++j)
                raw[i + j] = char(rng.byte());
        }
    }

    Floats apply(unsigned rank, const Quantized &x) const {
        constexpr int lut[] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
        const auto &t = weight.source;
        const bool rows = weight.split.placement == model::Placement::rows;
        const unsigned size = model::format(t.type).bytes;
        auto global = [&](unsigned local) { return (local / group * 2 + rank) * group + local % group; };
        Floats out(t.rows() / (rows ? 2 : 1));
        for (unsigned r = 0; r < out.size(); ++r) {
            const auto row = rows ? global(r) : r;
            double sum = 0;
            for (unsigned b = 0; b < x.scales.size(); ++b) {
                const auto col = rows ? 32 * b : global(32 * b);
                const auto *p = raw.data() + (row * t.shape[0] + col) / 32 * size;
                int dot = 0;
                for (unsigned i = 0; i < 32; ++i) {
                    int w;
                    if (t.type == quant::Type::iq4)
                        w = lut[(uint8_t(p[2 + i % 16]) >> (4 * (i / 16))) & 15];
                    else
                        w = int8_t(p[2 + i]);
                    dot += w * x.bytes[32 * b + i];
                }
                const double scale = p[1] == 12 ? 1.0 / 4096 : 1.0 / 2048;
                sum += dot * scale * x.scales[b];
            }
            out[r] = float(sum);
        }
        return out;
    }
};

struct Parameters {
    Floats filter, bias, decay, norm;
    explicit Parameters(unsigned rank) : filter(channels * 4), bias(heads), decay(heads), norm(d) {
        Random rng{43 + rank};
        for (float &v : filter)
            v = rng.value();
        for (float &v : bias)
            v = rng.value();
        for (float &v : decay)
            v = -1.f + rng.value() * 0.5f;
        bias[0] = 24.f;
        for (unsigned i = 0; i < d; ++i)
            norm[i] = 0.75f + (i % 17) / 32.f;
    }
};

struct Recurrence {
    Floats history = Floats(3 * channels), conv = Floats(channels);
    Floats matrix = Floats(heads * d * d), core = Floats(values), gated = Floats(values);

    void advance(const Parameters &p, const Floats &y, const Floats &ba) {
        auto sigmoid = [](double x) { return 1 / (1 + std::exp(-x)); };
        for (unsigned c = 0; c < channels; ++c) {
            double x = double(y[c]) * p.filter[4 * c + 3];
            for (unsigned i = 0; i < 3; ++i)
                x += double(history[i * channels + c]) * p.filter[4 * c + i];
            conv[c] = float(x * sigmoid(x));
        }
        std::move(history.begin() + channels, history.end(), history.begin());
        std::copy_n(y.begin(), channels, history.begin() + 2 * channels);

        for (unsigned h = 0; h < heads; ++h) {
            const auto *q = conv.data() + h % keys * d;
            const auto *k = q + keys * d;
            const auto *v = conv.data() + 2 * keys * d + h * d;
            double nq = epsilon, nk = epsilon;
            for (unsigned i = 0; i < d; ++i) {
                nq += double(q[i]) * q[i];
                nk += double(k[i]) * k[i];
            }
            const double alpha = double(ba[heads + h]) + p.bias[h];
            const double decay = std::exp(p.decay[h] * std::log1p(std::exp(alpha)));
            const double beta = sigmoid(ba[h]);
            double squares = 0;
            for (unsigned j = 0; j < d; ++j) {
                float *m = matrix.data() + h * d * d + j;
                double prediction = 0;
                for (unsigned i = 0; i < d; ++i)
                    prediction += double(m[i * d]) * k[i];
                const double delta = beta * (v[j] - prediction * decay / std::sqrt(nk));
                double result = 0;
                for (unsigned i = 0; i < d; ++i) {
                    m[i * d] = float(m[i * d] * decay + delta * k[i] / std::sqrt(nk));
                    result += double(m[i * d]) * q[i];
                }
                core[h * d + j] = float(result / std::sqrt(nq * d));
                squares += double(core[h * d + j]) * core[h * d + j];
            }
            for (unsigned j = 0; j < d; ++j) {
                const unsigned i = h * d + j;
                gated[i] = float(core[i] * p.norm[j] * sigmoid(y[channels + i]) /
                                 std::sqrt(squares / d + epsilon));
            }
        }
    }
};
} // namespace reference
