#include "models/blocks/gdn/gdn.hpp"
#include "../reference/gdn.hpp"
#include "../reference/trace.hpp"
#include "runtime/device.hpp"
#include "comm/exchange.hpp"
#include "kernels/gemm/matmul.hpp"
#include "kernels/sampling/sampling.hpp"
#include "weights/loader.hpp"
#include <charconv>
#include <iostream>

namespace {
using namespace reference;
using namespace minfer;
constexpr unsigned tokens = 5;
constexpr gdn::Shape shape{keys, heads, epsilon};
constexpr Tolerance projection{2e-6, 2e-5}, recurrent{2e-7, 2e-5}, gate{4e-6, 3e-5};
static_assert(values == hidden);

struct Fixture {
    std::vector<model::Weight> schema = model::qwen4();
    unsigned layer;
    Random rng;
    Projection qkvz, ba, out;
    Floats input;

    model::Weight find(std::string name) const {
        const auto key = "blk." + std::to_string(layer) + "." + name + ".weight";
        for (const auto &w : schema)
            if (w.source.name == key)
                return w;
        throw std::runtime_error("missing " + key);
    }

    explicit Fixture(unsigned index)
        : layer(index), rng{17 + layer}, qkvz(find("attn_qkv_gate"), quant::Type::iq4, keys * d, rng),
          ba(find("ssm_beta_alpha"), quant::Type::q8, keys, rng),
          out(find("ssm_out"), quant::Type::q8, keys * d, rng), input(tokens * hidden) {
        for (unsigned i = 0; i < input.size(); ++i)
            input[i] = i % 32 ? rng.value() : -1.f;
        // Exact power-of-two input scales keep GEMV and GEMM inputs identical.
        for (auto &v : input)
            v = std::clamp(v, -127.f / 128, 127.f / 128);
        std::fill_n(input.begin() + hidden, 32, 0.f);
    }
};

struct Card : core::ExchangePort {
    int id;
    Parameters p;
    Recurrence cpu;
    std::vector<void *> allocations;
    bool peer{};
    quant::Binding qkvz, ba, out;
    quant::Activations x;
    gdn::State state{};
    gdn::Weights weights{};
    gdn::Outputs outputs{};
    float *input{}, *y{}, *beta_alpha{}, *sum{};
    Floats expected, baseline, final_history, final_state;

    explicit Card(int rank) : id(rank), p(rank) {}
    Card(const Card &) = delete;
    void check(hipError_t e) const { core::check(e, id, "GDN reference"); }
    void select() const { check(hipSetDevice(id)); }

    ~Card() {
        if (hipSetDevice(id) != hipSuccess)
            return;
        if (stream)
            (void)hipStreamSynchronize(stream);
        for (auto ptr : allocations)
            (void)hipFree(ptr);
        if (staging)
            (void)hipHostFree(staging);
        if (peer)
            (void)hipDeviceDisablePeerAccess(1 - id);
        if (sent)
            (void)hipEventDestroy(sent);
        if (arrived)
            (void)hipEventDestroy(arrived);
        if (stream)
            (void)hipStreamDestroy(stream);
    }

    template <class T = float> T *allocate(size_t count, bool uncached = false) {
        void *ptr{};
        if (uncached)
            check(hipExtMallocWithFlags(&ptr, count * sizeof(T), hipDeviceMallocUncached));
        else
            check(hipMalloc(&ptr, count * sizeof(T)));
        allocations.push_back(ptr);
        return static_cast<T *>(ptr);
    }

    float *upload(const Floats &a) {
        auto *ptr = allocate(a.size());
        check(hipMemcpy(ptr, a.data(), a.size() * sizeof(float), hipMemcpyHostToDevice));
        return ptr;
    }

    quant::Binding bind(const Projection &proj) {
        const auto l = proj.weight.local_layout(id, RowPolicy::automatic);
        std::istringstream src(proj.raw);
        std::vector<char> buf(l.allocation_bytes);
        model::read_rows(src, proj.weight, id, 0, l.rows, {buf.data(), l.scale_offset},
                         {buf.data() + l.scale_offset, l.rows * l.scale_stride});
        auto *ptr = allocate<char>(buf.size());
        check(hipMemcpy(ptr, buf.data(), buf.size(), hipMemcpyHostToDevice));
        return {l, ptr, ptr + l.scale_offset};
    }

    void setup(const Fixture &f, Link mode) {
        select();
        if (mode == Link::p2p) {
            auto status = hipDeviceEnablePeerAccess(1 - id, 0);
            if (status == hipErrorPeerAccessAlreadyEnabled)
                (void)hipGetLastError();
            else {
                check(status);
                peer = true;
            }
        } else {
            check(hipHostMalloc(&staging, tokens * hidden * sizeof(float), hipHostMallocPortable));
        }
        check(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
        check(hipEventCreateWithFlags(&sent, hipEventDisableTiming));
        check(hipEventCreateWithFlags(&arrived, hipEventDisableTiming));
        source = allocate<unsigned>(tokens * hidden);
        inbox = allocate<unsigned>(tokens * hidden, mode == Link::p2p);
        sum = allocate(tokens * hidden);
        input = upload(f.input);
        weights = {upload(p.filter), upload(p.bias), upload(p.decay), upload(p.norm)};
        state = {allocate(cpu.history.size()), allocate(cpu.matrix.size())};
        outputs = {allocate(channels), allocate(values), allocate(tokens * values)};
        y = allocate(tokens * (channels + values));
        beta_alpha = allocate(tokens * heads * 2);
        x = {allocate<int8_t>(tokens * hidden), allocate(tokens * hidden / 32)};
        qkvz = bind(f.qkvz);
        ba = bind(f.ba);
        out = bind(f.out);
    }

    void reset() {
        select();
        cpu = {};
        check(hipMemsetAsync(state.history, 0, cpu.history.size() * sizeof(float), stream));
        check(hipMemsetAsync(state.matrix, 0, cpu.matrix.size() * sizeof(float), stream));
    }

    template <class T> std::vector<T> read(const T *ptr, size_t n) {
        std::vector<T> v(n);
        check(hipMemcpyAsync(v.data(), ptr, n * sizeof(T), hipMemcpyDeviceToHost, stream));
        check(hipStreamSynchronize(stream));
        return v;
    }

    Quantized verify_quant(const Trace &trace, unsigned i, std::string name,
                           std::span<const float> data) {
        Quantized q(data);
        trace.check<int8_t>(name + ".bytes", read(x.values + i * hidden, hidden), q.bytes);
        trace.check<float>(name + ".scale", read(x.scales + i * hidden / 32, hidden / 32), q.scales,
                           {1e-9, 2e-6});
        return q;
    }

    void check_final(unsigned layer) {
        select();
        auto history = read(state.history, cpu.history.size());
        auto matrix = read(state.matrix, cpu.matrix.size());
        if (final_state.empty()) {
            final_history = std::move(history);
            final_state = std::move(matrix);
            return;
        }
        Trace trace{{}, layer, unsigned(id), tokens - 1, true};
        trace.check<float>("final_history", history, final_history);
        trace.check<float>("final_state", matrix, final_state);
    }

    void benchmark() {
        select();
        hipEvent_t begin, end;
        check(hipEventCreate(&begin));
        check(hipEventCreate(&end));
        auto step = [&] { check(gdn::step(shape, weights, state, y, beta_alpha, outputs, stream)); };
        for (unsigned i = 0; i < 32; ++i)
            step();
        std::array<float, 9> us;
        for (auto &sample : us) {
            check(hipEventRecord(begin, stream));
            for (unsigned i = 0; i < 100; ++i)
                step();
            check(hipEventRecord(end, stream));
            check(hipEventSynchronize(end));
            float ms;
            check(hipEventElapsedTime(&ms, begin, end));
            sample = ms * 1000 / 100;
        }
        check(hipEventDestroy(end));
        check(hipEventDestroy(begin));
        std::ranges::sort(us);
        std::cout << "GPU=" << id << " gdn_step_median_us=" << us[4] << "\n";
    }

    void batch(const Fixture &f, Trace trace, unsigned start, unsigned count) {
        select();
        check(quant::quantize(input + start * hidden, x, count, hidden, stream));
        check(quant::matmul(qkvz, x, y, count, stream));
        check(quant::matmul(ba, x, beta_alpha, count, stream));
        for (unsigned i = 0; i < count; ++i) {
            trace.token = start + i;
            auto data = std::span(f.input).subspan(trace.token * hidden, hidden);
            auto q = verify_quant(trace, i, "input", data);
            auto ref_y = f.qkvz.apply(id, q);
            auto ref_ba = f.ba.apply(id, q);
            auto *yi = y + i * (channels + values);
            auto *bi = beta_alpha + i * 2 * heads;
            trace.check<float>("qkvz", read(yi, ref_y.size()), ref_y, projection);
            trace.check<float>("beta_alpha", read(bi, ref_ba.size()), ref_ba, projection);
            auto step_out = outputs;
            step_out.gated += i * values;
            check(gdn::step(shape, weights, state, yi, bi, step_out, stream));
            cpu.advance(p, ref_y, ref_ba);
            trace.check<float>("conv", read(outputs.conv, channels), cpu.conv, projection);
            trace.check<float>("history", read(state.history, cpu.history.size()), cpu.history,
                               projection);
            trace.check<float>("state", read(state.matrix, cpu.matrix.size()), cpu.matrix, recurrent);
            trace.check<float>("core", read(outputs.core, values), cpu.core, recurrent);
            trace.check<float>("gated", read(step_out.gated, values), cpu.gated, gate);
        }
        check(quant::quantize(outputs.gated, x, count, values, stream));
        auto *part = reinterpret_cast<float *>(source);
        check(quant::matmul(out, x, part, count, stream));
        expected.clear();
        for (unsigned i = 0; i < count; ++i) {
            trace.token = start + i;
            // Isolate the rounding boundary after the independently checked gate.
            auto actual = read(outputs.gated + i * values, values);
            auto q = verify_quant(trace, i, "output", actual);
            auto partial = f.out.apply(id, q);
            trace.check<float>("partial", read(part + i * hidden, hidden), partial, projection);
            expected.insert(expected.end(), partial.begin(), partial.end());
        }
    }
};

void run(Card (&cards)[2], const Fixture &f, Link mode, std::filesystem::path path,
         std::initializer_list<unsigned> batches) {
    if (!path.empty())
        std::filesystem::create_directories(path);
    for (auto &card : cards)
        card.reset();
    unsigned start = 0;
    for (unsigned count : batches) {
        for (auto &card : cards)
            card.batch(f, {path, f.layer, unsigned(card.id), start}, start, count);
        const auto words = count * hidden;
        try {
            for (int r : {0, 1})
                core::send_buffer(mode, r, cards[r], cards[1 - r], words);
            for (int r : {0, 1}) {
                auto &card = cards[r];
                card.select();
                core::receive_buffer(mode, r, cards[1 - r], card, words);
                auto *local = reinterpret_cast<float *>(card.source);
                auto *remote = reinterpret_cast<float *>(card.inbox);
                card.check(
                    sum_tp2(r ? remote : local, r ? local : remote, card.sum, words, card.stream));
            }
            for (auto &card : cards) {
                card.select();
                card.check(hipStreamSynchronize(card.stream));
            }
        } catch (const std::exception &e) {
            // A peer may still be writing the other rank's inbox.
            std::cerr << e.what() << std::endl;
            std::_Exit(3);
        }
        Floats reference_sum(words);
        for (unsigned i = 0; i < words; ++i)
            reference_sum[i] = cards[0].expected[i] + cards[1].expected[i];
        Floats first;
        for (auto &card : cards) {
            card.select();
            auto result = card.read(card.sum, words);
            Trace trace{path, f.layer, unsigned(card.id), start};
            for (unsigned i = 0; i < count; ++i) {
                trace.token = start + i;
                auto actual = std::span(result).subspan(i * hidden, hidden);
                trace.check<float>("sum", actual, std::span(reference_sum).subspan(i * hidden, hidden),
                                   {4e-6, 2e-5});
                if (!card.baseline.empty())
                    Trace{{}, f.layer, unsigned(card.id), start + i}.check<float>(
                        "prefill", actual,
                        std::span(card.baseline).subspan((start + i) * hidden, hidden), {4e-6, 2e-5});
            }
            if (count == tokens)
                card.baseline = result;
            if (!card.id)
                first = result;
            else
                Trace{{}, f.layer, 1, start, true}.check<float>("replicas", result, first);
        }
        start += count;
    }
    for (auto &card : cards)
        card.check_final(f.layer);
}
} // namespace

int main(int argc, char **argv) {
    try {
        if (argc < 2 || argc > 4)
            throw std::invalid_argument("expected auto|p2p|host [layer [dump-directory]]");
        Link requested = Link::automatic;
        std::string_view mode = argv[1];
        if (mode == "p2p")
            requested = Link::p2p;
        else if (mode == "host")
            requested = Link::host;
        else if (mode != "auto")
            throw std::invalid_argument("invalid link");
        unsigned layer = 0;
        if (argc >= 3) {
            std::string_view value(argv[2]);
            const auto end = value.data() + value.size();
            const auto parsed = std::from_chars(value.data(), end, layer);
            if (parsed.ec != std::errc{} || parsed.ptr != end)
                throw std::invalid_argument("invalid layer");
        }
        if (layer >= q4::layers || q4::layer(layer).attention != q4::Attention::gdn)
            throw std::invalid_argument("expected a GDN layer");
        auto link = preflight({requested, 8}).link;
        // The fixture allocates under 16 MiB of local weights and state per rank.
        core::inspect_devices(16u << 20);
        Fixture f(layer);
        Card cards[2]{Card(0), Card(1)};
        for (auto &card : cards)
            card.setup(f, link);
        run(cards, f, link, argc == 4 ? argv[3] : "", {5});
        run(cards, f, link, {}, {2, 3});
        run(cards, f, link, {}, {1, 1, 1, 1, 1});
        for (auto &card : cards)
            card.benchmark();
        std::cout << "layer=" << layer << " link=" << (link == Link::p2p ? "p2p" : "host")
                  << " tokens=5 prefill, split and decode passed\n";
    } catch (const PendingWork &e) {
        std::cerr << e.what() << std::endl;
        std::_Exit(3);
    } catch (const std::exception &e) {
        std::cerr << e.what() << "\n";
        return 1;
    }
}
