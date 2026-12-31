#include "engine/hybrid/qwen4_mtp.hpp"
#include "models/qwen4_moe/config.hpp"
#include "tokenizer/tokenizer.hpp"
#include <algorithm>
#include <charconv>
#include <chrono>
#include <iostream>

using namespace minfer;
using Clock = std::chrono::steady_clock;

static double ms(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

// Force both outcomes from the same prefix, independently of draft accuracy.
// Check the complete two-rank mutable history, not just the winning token.
static void check_commits(engine::HybridRunner &base, engine::HybridRunner &verify,
                          std::span<const uint32_t> prompt) {
    const auto input = base.append_greedy(prompt);
    if (verify.append_greedy(prompt) != input)
        throw std::runtime_error("initial prediction mismatch");
    const auto next = base.append_greedy({&input, 1});
    std::vector<char> expected(base.session().checkpoint_bytes()), actual(expected.size());
    auto compare = [&] {
        auto &a = base.session();
        auto &b = verify.session();
        if (a.position() != b.position() || !std::ranges::equal(a.recent(), b.recent()))
            throw std::runtime_error("verification prefix mismatch");
        a.save_history(expected);
        b.save_history(actual);
        if (actual != expected)
            throw std::runtime_error("verification history mismatch at position " +
                                     std::to_string(a.position()));
    };
    const auto wrong = (next + 1) % model::q4::vocab;
    if (verify.verify_pair({input, wrong})[0] != next)
        throw std::runtime_error("forced rejection mismatch");
    compare();
    verify.session().restore();
    const auto bonus = base.append_greedy({&next, 1});
    if (verify.verify_pair({input, next}) != std::array{next, bonus})
        throw std::runtime_error("forced acceptance mismatch");
    compare();
    std::cerr << "forced_reject_undo_accept=ok history_bytes=" << expected.size() << '\n';
}

// Compare complete speculative generations with an independent greedy session.
int main(int argc, char **argv) try {
    if (argc < 5)
        throw std::invalid_argument("usage: MInfer-mtp-probe MODEL PLE STEPS PROMPT [PROMPT ...]");
    unsigned steps{};
    const std::string_view arg(argv[3]);
    auto [end, ec] = std::from_chars(arg.begin(), arg.end(), steps);
    if (ec != std::errc{} || end != arg.end() || !steps || steps > 65536)
        throw std::invalid_argument("steps must be in 1..65536");
    auto plan = model::open_model(argv[1], argv[2]);
    if (plan.arch.name != "qwen4exp")
        throw std::invalid_argument("expected Qwen4");
    model::Tokenizer tokenizer(plan.meta);
    const auto eos = plan.meta.number("tokenizer.ggml.eos_token_id");
    auto stop = [&](uint32_t t) { return t == eos || t == plan.arch.additional_eos; };
    std::vector<std::vector<uint32_t>> prompts;
    unsigned batch = 2;
    for (int i = 4; i < argc; ++i) {
        auto &prompt = prompts.emplace_back(tokenizer.chat(std::array{Message{"user", argv[i], {}}}, "off"));
        if (prompt.empty() || prompt.size() > 1024)
            throw std::invalid_argument("expected 1..1024 prompt tokens including template");
        batch = std::max(batch, unsigned(prompt.size()));
    }
    PlanOptions options;
    options.batch = batch;
    options.context = batch + steps + 1;
    model::ResidentWeights weights;
    model::load(plan, options, weights);
    auto make_runner = [&]() {
        return engine::HybridRunner(weights, model::q4::configure(plan.meta, options.context, batch),
                                    options.context, batch);
    };
    {
        auto base = make_runner();
        auto verify = make_runner();
        check_commits(base, verify, prompts.front());
    }
    for (auto &prompt : prompts) {
        std::vector<uint32_t> reference;
        double decode_ms = 0;
        {
            auto base = make_runner();
            reference.push_back(base.append_greedy(prompt));
            while (reference.size() <= steps && !stop(reference.back())) {
                const auto t = Clock::now();
                auto next = base.append_greedy({&reference.back(), 1});
                if (reference.size() > 4)
                    decode_ms += ms(t);
                reference.push_back(next);
            }
        }
        auto target = make_runner();
        engine::Qwen4Mtp draft(target, weights, plan.meta);
        auto input = target.append_greedy(prompt);
        if (input != reference.front() || stop(input))
            throw std::runtime_error("prompt prediction mismatch or empty generation");
        const auto start = Clock::now();
        draft.fill(prompt);
        std::cerr << "prompt=" << prompt.size() << " draft_fill_ms=" << ms(start) << '\n';
        unsigned row = prompt.size() - 1, count = 0, hit = 0, rounds = 0, timed = 0;
        double draft_ms = 0, pair_ms = 0;
        auto consume = [&](uint32_t token) {
            if (++count >= reference.size() || token != reference[count])
                throw std::runtime_error("greedy mismatch at prediction " + std::to_string(count));
            input = token;
        };
        const auto begin = Clock::now();
        while (count < steps && !stop(input)) {
            if (count + 1 == steps) {
                consume(target.append_greedy({&input, 1}));
                break;
            }
            auto t = Clock::now();
            const auto proposal = draft.propose(input, row);
            const double d = ms(t);
            t = Clock::now();
            const auto picks = target.verify_pair({input, proposal});
            const double v = ms(t);
            if (rounds++ >= 4) {
                ++timed;
                draft_ms += d;
                pair_ms += v;
            }
            if (proposal == picks[0]) {
                ++hit;
                consume(proposal);
                if (stop(input))
                    break;
                draft.catch_up(proposal);
                consume(picks[1]);
                row = 1;
            } else {
                consume(picks[0]);
                row = 0;
            }
        }
        const double elapsed = ms(begin);
        if (count + 1 != reference.size())
            throw std::runtime_error("generation length mismatch");
        std::cerr << "accepted=" << hit << "/" << rounds << " matched=" << count
                  << " timed_rounds=" << timed << " cycle_ms_per_token=" << elapsed / count;
        if (timed)
            std::cerr << " draft_ms=" << draft_ms / timed << " verify_ms=" << pair_ms / timed;
        if (count > 4)
            std::cerr << " decode_ms=" << decode_ms / (count - 4);
        std::cerr << '\n';
    }
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 2;
}
