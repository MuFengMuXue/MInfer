#include "engine/hybrid/qwen4_mtp.hpp"
#include "models/qwen4_moe/config.hpp"
#include "tokenizer/tokenizer.hpp"
#include <algorithm>
#include <charconv>
#include <chrono>
#include <cstdlib>
#include <iostream>

using namespace minfer;
using Clock = std::chrono::steady_clock;

static double ms(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

// Force all commit lengths and compare complete mutable histories on both ranks.
static void check_commits(engine::HybridRunner &base, engine::HybridRunner &verify,
                          std::span<const uint32_t> prompt, unsigned width) {
    std::vector<uint32_t> tokens{base.append_greedy(prompt)};
    if (verify.append_greedy(prompt) != tokens.front())
        throw std::runtime_error("initial prediction mismatch");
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
    for (unsigned keep = 1; keep <= width; ++keep) {
        tokens.push_back(base.append_greedy({&tokens.back(), 1}));
        auto attempt = tokens;
        attempt.resize(width);
        if (keep < width)
            attempt[keep] = (tokens[keep] + 1) % model::q4::vocab;
        auto picks = verify.verify_tokens(attempt);
        if (!std::ranges::equal(picks, std::span(tokens).subspan(1)))
            throw std::runtime_error("forced verification mismatch");
        compare();
        verify.session().restore();
    }
    double elapsed = 0;
    constexpr unsigned repeats = 8;
    for (unsigned i = 0; i < repeats; ++i) {
        auto t = Clock::now();
        auto picks = verify.verify_tokens(std::span(tokens).first(width));
        elapsed += ms(t);
        if (picks.size() != width || picks.back() != tokens.back())
            throw std::runtime_error("oracle verification mismatch");
        verify.session().restore();
    }
    std::cerr << "rows=" << width << " forced_prefixes=ok history_bytes=" << expected.size()
              << " oracle_verify_ms=" << elapsed / repeats
              << " oracle_tok_s=" << width * repeats * 1000 / elapsed << '\n';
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
    std::vector<unsigned> widths;
    const char *env = std::getenv("MINFER_MTP_ROWS");
    const std::string_view rows = env ? env : "2";
    for (unsigned i = 2; i <= engine::HybridRunner::max_verify; ++i)
        if (rows == "all" || rows == std::to_string(i))
            widths.push_back(i);
    if (widths.empty())
        throw std::invalid_argument("MINFER_MTP_ROWS must be 2..8 or all");
    unsigned batch = widths.back();
    for (int i = 4; i < argc; ++i) {
        auto &prompt =
            prompts.emplace_back(tokenizer.chat(std::array{Message{"user", argv[i], {}}}, "off"));
        if (prompt.empty() || prompt.size() > 1024)
            throw std::invalid_argument("expected 1..1024 prompt tokens including template");
        batch = std::max(batch, unsigned(prompt.size()));
    }
    PlanOptions options;
    options.batch = batch;
    options.context = batch + steps + widths.back();
    model::ResidentWeights weights;
    model::load(plan, options, weights);
    auto make_runner = [&]() {
        return engine::HybridRunner(weights, model::q4::configure(plan.meta, options.context, batch),
                                    options.context, batch);
    };
    for (unsigned width : widths) {
        auto base = make_runner();
        auto verify = make_runner();
        check_commits(base, verify, prompts.front(), width);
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
        for (unsigned width : widths) {
            auto target = make_runner();
            engine::Qwen4Mtp draft(target, weights, plan.meta);
            auto input = target.append_greedy(prompt);
            if (input != reference.front() || stop(input))
                throw std::runtime_error("prompt prediction mismatch or empty generation");
            const auto start = Clock::now();
            draft.fill(prompt);
            std::cerr << "prompt=" << prompt.size() << " draft_fill_ms=" << ms(start) << '\n';
            unsigned row = prompt.size() - 1, count = 0, hit = 0, proposed = 0, rounds = 0, timed = 0;
            double draft_ms = 0, verify_ms = 0, propose_ms = 0;
            auto consume = [&](uint32_t token) {
                if (++count >= reference.size() || token != reference[count])
                    throw std::runtime_error("greedy mismatch at prediction " + std::to_string(count));
                input = token;
            };
            const auto begin = Clock::now();
            while (count < steps && !stop(input)) {
                if (count + width > steps) {
                    consume(target.append_greedy({&input, 1}));
                    continue;
                }
                const auto t = Clock::now();
                std::vector<uint32_t> tokens{input, draft.propose(input, row)};
                while (tokens.size() < width && !stop(tokens.back()))
                    tokens.push_back(draft.extend(tokens.back()));
                proposed += tokens.size() - 1;
                const unsigned limit = tokens.size() - unsigned(stop(tokens.back()));
                tokens.resize(width);
                const auto verify_start = Clock::now();
                const auto picks = target.verify_tokens(tokens, limit);
                const double v = ms(verify_start);
                row = picks.size() - 1;
                for (auto pick : picks)
                    consume(pick);
                if (!stop(input))
                    draft.catch_up(std::span(tokens).subspan(1, row));
                hit += row + unsigned(limit < width && row + 1 == limit && input == tokens[limit]);
                if (rounds++ >= 4) {
                    ++timed;
                    propose_ms += std::chrono::duration<double, std::milli>(verify_start - t).count();
                    draft_ms += ms(t) - v;
                    verify_ms += v;
                }
            }
            const double elapsed = ms(begin);
            if (count + 1 != reference.size())
                throw std::runtime_error("generation length mismatch");
            std::cerr << "rows=" << width << " accepted=" << hit << "/" << proposed
                      << " rounds=" << rounds << " tok_s=" << count * 1000 / elapsed
                      << " matched=" << count << " timed_rounds=" << timed
                      << " cycle_ms_per_token=" << elapsed / count;
            if (timed)
                std::cerr << " draft_ms=" << draft_ms / timed << " propose_ms=" << propose_ms / timed
                          << " catch_up_ms=" << (draft_ms - propose_ms) / timed
                          << " verify_ms=" << verify_ms / timed;
            if (count > 4)
                std::cerr << " decode_ms=" << decode_ms / (count - 4);
            std::cerr << '\n';
        }
        // All widths matched the same reference. Delimit multiline JSON with NUL.
        if (std::getenv("MINFER_MTP_OUTPUT")) {
            for (auto id : reference) {
                if (stop(id))
                    break;
                std::cout << tokenizer.piece(id);
            }
            std::cout.put('\0');
        }
    }
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 2;
}
