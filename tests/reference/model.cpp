#include "weights/loader.hpp"
#include "plan/hybrid.hpp"
#include "models/qwen4_moe/config.hpp"
#include "tokenizer/tokenizer.hpp"
#include <iostream>
#include <sstream>

using namespace minfer;
using namespace minfer::model;

void require(bool condition, const char *reason) {
    if (!condition)
        throw std::runtime_error(reason);
}

void fails(auto action, std::string_view reason) {
    try {
        action();
    } catch (const std::exception &e) {
        if (std::string_view(e.what()).contains(reason))
            return;
        throw;
    }
    throw std::logic_error("expected failure " + std::string(reason));
}

void mtp_layout() {
    Metadata meta;
    meta.reals["qwen4exp.rope.freq_base"] = 1e7;
    meta.reals["qwen4exp.attention.layer_norm_rms_epsilon"] = 1e-6;
    const auto draft = q4::configure_mtp(meta, 2052, 2);
    const auto steps = draft.plan.steps();
    require(q4::execution_plan().steps().size() == q4::layers, "trunk excludes MTP");
    require(steps.size() == 1 && steps[0].weight_id == q4::mtp && steps[0].state_id == 0 &&
            steps[0].spec.attention == Attention::qsa && steps[0].spec.ffn == FeedForward::moe,
            "draft block mapping");
    require(draft.storage.layers.size() == 1 && draft.storage.layers[0].kv_rows == 2052 &&
            draft.storage.index_bytes && !draft.storage.history_bytes && draft.hash.heads.empty(),
            "draft owns QSA without GDN or PLE");
    require(!q4::configure_mtp(meta, 2051, 2).storage.index_bytes, "draft QSA unfiltered tail");
}

void placement() {
    const auto weights = qwen4();
    std::array<unsigned, 4> counts{};
    for (const auto &w : weights)
        ++counts[int(w.split.placement)];
    require(counts == std::array<unsigned, 4>{439, 2, 288, 183}, "placement counts");
    PlanOptions options;
    options.row_policy = RowPolicy::compact;
    const auto b = budget(q4::architecture, weights, options);
    require(b.weights[0] == 19103973120 && b.weights[1] == b.weights[0], "Quartz weights");
    require(b.embeddings == 22300831744, "Quartz shared host weights");
    options.available[1] = b.peak[1] - 1;
    fails([&] { budget(q4::architecture, weights, options); }, "HIP 1 short by 1");
    options.available[1] += 1;
    options.host_available = b.pinned - 1;
    fails([&] { budget(q4::architecture, weights, options); }, "pinned host short by 1");
    options = {};
    options.context = 2051;
    require(budget(q4::architecture, weights, options).index == 0, "QSA unfiltered tail");
    options.context = 2052;
    require(budget(q4::architecture, weights, options).index > 0, "QSA first prune");
    options.host_link = true;
    require(budget(q4::architecture, weights, options).pinned > b.pinned, "host staging");
    for (auto w : weights) {
        if (w.source.name == "blk.0.ssm_dt.bias") {
            std::string data(32 * 4, 0);
            for (int i = 0; i < 32; ++i)
                data[4 * i] = char(i);
            std::istringstream file(data);
            std::array<char, 64> out{};
            for (unsigned rank : {0u, 1u}) {
                read_rows(file, w, rank, 0, 1, out, {});
                for (unsigned j = 0; j < 16; ++j)
                    require(out[4 * j] == int(16 * (j / 8) + rank * 8 + j % 8), "GDN V order");
            }
            w.split.ranges[1][0].start = 7;
            fails([&] { validate_slice(w); }, "overlap");
        }
        if (w.source.name == "blk.0.ffn_gate_exps.weight") {
            require(w.split.ranges[1].size() == 256, "expert count");
            require(w.split.ranges[1][255] == Range{255 * 512 + 256, 256}, "last expert rows");
        }
    }
}

void packing() {
    for (auto type : {Type::iq4, Type::q8}) {
        const auto f = format(type);
        Weight w{{"test", {64, 4}, type, 0, 2}, {}};
        std::string data = "ab";
        for (int block = 0; block < 8; ++block)
            data += std::string(2, char(80 + block)) + std::string(f.bytes - 2, char(block));
        std::istringstream file(data);
        for (auto axis : {Placement::rows, Placement::columns}) {
            w.split.placement = axis;
            for (unsigned i : {0u, 1u}) {
                if (axis == Placement::rows)
                    w.split.ranges[i] = {{i, 1}, {2 + i, 1}};
                else
                    w.split.ranges[i] = {{32 * i, 32}};
            }
            validate_slice(w);
            for (unsigned i : {0u, 1u}) {
                std::vector<char> payload(4 * (f.bytes - 2)), scales(8);
                read_rows(file, w, i, 0, axis == Placement::rows ? 2 : 4, payload, scales);
                for (int j = 0; j < 4; ++j) {
                    const int src = axis == Placement::rows ? 4 * (j / 2) + 2 * i + j % 2 : j * 2 + i;
                    require(scales[2 * j] == 80 + src && scales[2 * j + 1] == 80 + src, "scale order");
                    for (unsigned k = 0; k < f.bytes - 2; ++k)
                        require(payload[j * (f.bytes - 2) + k] == src, "packed payload order");
                }
            }
        }
        w.split.ranges[0][0].count = 31;
        fails([&] { validate_slice(w); }, "alignment");
    }
}

void tokenizer(const char *path) {
    Tokenizer t(parse_gguf(path, 0, true).meta);
    require(t.encode("你好 MInfer 123!") == std::vector<uint32_t>{109266, 62424, 220, 16, 17, 18, 0},
            "text ids");
    const std::array<Message, 3> chat{
        {{"user", "你好", {}}, {"assistant", "你好！", {}}, {"user", "MInfer?", {}}}};
    require(t.chat(chat) == std::vector<uint32_t>{248045, 8678,   198,    24342,  286,    4879,   369,
                                                  716,    310,    1496,   13,     248046, 198,    248045,
                                                  846,    198,    109266, 248046, 198,    248045, 74455,
                                                  198,    248068, 248069, 109266, 6115,   248046, 198,
                                                  248045, 846,    198,    53,     10863,  30,     248046,
                                                  198,    248045, 74455,  198,    248068},
            "chat ids");
    require(t.encode("<|im_end|>", true) == std::vector<uint32_t>{248046}, "special token");
    require(t.encode("<|im_end|>").size() > 1, "literal special token");
    fails([&] { t.encode("\xff"); }, "UTF-8");
}

int main(int argc, char **argv) {
    try {
        mtp_layout();
        placement();
        packing();
        if (argc > 1)
            tokenizer(argv[1]);
    } catch (const std::exception &e) {
        std::cerr << e.what() << "\n";
        return 1;
    }
}
