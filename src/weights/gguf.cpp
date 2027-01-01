#include "weights/gguf.hpp"

#include <algorithm>
#include <bit>
#include <format>
#include <fstream>
#include <set>

namespace minfer::model {
namespace {
using std::runtime_error;
static_assert(std::endian::native == std::endian::little);

class Reader {
    uint64_t nt{};
    std::ifstream file;
    uint64_t size;
    uint64_t pos = 0;

    void read(char *dest, uint64_t n) {
        if (n > size - pos || pos + n > (256ULL << 20) || !file.read(dest, n))
            throw runtime_error("truncated or oversized GGUF header");
        pos += n;
    }

    template <class T> T get() {
        T value{};
        read(reinterpret_cast<char *>(&value), sizeof(value));
        return value;
    }

    std::string string(uint64_t limit = 16 << 20) {
        const auto n = get<uint64_t>();
        if (n > limit || n > size - pos)
            throw runtime_error("invalid string length");
        std::string out(n, '\0');
        read(out.data(), n);
        return out;
    }

    uint64_t scalar(uint32_t type) {
        switch (type) {
        case 0:
        case 1:
        case 7:
            return get<uint8_t>();
        case 2:
        case 3:
            return get<uint16_t>();
        case 4:
        case 5:
        case 6:
            return get<uint32_t>();
        case 10:
        case 11:
        case 12:
            return get<uint64_t>();
        default:
            throw runtime_error("unknown metadata type " + std::to_string(type));
        }
    }

    void metadata(Metadata &meta, uint64_t count) {
        uint64_t numeric_elements = 0;
        std::set<std::string> seen;
        for (uint64_t i = 0; i < count; ++i) {
            const auto key = string(1024);
            if (!seen.insert(key).second)
                throw runtime_error("duplicate metadata " + key);
            const auto type = get<uint32_t>();
            if (type == 8) {
                meta.strings.emplace(key, string());
            } else if (type == 9) {
                const auto element = get<uint32_t>();
                const auto n = get<uint64_t>();
                if (n > 2000000 || n > size - pos)
                    throw runtime_error("invalid array " + key);
                if (element == 8) {
                    for (uint64_t j = 0; j < n; ++j) {
                        auto value = string();
                        if (key == "tokenizer.ggml.tokens")
                            meta.tokens.push_back(std::move(value));
                        else if (key == "tokenizer.ggml.merges")
                            meta.merges.push_back(std::move(value));
                    }
                } else {
                    // Architecture keys can precede general.architecture.
                    // Bound the decoded size as small integers expand to uint64_t.
                    numeric_elements += n;
                    if (numeric_elements > (256ULL << 20) / sizeof(uint64_t))
                        throw runtime_error("numeric metadata exceeds memory limit");
                    auto &array = meta.arrays[key];
                    array.reserve(n);
                    for (uint64_t j = 0; j < n; ++j)
                        array.push_back(scalar(element));
                }
            } else {
                auto value = scalar(type);
                if (type == 6)
                    meta.reals.emplace(key, std::bit_cast<float>(uint32_t(value)));
                else if (type == 12)
                    meta.reals.emplace(key, std::bit_cast<double>(value));
                else
                    meta.numbers.emplace(key, value);
            }
        }
    }

public:
    explicit Reader(const std::filesystem::path &path) : file(path, std::ios::binary) {
        if (!file)
            throw runtime_error("cannot open shard");
        size = std::filesystem::file_size(path);
    }

    Metadata header() {
        if (get<uint32_t>() != 0x46554747 || get<uint32_t>() != 3)
            throw runtime_error("expected GGUF v3");
        nt = get<uint64_t>();
        const auto nk = get<uint64_t>();
        if (nt > 100000 || nk > 100000)
            throw runtime_error("invalid GGUF counts");
        Metadata meta;
        metadata(meta, nk);
        return meta;
    }

    std::vector<Tensor> directory(const Metadata &meta, unsigned shard) {
        std::vector<Tensor> tensors;
        const auto alignment =
            meta.numbers.contains("general.alignment") ? meta.number("general.alignment") : 32;
        if (!std::has_single_bit(alignment) || alignment > (1 << 20))
            throw runtime_error("invalid alignment");
        for (uint64_t i = 0; i < nt; ++i) {
            Tensor t{};
            t.shard = shard;
            t.name = string(128);
            const auto dims = get<uint32_t>();
            if (!dims || dims > 4)
                throw runtime_error(t.name + " invalid dimensions");
            for (unsigned j = 0; j < dims; ++j)
                t.shape.push_back(get<uint64_t>());
            t.type = Type(get<uint32_t>());
            t.offset = get<uint64_t>();
            if (t.offset % alignment)
                throw runtime_error(t.name + " unaligned offset");
            tensors.push_back(std::move(t));
        }
        std::ranges::sort(tensors, {}, &Tensor::offset);
        const uint64_t base = (pos + alignment - 1) & ~(alignment - 1);
        uint64_t end = base;
        for (auto &t : tensors) {
            try {
                const uint64_t bytes = t.bytes();
                if (base > size || t.offset > size - base || bytes > size - base - t.offset)
                    throw runtime_error("truncated tensor");
                t.offset += base;
                if (t.offset < end)
                    throw runtime_error("overlapping tensors");
                end = t.offset + bytes;
            } catch (const runtime_error &e) {
                throw runtime_error(t.name + " " + e.what());
            }
        }
        return tensors;
    }
};

unsigned shard_count(const Metadata &meta, unsigned id, size_t tensors) {
    if (!id && !meta.numbers.contains("split.count") && !meta.numbers.contains("split.no") &&
        !meta.numbers.contains("split.tensors.count"))
        return 1;

    const auto count = meta.number("split.count");
    if (!count || count > tensors || meta.number("split.no") != id ||
        meta.number("split.tensors.count") != tensors)
        throw runtime_error("invalid split metadata");
    return count;
}

std::vector<std::filesystem::path> shard_paths(const std::filesystem::path &first, unsigned count) {
    const auto suffix = std::format("-00001-of-{:05}.gguf", count);
    auto prefix = first.string();
    if (!prefix.ends_with(suffix))
        throw runtime_error("expected first shard *" + suffix);
    prefix.resize(prefix.size() - suffix.size());

    std::vector<std::filesystem::path> files{first};
    for (unsigned n = 2; n <= count; ++n)
        files.emplace_back(std::format("{}-{:05}-of-{:05}.gguf", prefix, n, count));
    return files;
}

} // namespace

uint64_t Metadata::number(const std::string &key) const {
    if (!numbers.contains(key))
        throw runtime_error("missing " + key);
    return numbers.at(key);
}

Shard parse_gguf(const std::filesystem::path &path, unsigned shard, bool vocab_only) {
    try {
        Reader reader(path);
        Shard out{reader.header(), {}};
        if (!vocab_only)
            out.tensors = reader.directory(out.meta, shard);
        return out;
    } catch (const runtime_error &e) {
        throw runtime_error(path.string() + ": " + e.what());
    }
}

ModelPlan open_model(const std::filesystem::path &first, const std::filesystem::path &ple) {
    auto path = first;
    try {
        Reader reader(first);
        auto header = reader.header();
        const auto &arch = architecture(header);
        arch.validate(header);
        ModelPlan plan{arch, std::move(header), {first}, {}};
        auto schema = arch.schema();
        std::set<std::string> unused;
        if (arch.unused_weights)
            for (auto &w : arch.unused_weights(plan.meta)) {
                unused.insert(w.source.name);
                schema.push_back(std::move(w));
            }
        std::map<std::string, Weight> expected;
        for (auto &w : schema)
            expected.emplace(w.source.name, std::move(w));
        for (unsigned id = 0; id < plan.files.size(); ++id) {
            path = plan.files[id];
            Shard shard;
            if (!id)
                shard.tensors = reader.directory(plan.meta, id);
            else {
                Reader next(path);
                shard.meta = next.header();
                const auto other = shard.meta.strings.find("general.architecture");
                if (other != shard.meta.strings.end() && other->second != arch.name)
                    throw runtime_error("inconsistent shard architecture: " + other->second);
                shard.tensors = next.directory(shard.meta, id);
            }
            const auto &meta = id ? shard.meta : plan.meta;
            const auto count = shard_count(meta, id, schema.size());
            if (!id && !ple.empty()) {
                if (arch.ple_tensor.empty() || count != 2)
                    throw runtime_error("--ple requires a two-shard model");
                plan.files.push_back(ple);
            } else if (!id && count > 1) {
                plan.files = shard_paths(first, count);
            }
            if (id && !ple.empty() && (shard.tensors.size() != 1 ||
                                       shard.tensors.front().name != arch.ple_tensor))
                throw runtime_error("--ple expects only " + std::string(arch.ple_tensor));
            if (count != plan.files.size())
                throw runtime_error("invalid split metadata");
            if (shard.tensors.empty())
                throw runtime_error("empty tensor directory");
            for (auto &t : shard.tensors) {
                auto item = expected.extract(t.name);
                if (item.empty())
                    throw runtime_error("unexpected or duplicate tensor " + t.name);
                auto &w = item.mapped();
                while (t.shape.size() > w.source.shape.size() && t.shape.back() == 1)
                    t.shape.pop_back();
                if (t.shape != w.source.shape)
                    throw runtime_error(t.name + " invalid shape");
                plan.arch.validate_type(w.source, t);
                if (unused.contains(t.name))
                    continue;
                w.source = std::move(t);
                validate_slice(w);
                plan.weights.push_back(std::move(w));
            }
        }
        if (!expected.empty())
            throw runtime_error("missing tensor " + expected.begin()->first);
        if (arch.row_stacks) {
            plan.stacks = arch.row_stacks();
            std::map<std::string, const Weight *> sources;
            for (const auto &w : plan.weights)
                sources.emplace(w.source.name, &w);
            std::set<std::string> destinations;
            for (const auto &stack : plan.stacks) {
                const auto a = sources.extract(stack.first), b = sources.extract(stack.second);
                if (a.empty() || b.empty() || !destinations.insert(stack.name).second ||
                    a.mapped()->split.placement != Placement::rows ||
                    b.mapped()->split.placement != Placement::rows ||
                    a.mapped()->source.type != b.mapped()->source.type ||
                    a.mapped()->source.shape.front() != b.mapped()->source.shape.front())
                    throw runtime_error("incompatible row stack " + stack.name);
            }
        }
        return plan;
    } catch (const runtime_error &e) {
        throw runtime_error(path.string() + ": " + e.what());
    }
}

} // namespace minfer::model
