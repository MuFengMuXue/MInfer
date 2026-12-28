#pragma once

// ROCm's HIP headers define __noinline__ as a macro, which collides with
// GCC 16 libstdc++'s [[__gnu__::__noinline__]] in <format> when HIP headers
// are included first. Clear it before pulling in standard headers.
#ifdef __noinline__
#undef __noinline__
#endif

#include <array>
#include <chrono>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <string_view>
#include <cstdint>
#include <filesystem>
#include <iosfwd>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace minfer {

namespace engine { class GenerationPool; }

enum class Link { automatic, p2p, host };

struct ProbeOptions {
    Link link = Link::automatic;
    unsigned rounds = 128;
    std::chrono::milliseconds timeout{10000};
};

struct DeviceInfo {
    std::string name;
    std::string arch;
    std::string pci;
    int compute_units;
    int wave_size;
    std::size_t total_bytes;
    std::size_t free_bytes;
};

struct ProbeResult {
    std::array<DeviceInfo, 2> devices;
    Link link;
    std::string fallback_reason;
    std::array<double, 2> gb_per_second; // indexed by sending HIP ordinal
    double round_trip_us;
    std::size_t message_bytes;
    int hip_version;
};

// Work may still be pending. The caller must exit without running HIP cleanup.
struct PendingWork : std::runtime_error {
    using std::runtime_error::runtime_error;
};

// Select the physical pair with HIP_VISIBLE_DEVICES before starting the process.
ProbeResult preflight(const ProbeOptions& options = {});

enum class RowPolicy { automatic, compact, padded };

struct PlanOptions {
    uint64_t context = 4096;
    uint64_t batch = 2048;
    bool host_link = false;
    // Unspecified limits use 16 GiB for offline GGUF plans and HIP free memory at load time.
    std::array<uint64_t, 2> available{UINT64_MAX, UINT64_MAX};
    uint64_t host_available = UINT64_MAX;
    RowPolicy row_policy = RowPolicy::automatic;
    std::filesystem::path ple; // Optional second shard containing only the PLE table.
    // Opt in to one resident prompt lineage across generate/benchmark calls.
    // In serve/plan this is the number of checkpoints retained per concurrent slot.
    unsigned prefix_slots = 0;
    // Concurrent execution slots (1..4), each owning independent session state.
    unsigned parallel = 1;
    // Also split at message boundaries and before the last token. Changes
    // batching and can alter logits relative to ordinary fixed-size prefill.
    bool prefix_messages = false;
};

struct Budget {
    std::array<uint64_t, 2> weights{}, peak{}, padding{};
    uint64_t embeddings{}, pinned{}, state{}, kv{}, index{}, workspace{}, upload{};
    uint64_t prefix_pinned{}; // Included in the peak pinned budget.
};

// Complete GGUF or first shard. No HIP calls are made during planning.
Budget plan_model(const std::filesystem::path& first, const PlanOptions& options,
                  std::ostream* manifest = nullptr);
Budget plan_quartz_reference(const PlanOptions& options, std::ostream* manifest = nullptr);
// Runs TP2 preflight, uploads the planned slices and releases them after checking sizes.
Budget check_load(const std::filesystem::path& first, PlanOptions options);

struct ToolCall {
    std::string name;
    struct Parameter {
        std::string name, value;
        bool json_scalar = false; // Distinguish booleans and null from literal strings.
    };
    std::vector<Parameter> parameters;
};

struct Message {
    std::string role, text, reasoning;
    std::vector<ToolCall> calls{};
};

std::vector<uint32_t> tokenize(const std::filesystem::path& file, std::string_view text,
                               bool allow_special = false);
std::vector<uint32_t> tokenize_chat(const std::filesystem::path& file,
                                    std::span<const Message> messages, std::string effort = "high");

struct Perplexity {
    size_t scored{};
    double nll{}, max_logprob_error{};
    double value() const;
};

struct PrefixStats {
    size_t common{}, reused{}, recomputed{};
    uint64_t pinned_bytes{};
};

// Paths and byte counts are stable for the duration of the loading callback.
struct LoadProgress {
    std::string_view model_path, ple_path;
    uint64_t model_done{}, model_total{}, ple_done{}, ple_total{};
};

struct GenerationProgress {
    enum class Phase { prefill, decode };
    Phase phase{};
    size_t processed{}, total{}, generated{};
    double elapsed_ms{};
    PrefixStats prefix{};
};

struct Generation {
    enum class Finish { stop, length, cancelled };
    Finish finish{};
    size_t prompt_tokens{}, generated_tokens{};
    PrefixStats prefix{};
    double ttft_ms{}, prefill_ms{}, decode_ms{}, total_ms{};
    double prefill_tps{}, decode_tps{};
};

// The first prediction (including a cached prediction) can be replaced by
// a fixed delimiter. Subsequent constrained steps select from full logits.
struct DecodeConstraint {
    virtual ~DecodeConstraint() = default;
    virtual uint32_t adjust(uint32_t token, bool eos) const = 0;
    virtual bool active() const = 0;
    virtual bool allows(uint32_t token, std::string_view piece, bool special, bool eos) const = 0;
};

struct GenerateCallbacks {
    std::function<bool(uint32_t, std::string_view)> token;
    std::function<bool(const GenerationProgress&)> progress;
    const DecodeConstraint *constraint{};
};

struct Benchmark {
    PrefixStats prefix;
    double first_ms{}, prefill_tps{}, decode_tps{};
    std::array<uint64_t, 2> device_bytes{};
    uint64_t pinned_bytes{};
    std::vector<uint32_t> generated;
};

// Keep weights resident across independent prompts. The callback receives
// the generated token and its raw byte fragment, valid during the call.
class Model {
    struct Impl;
    std::unique_ptr<Impl> impl;
    friend class engine::GenerationPool;

public:
    Model(const std::filesystem::path& file, const PlanOptions& options);
    Model(const std::filesystem::path& file, const PlanOptions& options,
          const std::function<void(const LoadProgress&)>& progress);
    ~Model();
    Link link() const;
    std::size_t vocab_size() const;
    std::string name() const;
    std::optional<uint32_t> special_token(std::string_view name) const;
    std::vector<uint32_t> tokenize_chat(std::span<const Message> messages,
                                        std::string effort = "high",
                                        std::string_view tools = {}) const;
    // Incremental chat framing: keep generated token IDs in the history instead
    // of decoding and retokenizing them. For completed turns use history=true
    // to omit generation-only markers when the template requires it.
    std::vector<uint32_t> tokenize_chat_prefix(std::string_view effort = "high") const;
    std::vector<uint32_t> tokenize_chat_user(std::string_view text,
                                             std::string_view effort = "high",
                                             bool history = false) const;
    std::vector<uint32_t> tokenize_chat_end() const;
    // Release the resident session and its checkpoints. No effect on weights.
    void clear_prefix_cache();
    Perplexity perplexity(std::span<const uint32_t> tokens, bool verify = false);
    Benchmark benchmark(std::span<const uint32_t> prompt, unsigned predict);
    void generate(std::span<const uint32_t> prompt, unsigned predict,
                  const std::function<void(uint32_t, std::string_view)>& emit);
    Generation generate(std::span<const uint32_t> prompt, unsigned predict,
                        const GenerateCallbacks& callbacks);
};

} // namespace minfer
