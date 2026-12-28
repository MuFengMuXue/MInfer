#pragma once
#include <cmath>

namespace minfer::moe {
inline constexpr unsigned max_experts = 1024;
enum class Score { topk_softmax, sigmoid, normalized_sigmoid };

struct Routing {
    Score score = Score::topk_softmax;
    float scale = 1;

    bool valid() const {
        return (score == Score::topk_softmax || score == Score::sigmoid ||
                score == Score::normalized_sigmoid) && std::isfinite(scale) && scale > 0;
    }
    bool operator==(const Routing &) const = default;
};
} // namespace minfer::moe
