#pragma once

#include "minfer.hpp"

namespace minfer::model::muse_glimmer {
// Only user-directed message bodies belong in the final answer. The first
// header starts after "assistant" unless direct mode prefilled the whole header.
class Reply {
    enum class State { passthrough, header, hidden, answer };
    State state = State::passthrough;
    std::string header;

public:
    Reply() = default;
    explicit Reply(bool direct) : state(direct ? State::answer : State::header), header("assistant") {}

    bool active() const { return state != State::passthrough; }

    bool visible(uint32_t token, std::string_view piece) {
        if (!active())
            return true;
        if (token == 200022) { // <|start|>
            header.clear();
            state = State::header;
        } else if (token == 200007) { // <|eom|>
            state = State::hidden;
        } else if (token == 200023) { // <|message|>
            state = state == State::header && header == "assistant to=user" ? State::answer : State::hidden;
        } else if (state == State::header) {
            if (header.size() + piece.size() > 64)
                state = State::hidden;
            else
                header.append(piece);
        } else {
            return state == State::answer;
        }
        return false;
    }
};

inline Reply reply_for(const Model &model, bool direct) {
    if (model.special_token("<|start|>") == 200022 && model.special_token("<|message|>") == 200023 &&
        model.special_token("<|eom|>") == 200007)
        return Reply(direct);
    return {};
}
} // namespace minfer::model::muse_glimmer
