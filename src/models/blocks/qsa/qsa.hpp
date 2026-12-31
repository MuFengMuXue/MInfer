#pragma once

#include "kernels/qsa/types.hpp"

namespace minfer::qsa {
// For single-token four-position groups, emit_ids reuses the score row
// for ordered group indices. The keep mask remains available in both modes.
// The caller supplies the committed prefix length. Restoring a shorter prefix
// invalidates later slots logically. Completing a group always rewrites its pool.
hipError_t select(Index index, State state, Weights weights, Workspace tmp, const float *input,
                  unsigned capacity, unsigned position, unsigned tokens, attention::Mask &mask,
                  hipStream_t stream, bool emit_ids = false, bool keys_only = false);

// Graph cache key. Recompute from the committed position before each replay.
// Only the grid and register budget are fixed, not the actual row length.
enum class Selection { inactive, standard, reg8, reg32, wide, count };
Selection decode_selection(Index index, unsigned position);

// The inactive graph maintains raw and pooled keys without producing a mask.
hipError_t select_device(Index index, State state, Weights weights, Workspace tmp,
                         const float *input, unsigned capacity, const unsigned *position,
                         Selection mode, attention::Mask &mask, hipStream_t stream, bool emit_ids = false);
} // namespace minfer::qsa
