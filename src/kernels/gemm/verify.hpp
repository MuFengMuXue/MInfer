#pragma once

#include "kernels/gemm/matmul.hpp"
#include "kernels/sampling/sampling.hpp"
#include <initializer_list>

namespace minfer::quant {
// Input is [tokens,2048] embeddings followed by [tokens,4,2048] HC residuals.
hipError_t draft_eh(const Binding &w, const float *input, Activations x, unsigned tokens,
                    float *out, hipStream_t stream);

// Normalize embedding and full HC residual directly into the projection input.
hipError_t draft_eh_norm(const Binding &w, const float *embedding, const float *residual,
                         const float *enorm, const float *hnorm, float epsilon, Activations x,
                         unsigned tokens, float *out, hipStream_t stream);

// Draft-only Q8 screening. Caller owns the device table and provides
// 256 + rows / 32 aligned unsigned words of temporary storage.
size_t draft_table_words(const Binding &w);
hipError_t build_draft_table(const Binding &w, unsigned *table, hipStream_t stream);
hipError_t draft_shortlist(const Binding &w, const unsigned *table, Activations x, float *out,
                           unsigned *workspace, hipStream_t stream);
// Aligned unsigned words needed by the compact candidate path.
size_t draft_shortlist_workspace_words(const Binding &w);
// Quantize input and pack its four-bit planes in one pass, screen the table,
// rescore the winners, and reduce to one greedy candidate without touching
// the full vocabulary score array.
hipError_t draft_shortlist_candidate(const Binding &w, const unsigned *table,
                                     const float *input, Activations x, unsigned first,
                                     GreedyCandidate *out, unsigned *workspace,
                                     hipStream_t stream);

bool verify_q8_supported(const Binding &w);
// Token-major K=2048 activations and output [tokens][w.rows], for 2..8 tokens.
hipError_t verify_q8(const Binding &w, Activations a, unsigned tokens, float *out,
                     hipStream_t stream);
// Fuse two IQ4_NL or Q8 projections, or three Q8 projections, with the same input.
hipError_t verify_shared(std::initializer_list<MatmulTarget> targets, Activations a,
                         unsigned tokens, hipStream_t stream);
} // namespace minfer::quant
