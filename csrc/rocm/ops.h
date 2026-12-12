#pragma once

#include <torch/all.h>

torch::Tensor LLMM1(at::Tensor& in_a, at::Tensor& in_b,
                    const int64_t rows_per_block);

torch::Tensor wvSplitK(const at::Tensor& in_a, const at::Tensor& in_b,
                       const std::optional<at::Tensor>& in_bias,
                       const int64_t CuCount);

torch::Tensor wvSplitK_int4_g(const at::Tensor& in_a, const at::Tensor& in_b,
                              const at::Tensor& in_scale,
                              const std::optional<at::Tensor>& in_zero_points,
                              const std::optional<at::Tensor>& in_bias,
                              const int64_t CuCount, const int64_t group_size);

torch::Tensor wvSplitK_int8(const at::Tensor& in_a, const at::Tensor& in_b,
                            const at::Tensor& in_scale,
                            const std::optional<at::Tensor>& in_bias,
                            const int64_t CuCount);

torch::Tensor wvSplitKrc(const at::Tensor& in_a, const at::Tensor& in_b,
                         const std::optional<at::Tensor>& in_bias,
                         const int64_t CuCount);

torch::Tensor swmmacGEMM(const at::Tensor& in_a, const at::Tensor& in_b,
                         const std::optional<at::Tensor>& in_bias,
                         const int64_t logical_M, const int64_t CuCount);

void wvSplitKQ(const at::Tensor& in_a, const at::Tensor& in_b,
               const std::optional<at::Tensor>& in_bias, at::Tensor& out_c,
               const at::Tensor& scale_a, const at::Tensor& scale_b,
               const int64_t CuCount);

torch::Tensor mxfp4_w4a8_gemv_rdna3(const at::Tensor& a, const at::Tensor& b_q,
                                    const at::Tensor& b_scale);

torch::Tensor gptq_gemm_rdna3(torch::Tensor a, torch::Tensor b_q_weight,
                              torch::Tensor b_qzeros, torch::Tensor b_scales,
                              bool use_v2_format);

torch::Tensor gptq_gemm_rdna3_wmma(torch::Tensor a, torch::Tensor b_q_weight,
                                   torch::Tensor b_qzeros,
                                   torch::Tensor b_scales, bool use_v2_format);

void moe_gptq_gemm_rdna3(torch::Tensor a, torch::Tensor c,
                         torch::Tensor b_q_weight, torch::Tensor b_scales,
                         torch::Tensor b_qzeros, torch::Tensor topk_weights,
                         torch::Tensor sorted_token_ids,
                         torch::Tensor expert_ids,
                         torch::Tensor num_tokens_post_padded, int64_t top_k,
                         int64_t block_size_m, bool mul_topk_weight,
                         int64_t output_topk);

void moe_q4_wmma_gemm_rdna3(torch::Tensor a, torch::Tensor c, torch::Tensor w,
                            torch::Tensor scales, torch::Tensor qzeros,
                            torch::Tensor topk_weights,
                            torch::Tensor sorted_token_ids,
                            torch::Tensor expert_ids,
                            torch::Tensor num_tokens_post_padded, int64_t a_div,
                            int64_t output_topk, int64_t block_size_m,
                            bool use_v2_format);

void moe_w4a8_decode_rdna3(
    at::Tensor& out, const at::Tensor& x, const at::Tensor& topk_ids,
    const at::Tensor& topk_weights, const std::optional<at::Tensor>& expert_map,
    at::Tensor& workspace, const at::Tensor& w13, const at::Tensor& w13_scale,
    const std::optional<at::Tensor>& w13_zp, const at::Tensor& w2,
    const at::Tensor& w2_scale, const std::optional<at::Tensor>& w2_zp);

// RDNA3.5 decode and prefill attention: the fields of every build (none off
// gfx1151), and a launch of one build by its index.
std::vector<int64_t> rdna_decode_configs();
std::vector<int64_t> rdna_decode_batch_configs();
void rdna_decode_attn(int64_t config, torch::Tensor& q, torch::Tensor& kv_cache,
                      torch::Tensor& block_table, torch::Tensor& out,
                      torch::Tensor& acc, torch::Tensor& m, torch::Tensor& l,
                      torch::Tensor& cnt, torch::Tensor& seq_lens, double scale,
                      const std::optional<torch::Tensor>& mm_ranges,
                      bool batched);

std::vector<int64_t> rdna_prefill_configs();
std::vector<int64_t> rdna_prefill_batch_configs();
void rdna_prefill_attn(int64_t config, torch::Tensor& q,
                       torch::Tensor& kv_cache, torch::Tensor& block_table,
                       torch::Tensor& out, torch::Tensor& partial_o,
                       torch::Tensor& partial_ml, torch::Tensor& counters,
                       torch::Tensor& seq_lens, int64_t max_seq_len,
                       double scale,
                       const std::optional<torch::Tensor>& mm_ranges,
                       const std::optional<torch::Tensor>& plan,
                       const std::optional<torch::Tensor>& query_start_loc,
                       int64_t head_group);

// gfx90a W4A8 MoE (the vendored campaign kernel, wrapper in
// moe_w4a8_gfx90a.cu). All M; see the wrapper header for the layout contract
// (interleaved w13 rows, fp32 group-128 scales, packed-weight layout selected
// by weight_layout: 0 = V1 row-major, 1 = V2 tile-transposed, 4 = V5 with a
// per-region pad of wpad bytes).
void moe_w4a8_moe_gfx90a(
    at::Tensor& out, const at::Tensor& x, const at::Tensor& topk_ids,
    const at::Tensor& topk_weights, const at::Tensor& w13,
    const at::Tensor& w13_scale, const at::Tensor& w2,
    const at::Tensor& w2_scale, int64_t topk, int64_t weight_layout,
    int64_t wpad);

// gfx90a dense bf16 GEMM (the vendored campaign kernel, wrapper in
// dense_gemm_bf16_gfx90a.cu): x [n, K] bf16, w [M, K] bf16, out [n, M] bf16,
// bias-free, K % 16 == 0, n in 1..32. The routing (which shapes take it) is
// the caller's measured table; prewarm sizes the split-K workspace before any
// graph capture, stats reports what the last launch chose.
void dense_gemm_bf16_gfx90a(at::Tensor& out, const at::Tensor& x,
                            const at::Tensor& w);
std::vector<int64_t> dense_gemm_bf16_gfx90a_prewarm(const at::Tensor& w,
                                                    int64_t n);
std::vector<int64_t> dense_gemm_bf16_gfx90a_stats();

// The LDS-staged arm (dense_gemm_bf16_gfx90a.cu, path L): same contract, plus
// `stage` = the k-steps buffered per LDS stage (4 or 8). Its own op so an A/B is
// one env var in the dispatcher and one argument in a bench, never a rebuild.
void dense_gemm_bf16_gfx90a_l(at::Tensor& out, const at::Tensor& x,
                              const at::Tensor& w, int64_t stage);
std::vector<int64_t> dense_gemm_bf16_gfx90a_l_prewarm(const at::Tensor& w,
                                                      int64_t n);
std::vector<int64_t> dense_gemm_bf16_gfx90a_l_stats();

// Path I: the same staged read with the weight held in int8 and the
// dequantisation done in registers, so the activation stays bf16 and there is no
// quantisation launch per Linear. `wsc` is one fp32 scale per output row,
// applied to the accumulator.
void dense_gemm_bf16_gfx90a_i8(at::Tensor& out, const at::Tensor& x,
                               const at::Tensor& wq, const at::Tensor& wsc,
                               int64_t stage);
std::vector<int64_t> dense_gemm_bf16_gfx90a_i8_prewarm(const at::Tensor& w,
                                                       int64_t n);
std::vector<int64_t> dense_gemm_bf16_gfx90a_i8_stats();

void paged_attention(
    torch::Tensor& out, torch::Tensor& exp_sums, torch::Tensor& max_logits,
    torch::Tensor& tmp_out, torch::Tensor& query, torch::Tensor& key_cache,
    torch::Tensor& value_cache, int64_t num_kv_heads, double scale,
    torch::Tensor& block_tables, torch::Tensor& seq_lens,
    const std::optional<torch::Tensor>& query_start_loc, int64_t block_size,
    int64_t max_seq_len, const std::optional<torch::Tensor>& alibi_slopes,
    const std::string& kv_cache_dtype, torch::Tensor& k_scale,
    torch::Tensor& v_scale, const std::optional<torch::Tensor>& fp8_out_scale,
    const std::string& mfma_type, bool use_interleaved_v_cache);

// RDNA3.5 only: Fused Gated Delta Net prefill kernel.
// Mutates `out` and `final_state` in place.
void rdna35_gdn_chunked(torch::Tensor& q, torch::Tensor& k, torch::Tensor& v,
                        torch::Tensor& g, torch::Tensor& beta,
                        std::optional<torch::Tensor> initial_state,
                        torch::Tensor& cu_seqlens, torch::Tensor& out,
                        torch::Tensor& final_state, double scale);
