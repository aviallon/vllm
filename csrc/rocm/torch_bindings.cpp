#include "core/registration.h"
#include "rocm/ops.h"

// Note on op signatures:
// The X_meta signatures are for the meta functions corresponding to op X.
// They must be kept in sync with the signature for X. Generally, only
// functions that return Tensors require a meta function.
//
// See the following links for detailed docs on op registration and function
// schemas.
// https://docs.google.com/document/d/1_W62p8WJOQQUzPsJYa7s701JXt0qf2OfLub2sbkHOaU/edit#heading=h.ptttacy8y1u9
// https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/native/README.md#annotations

TORCH_LIBRARY_EXPAND(TORCH_EXTENSION_NAME, rocm_ops) {
  // vLLM custom ops for rocm

// The skinny GEMM sources (LLMM1/wvSplitK/wvSplitKrc/wvSplitKQ,
// csrc/rocm/skinny_gemms*.cu) are excluded on gfx1250 (gfx9/gfx11 ISA,
// unsupported there); skip these registrations to avoid undefined symbols. vLLM
// uses default/Triton GEMM for these ops on gfx1250.
#ifndef VLLM_SKIP_SKINNY_GEMMS
  // Custom gemm op for matrix-vector multiplication
  rocm_ops.def(
      "LLMM1(Tensor in_a, Tensor in_b, int rows_per_block) -> "
      "Tensor");
  rocm_ops.impl("LLMM1", torch::kCUDA, &LLMM1);

  // Custom gemm op for skinny matrix-matrix multiplication
  rocm_ops.def(
      "wvSplitK(Tensor in_a, Tensor in_b, Tensor? in_bias, int CuCount) -> "
      "Tensor");
  rocm_ops.impl("wvSplitK", torch::kCUDA, &wvSplitK);

  // W4A16 grouped skinny GEMM: packed int4 weights, per-group scales,
  // optional zero points [M/8, K/group_size] int32 for asymmetric
  // quantization
  rocm_ops.def(
      "wvSplitK_int4_g(Tensor in_a, Tensor in_b, Tensor in_scale, "
      "Tensor? in_zero_points, Tensor? in_bias, int CuCount, "
      "int group_size) -> Tensor");
  rocm_ops.impl("wvSplitK_int4_g", torch::kCUDA, &wvSplitK_int4_g);

  // W8A16 skinny GEMM: int8 weights [M, K], scale [M] or [M, K/group_size]
  rocm_ops.def(
      "wvSplitK_int8(Tensor in_a, Tensor in_b, Tensor in_scale, "
      "Tensor? in_bias, int CuCount) -> Tensor");
  rocm_ops.impl("wvSplitK_int8", torch::kCUDA, &wvSplitK_int8);

  // Custom gemm op for skinny matrix-matrix multiplication
  rocm_ops.def(
      "wvSplitKrc(Tensor in_a, Tensor in_b, Tensor? in_bias, int CuCount) -> "
      "Tensor");
  rocm_ops.impl("wvSplitKrc", torch::kCUDA, &wvSplitKrc);

  // wvSplitK for fp8
  rocm_ops.def(
      "wvSplitKQ(Tensor in_a, Tensor in_b, Tensor? in_bias, Tensor! out_c, "
      "Tensor scale_a, "
      "          Tensor scale_b, int CuCount) -> ()");
  rocm_ops.impl("wvSplitKQ", torch::kCUDA, &wvSplitKQ);

  rocm_ops.def(
      "swmmacGEMM(Tensor in_a, Tensor in_b, "
      "Tensor? in_bias, int logical_M, int CuCount) -> Tensor");
  rocm_ops.impl("swmmacGEMM", torch::kCUDA, &swmmacGEMM);
#endif  // VLLM_SKIP_SKINNY_GEMMS

#ifdef VLLM_ROCM_GFX1100
  // MXFP4 weights x int8 activations GEMV for RDNA3/RDNA3.5 (gfx11) decode,
  // 1 <= M <= 8. Weights [N, K/2] uint8 E2M1, scales [N, K/32] uint8 E8M0.
  rocm_ops.def(
      "mxfp4_w4a8_gemv_rdna3(Tensor a, Tensor b_q, Tensor b_scale) -> Tensor");
  rocm_ops.impl("mxfp4_w4a8_gemv_rdna3", torch::kCUDA, &mxfp4_w4a8_gemv_rdna3);

  // W4A16 GPTQ kernels for AMD RDNA3 (gfx1100).
  rocm_ops.def(
      "gptq_gemm_rdna3(Tensor a, Tensor b_q_weight, Tensor b_qzeros, "
      "Tensor b_scales, bool use_v2_format) -> Tensor");
  rocm_ops.impl("gptq_gemm_rdna3", torch::kCUDA, &gptq_gemm_rdna3);

  rocm_ops.def(
      "gptq_gemm_rdna3_wmma(Tensor a, Tensor b_q_weight, Tensor b_qzeros, "
      "Tensor b_scales, bool use_v2_format) -> Tensor");
  rocm_ops.impl("gptq_gemm_rdna3_wmma", torch::kCUDA, &gptq_gemm_rdna3_wmma);

  rocm_ops.def(
      "moe_gptq_gemm_rdna3(Tensor a, Tensor! c, Tensor b_q_weight, "
      "Tensor b_scales, Tensor b_qzeros, Tensor topk_weights, "
      "Tensor sorted_token_ids, Tensor expert_ids, "
      "Tensor num_tokens_post_padded, "
      "int top_k, int block_size_m, bool mul_topk_weight, "
      "int output_topk) -> ()");
  rocm_ops.impl("moe_gptq_gemm_rdna3", torch::kCUDA, &moe_gptq_gemm_rdna3);

  // W4A16 MoE GEMM with WMMA for prefill-sized row counts (gfx1100).
  rocm_ops.def(
      "moe_q4_wmma_gemm_rdna3(Tensor a, Tensor! c, Tensor w, Tensor scales, "
      "Tensor qzeros, Tensor topk_weights, Tensor sorted_token_ids, "
      "Tensor expert_ids, Tensor num_tokens_post_padded, int a_div, "
      "int output_topk, int block_size_m, bool use_v2_format) -> ()");
  rocm_ops.impl("moe_q4_wmma_gemm_rdna3", torch::kCUDA,
                &moe_q4_wmma_gemm_rdna3);
#endif

#ifdef VLLM_ROCM_GFX11
  // Fused int4 x int8 (W4A8) MoE decode for RDNA3/RDNA3.5 (gfx11).
  rocm_ops.def(
      "moe_w4a8_decode_rdna3(Tensor! out, Tensor x, Tensor topk_ids, "
      "Tensor topk_weights, Tensor? expert_map, Tensor! workspace, "
      "Tensor w13, Tensor w13_scale, Tensor? w13_zp, Tensor w2, "
      "Tensor w2_scale, Tensor? w2_zp) -> ()");
  rocm_ops.impl("moe_w4a8_decode_rdna3", torch::kCUDA, &moe_w4a8_decode_rdna3);
#endif

#ifdef VLLM_ROCM_RDNA_ATTN
  // RDNA3.5 decode attention (gfx1151).
  rocm_ops.def("rdna_decode_configs() -> int[]", &rdna_decode_configs);
  rocm_ops.def("rdna_decode_batch_configs() -> int[]",
               &rdna_decode_batch_configs);
  rocm_ops.def(
      "rdna_decode_attn(int config, Tensor q, Tensor kv_cache, "
      "Tensor block_table, Tensor! out, Tensor! acc, Tensor! m, Tensor! l, "
      "Tensor! cnt, Tensor seq_lens, float scale, Tensor? mm_ranges=None, "
      "bool batched=False) -> ()");
  rocm_ops.impl("rdna_decode_attn", torch::kCUDA, &rdna_decode_attn);
  // RDNA3.5 prefill attention (gfx1151).
  rocm_ops.def("rdna_prefill_configs() -> int[]", &rdna_prefill_configs);
  rocm_ops.def("rdna_prefill_batch_configs() -> int[]",
               &rdna_prefill_batch_configs);
  rocm_ops.def(
      "rdna_prefill_attn(int config, Tensor q, Tensor kv_cache, "
      "Tensor block_table, Tensor! out, Tensor! partial_o, "
      "Tensor! partial_ml, Tensor! counters, Tensor seq_lens, "
      "int max_seq_len, float scale, Tensor? mm_ranges=None, "
      "Tensor? plan=None, Tensor? query_start_loc=None, int head_group=0) -> "
      "()");
  rocm_ops.impl("rdna_prefill_attn", torch::kCUDA, &rdna_prefill_attn);
#endif

#ifdef VLLM_ROCM_W4A8_GFX90A
  // Fused W4A8 (int4 group-128 weights x dynamic per-token int8 activations)
  // MoE for gfx90a/MI210, all M (the vendored campaign kernel; see
  // moe_w4a8_gfx90a.cu for the layout contract). weight_layout is the kernel's
  // --wlayout id (0 = V1, 1 = V2, 4 = V5 + wpad bytes per row-block region).
  rocm_ops.def(
      "moe_w4a8_moe_gfx90a(Tensor! out, Tensor x, Tensor topk_ids, "
      "Tensor topk_weights, Tensor w13, Tensor w13_scale, Tensor w2, "
      "Tensor w2_scale, int topk, int weight_layout, int wpad) -> ()");
  rocm_ops.impl("moe_w4a8_moe_gfx90a", torch::kCUDA, &moe_w4a8_moe_gfx90a);
#endif

#ifdef VLLM_ROCM_DENSE_GEMM_GFX90A
  // Dense bf16 GEMM for gfx90a/MI210 at the n = 6..8 decode shapes the shipped
  // dispatcher serves through hipBLASLt (the vendored campaign kernel; see
  // dense_gemm_bf16_gfx90a.cu). Shape-keyed: the caller's measured table picks
  // the shapes, the kernel's own measured plan table picks the configuration.
  rocm_ops.def("dense_gemm_bf16_gfx90a(Tensor! out, Tensor x, Tensor w) -> ()");
  rocm_ops.impl("dense_gemm_bf16_gfx90a", torch::kCUDA,
                &dense_gemm_bf16_gfx90a);
  rocm_ops.def("dense_gemm_bf16_gfx90a_prewarm(Tensor w, int n) -> int[]");
  rocm_ops.impl("dense_gemm_bf16_gfx90a_prewarm", torch::kCUDA,
                &dense_gemm_bf16_gfx90a_prewarm);
  // No tensor argument, so no dispatch key to hang it on: the schema with a
  // function pointer IS the catch-all registration (the rdna_*_configs pattern).
  rocm_ops.def("dense_gemm_bf16_gfx90a_stats() -> int[]",
               &dense_gemm_bf16_gfx90a_stats);
  // Path L: the same GEMM with the weight read coalesced through a padded LDS
  // stage. `stage` is the k-steps buffered per stage (4 or 8).
  rocm_ops.def(
      "dense_gemm_bf16_gfx90a_l(Tensor! out, Tensor x, Tensor w, int stage) "
      "-> ()");
  rocm_ops.impl("dense_gemm_bf16_gfx90a_l", torch::kCUDA,
                &dense_gemm_bf16_gfx90a_l);
  rocm_ops.def("dense_gemm_bf16_gfx90a_l_prewarm(Tensor w, int n) -> int[]");
  rocm_ops.impl("dense_gemm_bf16_gfx90a_l_prewarm", torch::kCUDA,
                &dense_gemm_bf16_gfx90a_l_prewarm);
  rocm_ops.def("dense_gemm_bf16_gfx90a_l_stats() -> int[]",
               &dense_gemm_bf16_gfx90a_l_stats);
  // Path I: int8 weights, bf16 activations, the dequantisation in registers.
  rocm_ops.def(
      "dense_gemm_bf16_gfx90a_i8(Tensor! out, Tensor x, Tensor wq, Tensor wsc, "
      "int stage) -> ()");
  rocm_ops.impl("dense_gemm_bf16_gfx90a_i8", torch::kCUDA,
                &dense_gemm_bf16_gfx90a_i8);
  rocm_ops.def("dense_gemm_bf16_gfx90a_i8_prewarm(Tensor w, int n) -> int[]");
  rocm_ops.impl("dense_gemm_bf16_gfx90a_i8_prewarm", torch::kCUDA,
                &dense_gemm_bf16_gfx90a_i8_prewarm);
  rocm_ops.def("dense_gemm_bf16_gfx90a_i8_stats() -> int[]",
               &dense_gemm_bf16_gfx90a_i8_stats);
#endif

  // Custom attention op
  // Compute the attention between an input query and the cached
  // keys/values using PagedAttention.
  rocm_ops.def(
      "paged_attention(Tensor! out, Tensor exp_sums,"
      "                Tensor max_logits, Tensor tmp_out,"
      "                Tensor query, Tensor key_cache,"
      "                Tensor value_cache, int num_kv_heads,"
      "                float scale, Tensor block_tables,"
      "                Tensor seq_lens,"
      "                Tensor? query_start_loc,"
      "                int block_size,"
      "                int max_seq_len,"
      "                Tensor? alibi_slopes,"
      "                str kv_cache_dtype,"
      "                Tensor k_scale, Tensor v_scale,"
      "                Tensor? fp8_out_scale,"
      "                str mfma_type,"
      "                bool use_interleaved_v_cache=False) -> ()");
  rocm_ops.impl("paged_attention", torch::kCUDA, &paged_attention);

#ifdef VLLM_ROCM_GFX115X
  rocm_ops.def(
      "rdna35_gdn_chunked(Tensor q, Tensor k, Tensor v, Tensor g, Tensor beta, "
      "Tensor? initial_state, Tensor cu_seqlens, Tensor! out, "
      "Tensor! final_state, float scale) -> ()");
  rocm_ops.impl("rdna35_gdn_chunked", torch::kCUDA, &rdna35_gdn_chunked);
#endif
}

REGISTER_EXTENSION(TORCH_EXTENSION_NAME)
