#pragma once

#include <ATen/Context.h>
#include <ATen/Parallel.h>
#include <torch/script.h>
#include <torch/torch.h>
#include <nlohmann/json.hpp>

#ifdef __AVX2__
#include <immintrin.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "byte_tokenizer.hpp"
#include "char_tokenizer.hpp"

namespace biochain {

struct BioChainConfig {
    std::string tier = "v2_base";
    std::string patch_mode = "fixed";
    std::string tokenizer_mode = "byte";
    std::string vocab_file;
    std::string arch_hash;
    std::string export_dtype = "float32";
    bool tie_word_embeddings = false;
    int64_t vocab_size = VOCAB_SIZE;
    int64_t patch_size = 2;
    int64_t d_model = 768;
    int64_t n_layers = 18;
    int64_t delta_layer_stride = 3;
    int64_t n_heads = 12;
    int64_t n_kv_heads = 4;
    int64_t ffn_hidden_dim = 2048;
    int64_t delta_chunk_size = 32;
    int64_t max_byte_len = 1024;
    int64_t max_seq_len = 512;
    double rope_theta = 10000.0;

    static BioChainConfig from_json_file(const std::string& path) {
        std::ifstream ifs(path);
        if (!ifs.is_open()) {
            throw std::runtime_error("Failed to open config file: " + path);
        }
        nlohmann::json j;
        ifs >> j;
        BioChainConfig cfg;
        cfg.tier = j.value("tier", "v2_base");
        cfg.patch_mode = j.value("patch_mode", "fixed");
        cfg.tokenizer_mode = j.value("tokenizer_mode", "byte");
        cfg.vocab_file = j.value("vocab_file", "");
        cfg.arch_hash = j.value("arch_hash", "");
        cfg.export_dtype = j.value("export_dtype", "float32");
        cfg.tie_word_embeddings = j.value("tie_word_embeddings", false);
        cfg.vocab_size = j.value("vocab_size", VOCAB_SIZE);
        cfg.patch_size = j.value("patch_size", int64_t(2));
        cfg.d_model = j.value("d_model", int64_t(768));
        cfg.n_layers = j.value("n_layers", int64_t(18));
        cfg.delta_layer_stride = j.value("delta_layer_stride", int64_t(3));
        cfg.n_heads = j.value("n_heads", int64_t(12));
        cfg.n_kv_heads = j.value("n_kv_heads", int64_t(4));
        cfg.ffn_hidden_dim = j.value("ffn_hidden_dim", int64_t(2048));
        cfg.delta_chunk_size = j.value("delta_chunk_size", int64_t(32));
        cfg.max_byte_len = j.value("max_byte_len", int64_t(1024));
        cfg.max_seq_len = j.value("max_seq_len", int64_t(512));
        cfg.rope_theta = j.value("rope_theta", 10000.0);
        return cfg;
    }

    bool is_delta_layer(int64_t layer_idx) const {
        return ((layer_idx + 1) % delta_layer_stride) == 0;
    }
};

namespace detail {

inline float hsum256_ps(__m256 v) {
    __m128 vlow = _mm256_castps256_ps128(v);
    __m128 vhigh = _mm256_extractf128_ps(v, 1);
    vlow = _mm_add_ps(vlow, vhigh);
    __m128 shuf = _mm_movehdup_ps(vlow);
    __m128 sums = _mm_add_ps(vlow, shuf);
    shuf = _mm_movehl_ps(shuf, sums);
    sums = _mm_add_ss(sums, shuf);
    return _mm_cvtss_f32(sums);
}

inline void int8_gemv_avx2(
    const float* x,
    const int8_t* w_qint8,
    const float* scales,
    const float* bias,
    float* out,
    int64_t out_features,
    int64_t in_features) {
    auto run_rows = [&](int64_t begin, int64_t end) {
        for (int64_t r = begin; r < end; ++r) {
            const int8_t* w_row = w_qint8 + r * in_features;
            int64_t k = 0;
#ifdef __AVX2__
            __m256 acc0 = _mm256_setzero_ps();
            __m256 acc1 = _mm256_setzero_ps();
            for (; k + 15 < in_features; k += 16) {
                __m128i q8_0 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(w_row + k));
                __m128i q8_1 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(w_row + k + 8));
                __m256 w0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q8_0));
                __m256 w1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q8_1));
                __m256 x0 = _mm256_loadu_ps(x + k);
                __m256 x1 = _mm256_loadu_ps(x + k + 8);
                acc0 = _mm256_fmadd_ps(x0, w0, acc0);
                acc1 = _mm256_fmadd_ps(x1, w1, acc1);
            }
            for (; k + 7 < in_features; k += 8) {
                __m128i q8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(w_row + k));
                __m256 w0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q8));
                __m256 x0 = _mm256_loadu_ps(x + k);
                acc0 = _mm256_fmadd_ps(x0, w0, acc0);
            }
            float sum = hsum256_ps(_mm256_add_ps(acc0, acc1));
#else
            float sum = 0.0f;
#endif
            for (; k < in_features; ++k) {
                sum += x[k] * static_cast<float>(w_row[k]);
            }
            float val = sum * scales[r];
            if (bias != nullptr) {
                val += bias[r];
            }
            out[r] = val;
        }
    };

    if (torch::get_num_threads() <= 1 || out_features <= 64) {
        run_rows(0, out_features);
    } else {
        at::parallel_for(0, out_features, 64, run_rows);
    }
}

inline void int4_gemv_avx2(
    const float* x,
    const uint8_t* w_packed,
    const float* scales,
    const float* bias,
    float* out,
    int64_t out_features,
    int64_t n_groups) {
    auto run_rows = [&](int64_t begin, int64_t end) {
#ifdef __AVX2__
        const __m128i mask_lo = _mm_set1_epi8(0x0F);
        const __m256i offset8 = _mm256_set1_epi32(8);
#endif
        for (int64_t r = begin; r < end; ++r) {
            const uint8_t* w_row = w_packed + r * n_groups * 16;
            const float* s_row = scales + r * n_groups;
            float total = 0.0f;
            for (int64_t g = 0; g < n_groups; ++g) {
                const uint8_t* p_grp = w_row + g * 16;
                const float* x_grp = x + g * 32;
#ifdef __AVX2__
                __m128i p16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p_grp));
                __m128i lo_b = _mm_and_si128(p16, mask_lo);
                __m128i hi_b = _mm_and_si128(_mm_srli_epi16(p16, 4), mask_lo);

                __m256i lo0 = _mm256_sub_epi32(_mm256_cvtepu8_epi32(lo_b), offset8);
                __m256i lo1 = _mm256_sub_epi32(_mm256_cvtepu8_epi32(_mm_srli_si128(lo_b, 8)), offset8);
                __m256i hi0 = _mm256_sub_epi32(_mm256_cvtepu8_epi32(hi_b), offset8);
                __m256i hi1 = _mm256_sub_epi32(_mm256_cvtepu8_epi32(_mm_srli_si128(hi_b, 8)), offset8);

                __m256 acc0 = _mm256_mul_ps(_mm256_loadu_ps(x_grp), _mm256_cvtepi32_ps(lo0));
                __m256 acc1 = _mm256_mul_ps(_mm256_loadu_ps(x_grp + 8), _mm256_cvtepi32_ps(lo1));
                acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(x_grp + 16), _mm256_cvtepi32_ps(hi0), acc0);
                acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(x_grp + 24), _mm256_cvtepi32_ps(hi1), acc1);

                total += hsum256_ps(_mm256_add_ps(acc0, acc1)) * s_row[g];
#else
                float gsum = 0.0f;
                for (int64_t j = 0; j < 16; ++j) {
                    int lo = static_cast<int>(p_grp[j] & 0x0F) - 8;
                    int hi = static_cast<int>((p_grp[j] >> 4) & 0x0F) - 8;
                    gsum += x_grp[j] * static_cast<float>(lo) + x_grp[j + 16] * static_cast<float>(hi);
                }
                total += gsum * s_row[g];
#endif
            }
            if (bias != nullptr) {
                total += bias[r];
            }
            out[r] = total;
        }
    };

    if (torch::get_num_threads() <= 1 || out_features <= 64) {
        run_rows(0, out_features);
    } else {
        at::parallel_for(0, out_features, 64, run_rows);
    }
}

} // namespace detail

struct LinearLayer {
    int quant_bits = 0;     // 0=fp32, 8=int8, 4=int4
    torch::Tensor weight;   // fp32 [out, in], int8 [out, in], or uint8 [out, n_groups, 16]
    torch::Tensor scale;    // fp32 [out] or [out, n_groups]
    torch::Tensor bias;     // optional fp32 [out]
    int64_t out_features = 0;
    int64_t in_features = 0;
    int64_t n_groups = 0;

    torch::Tensor forward(const torch::Tensor& x) const {
        if (quant_bits == 0) {
            if (bias.defined()) {
                return torch::nn::functional::linear(x, weight, bias);
            }
            return torch::nn::functional::linear(x, weight);
        }

        // Fast path for single-token autoregressive decoding: [1, 1, K] or [1, K]
        if (x.numel() == in_features) {
            auto x_c = x.contiguous();
            std::vector<int64_t> out_shape(x.sizes().begin(), x.sizes().end() - 1);
            out_shape.push_back(out_features);
            auto y = torch::empty(out_shape, x.options().dtype(torch::kFloat32));
            if (quant_bits == 4) {
                detail::int4_gemv_avx2(
                    x_c.data_ptr<float>(),
                    weight.data_ptr<uint8_t>(),
                    scale.data_ptr<float>(),
                    bias.defined() ? bias.data_ptr<float>() : nullptr,
                    y.data_ptr<float>(),
                    out_features,
                    n_groups);
            } else {
                detail::int8_gemv_avx2(
                    x_c.data_ptr<float>(),
                    weight.data_ptr<int8_t>(),
                    scale.data_ptr<float>(),
                    bias.defined() ? bias.data_ptr<float>() : nullptr,
                    y.data_ptr<float>(),
                    out_features,
                    in_features);
            }
            return y;
        }

        // Prefill path (seq_len > 1): dequantize weight once and use MKL/oneDNN SGEMM
        torch::Tensor w_fp32;
        if (quant_bits == 4) {
            auto lo = (weight.bitwise_and(0x0F)).to(torch::kFloat32) - 8.0f;
            auto hi = (weight.bitwise_right_shift(4)).to(torch::kFloat32) - 8.0f;
            w_fp32 = (torch::cat({lo, hi}, -1) * scale.unsqueeze(-1)).view({out_features, in_features});
        } else {
            w_fp32 = weight.to(torch::kFloat32) * scale.unsqueeze(1);
        }
        if (bias.defined()) {
            return torch::nn::functional::linear(x, w_fp32, bias);
        }
        return torch::nn::functional::linear(x, w_fp32);
    }
};

namespace detail {

inline torch::Tensor rms_norm(const torch::Tensor& x, const torch::Tensor& weight, double eps = 1e-6) {
    auto x_f = x.to(torch::kFloat32);
    auto inv_rms = torch::rsqrt(x_f.pow(2).mean(-1, /*keepdim=*/true) + eps);
    return (x_f * inv_rms).to(x.scalar_type()) * weight;
}

inline torch::Tensor rotate_half(const torch::Tensor& x) {
    int64_t half = x.size(-1) / 2;
    auto x1 = x.slice(-1, 0, half);
    auto x2 = x.slice(-1, half, x.size(-1));
    return torch::cat({-x2, x1}, -1);
}

inline std::string replace_double_underscore(std::string s) {
    size_t pos = 0;
    while ((pos = s.find("__", pos)) != std::string::npos) {
        s.replace(pos, 2, ".");
        pos += 1;
    }
    return s;
}

inline bool ends_with(const std::string& s, const std::string& suffix) {
    return s.size() >= suffix.size() && s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}

} // namespace detail

struct CausalByteConv1d {
    torch::Tensor depthwise_w; // [D, K]
    LinearLayer pointwise;
    int64_t kernel_size = 3;

    std::pair<torch::Tensor, torch::Tensor> forward_with_cache(
        const torch::Tensor& x,
        const torch::Tensor& conv_state) const {
        namespace F = torch::nn::functional;
        int64_t seq_len = x.size(1);
        int64_t pad_k = kernel_size - 1;
        const auto& w = depthwise_w; // [D, K]

        if (seq_len == 1 && conv_state.defined() && kernel_size == 3) {
            auto out = conv_state.slice(1, 0, 1) * w.select(1, 0)
                     + conv_state.slice(1, 1, 2) * w.select(1, 1)
                     + x * w.select(1, 2);
            auto new_state = torch::cat({conv_state.slice(1, 1, 2), x}, 1);
            return {pointwise.forward(torch::silu(out)), new_state};
        }

        torch::Tensor h;
        if (!conv_state.defined()) {
            h = F::pad(x, F::PadFuncOptions({0, 0, pad_k, 0}));
        } else {
            h = torch::cat({conv_state, x}, 1);
        }

        auto out = h.slice(1, 0, seq_len) * w.select(1, 0);
        for (int64_t k = 1; k < kernel_size; ++k) {
            out = out + h.slice(1, k, k + seq_len) * w.select(1, k);
        }
        auto new_state = h.slice(1, h.size(1) - pad_k, h.size(1)).contiguous();
        return {pointwise.forward(torch::silu(out)), new_state};
    }
};

struct SwiGLUFFN {
    LinearLayer gate_proj;
    LinearLayer up_proj;
    LinearLayer down_proj;

    torch::Tensor forward(const torch::Tensor& x) const {
        auto g = torch::silu(gate_proj.forward(x));
        auto u = up_proj.forward(x);
        return down_proj.forward(g * u);
    }
};

struct SlowBlock {
    torch::Tensor norm1_w;
    LinearLayer q_proj;
    LinearLayer k_proj;
    LinearLayer v_proj;
    LinearLayer o_proj;
    torch::Tensor norm2_w;
    SwiGLUFFN ffn;

    int64_t d_model = 0;
    int64_t n_heads = 0;
    int64_t n_kv_heads = 0;
    int64_t head_dim = 0;
    int64_t kv_repeat = 1;

    torch::Tensor forward_with_cache(
        const torch::Tensor& x,
        torch::Tensor& k_buf,
        torch::Tensor& v_buf,
        int64_t& cur_len,
        const torch::Tensor& cos_table,
        const torch::Tensor& sin_table) const {
        auto h = detail::rms_norm(x, norm1_w);
        int64_t bsz = h.size(0);
        int64_t seq_len = h.size(1);

        auto q = q_proj.forward(h).view({bsz, seq_len, n_heads, head_dim}).transpose(1, 2);
        auto k = k_proj.forward(h).view({bsz, seq_len, n_kv_heads, head_dim}).transpose(1, 2);
        auto v = v_proj.forward(h).view({bsz, seq_len, n_kv_heads, head_dim}).transpose(1, 2);

        int64_t offset = cur_len;
        auto cos_s = cos_table.slice(2, offset, offset + seq_len);
        auto sin_s = sin_table.slice(2, offset, offset + seq_len);
        q = (q * cos_s) + (detail::rotate_half(q) * sin_s);
        k = (k * cos_s) + (detail::rotate_half(k) * sin_s);

        int64_t new_len = cur_len + seq_len;
        k_buf.slice(2, cur_len, new_len).copy_(k);
        v_buf.slice(2, cur_len, new_len).copy_(v);
        auto k_all = k_buf.slice(2, 0, new_len);
        auto v_all = v_buf.slice(2, 0, new_len);
        bool is_causal_attn = (cur_len == 0 && seq_len > 1);
        cur_len = new_len;

        if (kv_repeat > 1) {
            k_all = k_all.repeat_interleave(kv_repeat, 1);
            v_all = v_all.repeat_interleave(kv_repeat, 1);
        }

        auto attn_out = at::scaled_dot_product_attention(
            q, k_all, v_all,
            /*attn_mask=*/c10::nullopt,
            /*dropout_p=*/0.0,
            /*is_causal=*/is_causal_attn);
        attn_out = attn_out.transpose(1, 2).contiguous().view({bsz, seq_len, d_model});
        auto out = x + o_proj.forward(attn_out);
        out = out + ffn.forward(detail::rms_norm(out, norm2_w));
        return out;
    }
};

struct DeltaBlock {
    torch::Tensor norm1_w;
    LinearLayer q_proj;
    LinearLayer k_proj;
    LinearLayer v_proj;
    LinearLayer o_proj;
    LinearLayer forget_proj;
    LinearLayer write_proj;
    LinearLayer out_gate;
    torch::Tensor out_norm_w;
    torch::Tensor norm2_w;
    SwiGLUFFN ffn;

    int64_t d_model = 0;
    int64_t n_heads = 0;
    int64_t head_dim = 0;
    int64_t chunk_size = 32;
    int64_t doubling_steps = 5;

    torch::Tensor invert_unit_lower(const torch::Tensor& strict_lower) const {
        int64_t c = strict_lower.size(-1);
        auto eye = torch::eye(c, strict_lower.options());
        auto inv = eye - strict_lower;
        auto power = torch::matmul(strict_lower, strict_lower);
        for (int64_t m = 1; m < doubling_steps; ++m) {
            inv = torch::matmul(inv, eye + power);
            power = torch::matmul(power, power);
        }
        return inv;
    }

    torch::Tensor forward_with_cache(const torch::Tensor& x, torch::Tensor& state) const {
        namespace F = torch::nn::functional;
        auto h = detail::rms_norm(x, norm1_w);
        int64_t bsz = h.size(0);
        int64_t seq_len = h.size(1);
        auto orig_dtype = h.scalar_type();

        torch::Tensor mem_out;
        if (seq_len == 1) {
            auto q = F::normalize(
                q_proj.forward(h).view({bsz, n_heads, head_dim}),
                F::NormalizeFuncOptions().p(2).dim(-1).eps(1e-6)).to(torch::kFloat32);
            auto k = F::normalize(
                k_proj.forward(h).view({bsz, n_heads, head_dim}),
                F::NormalizeFuncOptions().p(2).dim(-1).eps(1e-6)).to(torch::kFloat32);
            auto v = v_proj.forward(h).view({bsz, n_heads, head_dim}).to(torch::kFloat32);
            auto lam = torch::sigmoid(forget_proj.forward(h).squeeze(1))
                           .to(torch::kFloat32).clamp(1e-4, 1.0).unsqueeze(-1).unsqueeze(-1);
            auto beta = torch::sigmoid(write_proj.forward(h).squeeze(1))
                            .to(torch::kFloat32).unsqueeze(-1);

            if (!state.defined()) {
                state = torch::zeros({bsz, n_heads, head_dim, head_dim}, h.options().dtype(torch::kFloat32));
            }
            auto prev_v = torch::matmul(state, k.unsqueeze(-1)).squeeze(-1);
            auto u_t = beta * (v - prev_v);
            state = lam * state + torch::matmul(u_t.unsqueeze(-1), k.unsqueeze(-2));
            auto o_t = torch::matmul(state, q.unsqueeze(-1)).squeeze(-1).unsqueeze(2);

            auto out = detail::rms_norm(o_t.to(orig_dtype), out_norm_w);
            out = out.transpose(1, 2).contiguous().view({bsz, 1, d_model});
            out = out * torch::silu(out_gate.forward(h));
            mem_out = o_proj.forward(out);
        } else {
            int64_t c = chunk_size;
            auto q = F::normalize(
                q_proj.forward(h).view({bsz, seq_len, n_heads, head_dim}).transpose(1, 2),
                F::NormalizeFuncOptions().p(2).dim(-1).eps(1e-6));
            auto k = F::normalize(
                k_proj.forward(h).view({bsz, seq_len, n_heads, head_dim}).transpose(1, 2),
                F::NormalizeFuncOptions().p(2).dim(-1).eps(1e-6));
            auto v = v_proj.forward(h).view({bsz, seq_len, n_heads, head_dim}).transpose(1, 2);
            auto lam = torch::sigmoid(forget_proj.forward(h)).transpose(1, 2).unsqueeze(-1);
            auto beta = torch::sigmoid(write_proj.forward(h)).transpose(1, 2).unsqueeze(-1);

            int64_t rem = seq_len % c;
            int64_t pad_len = (rem != 0) ? (c - rem) : 0;
            if (pad_len > 0) {
                q = F::pad(q, F::PadFuncOptions({0, 0, 0, pad_len}));
                k = F::pad(k, F::PadFuncOptions({0, 0, 0, pad_len}));
                v = F::pad(v, F::PadFuncOptions({0, 0, 0, pad_len}));
                lam = F::pad(lam, F::PadFuncOptions({0, 0, 0, pad_len}).value(1.0));
                beta = F::pad(beta, F::PadFuncOptions({0, 0, 0, pad_len}).value(0.0));
            }

            int64_t n_chunks = q.size(2) / c;
            auto q_f = q.to(torch::kFloat32).view({bsz, n_heads, n_chunks, c, head_dim});
            auto k_f = k.to(torch::kFloat32).view({bsz, n_heads, n_chunks, c, head_dim});
            auto v_f = v.to(torch::kFloat32).view({bsz, n_heads, n_chunks, c, head_dim});
            auto lam_f = lam.to(torch::kFloat32).view({bsz, n_heads, n_chunks, c, 1}).clamp(1e-4, 1.0);
            auto beta_f = beta.to(torch::kFloat32).view({bsz, n_heads, n_chunks, c, 1});

            auto causal_mask = torch::tril(torch::ones({c, c}, h.options().dtype(torch::kBool)));
            auto strict_lower_mask = torch::tril(torch::ones({c, c}, h.options().dtype(torch::kBool)), -1);
            if (!state.defined()) {
                state = torch::zeros({bsz, n_heads, head_dim, head_dim}, h.options().dtype(torch::kFloat32));
            }

            std::vector<torch::Tensor> chunk_outputs;
            chunk_outputs.reserve(n_chunks);

            for (int64_t idx = 0; idx < n_chunks; ++idx) {
                auto qc = q_f.select(2, idx);
                auto kc = k_f.select(2, idx);
                auto vc = v_f.select(2, idx);
                auto lam_c = lam_f.select(2, idx);
                auto beta_c = beta_f.select(2, idx);

                auto log_lam = torch::log(lam_c);
                auto cum_log = torch::cumsum(log_lam, -2);
                auto prev_log = cum_log - log_lam;

                auto diff_strict = (prev_log - cum_log.transpose(-1, -2)).clamp(-30.0, 0.0);
                auto decay_strict = torch::where(strict_lower_mask, torch::exp(diff_strict), torch::zeros_like(diff_strict));
                auto diff_causal = (cum_log - cum_log.transpose(-1, -2)).clamp(-30.0, 0.0);
                auto decay_causal = torch::where(causal_mask, torch::exp(diff_causal), torch::zeros_like(diff_causal));

                auto kk = torch::matmul(kc, kc.transpose(-1, -2));
                auto lower_mat = beta_c * decay_strict * kk;
                auto prev_read = torch::matmul(kc, state.transpose(-1, -2)) * torch::exp(prev_log);
                auto rhs = beta_c * (vc - prev_read);
                auto u_write = torch::matmul(invert_unit_lower(lower_mat), rhs);

                auto qk = torch::matmul(qc, kc.transpose(-1, -2));
                auto intra_out = torch::matmul(qk * decay_causal, u_write);
                auto inter_out = torch::matmul(qc * torch::exp(cum_log), state.transpose(-1, -2));
                chunk_outputs.push_back(inter_out + intra_out);

                auto end_log = cum_log.slice(2, c - 1, c);
                auto u_decay = torch::exp((end_log - cum_log).clamp(-30.0, 0.0));
                state = state * torch::exp(end_log) + torch::matmul((u_write * u_decay).transpose(-1, -2), kc);
            }

            auto out = torch::cat(chunk_outputs, 2).slice(2, 0, seq_len);
            out = detail::rms_norm(out.to(orig_dtype), out_norm_w);
            out = out.transpose(1, 2).contiguous().view({bsz, seq_len, d_model});
            out = out * torch::silu(out_gate.forward(h));
            mem_out = o_proj.forward(out);
        }

        auto res = x + mem_out;
        res = res + ffn.forward(detail::rms_norm(res, norm2_w));
        return res;
    }
};

struct InferResult {
    nlohmann::json fields;
    std::string raw_json;
    bool json_valid = false;
    std::string think_trace;
    std::string thinking_mode;
    double confidence = 0.0;
    std::string arch_hash;
};

class BioChainV2Model {
public:
    BioChainConfig config;
    CharTokenizer char_tokenizer;
    bool using_int8 = false;
    bool using_int4 = false;

    // V4 Character-level weight-tied embedding (shares lm_head when quantized)
    LinearLayer v4_token_emb_linear;

    // Encoder
    torch::Tensor byte_embedding_w;
    CausalByteConv1d local_conv;
    torch::Tensor local_norm_w;
    LinearLayer patch_proj;
    torch::Tensor patch_norm_w;

    // Backbone
    std::vector<bool> is_delta;
    std::vector<SlowBlock> slow_blocks;
    std::vector<DeltaBlock> delta_blocks;
    torch::Tensor backbone_norm_w;

    // RoPE precomputed table
    torch::Tensor cos_table;
    torch::Tensor sin_table;

    // Decoder
    torch::Tensor bos_patch;
    torch::Tensor pos_in_patch_w;
    LinearLayer fuse_proj;
    CausalByteConv1d refine_conv;
    torch::Tensor out_norm_w;
    LinearLayer lm_head;

    void load(const std::string& config_path, const std::string& weights_path) {
        config = BioChainConfig::from_json_file(config_path);

        torch::jit::script::Module archive = torch::jit::load(weights_path, torch::kCPU);
        std::unordered_map<std::string, torch::Tensor> tensors;
        std::unordered_map<std::string, torch::Tensor> qint8_map;
        std::unordered_map<std::string, torch::Tensor> scale_map;
        std::unordered_map<std::string, torch::Tensor> qint4_map;
        std::unordered_map<std::string, torch::Tensor> scale4_map;

        for (const auto& buf : archive.named_buffers(/*recurse=*/false)) {
            if (detail::ends_with(buf.name, "__qint4")) {
                std::string key = detail::replace_double_underscore(buf.name.substr(0, buf.name.size() - 7));
                qint4_map.emplace(std::move(key), buf.value.contiguous());
            } else if (detail::ends_with(buf.name, "__scale4")) {
                std::string key = detail::replace_double_underscore(buf.name.substr(0, buf.name.size() - 8));
                scale4_map.emplace(std::move(key), buf.value.contiguous());
            } else if (detail::ends_with(buf.name, "__qint8")) {
                std::string key = detail::replace_double_underscore(buf.name.substr(0, buf.name.size() - 7));
                qint8_map.emplace(std::move(key), buf.value.contiguous());
            } else if (detail::ends_with(buf.name, "__scale")) {
                std::string key = detail::replace_double_underscore(buf.name.substr(0, buf.name.size() - 7));
                scale_map.emplace(std::move(key), buf.value.contiguous());
            } else {
                std::string key = detail::replace_double_underscore(buf.name);
                tensors.emplace(std::move(key), buf.value.contiguous());
            }
        }

        using_int4 = !qint4_map.empty();
        using_int8 = !using_int4 && !qint8_map.empty();

        auto get = [&](const std::string& k) -> torch::Tensor {
            auto it = tensors.find(k);
            if (it == tensors.end()) {
                throw std::runtime_error("Missing weight tensor: " + k);
            }
            return it->second;
        };

        auto get_linear = [&](const std::string& weight_key, const std::string& bias_key = "") -> LinearLayer {
            LinearLayer layer;
            auto q4it = qint4_map.find(weight_key);
            if (q4it != qint4_map.end()) {
                auto s4it = scale4_map.find(weight_key);
                if (s4it == scale4_map.end()) {
                    throw std::runtime_error("Missing scale4 tensor for quantized weight: " + weight_key);
                }
                layer.weight = q4it->second.to(torch::kUInt8).contiguous();
                layer.scale = s4it->second.to(torch::kFloat32).contiguous();
                layer.out_features = layer.weight.size(0);
                layer.n_groups = layer.weight.size(1);
                layer.in_features = layer.n_groups * 32;
                if (!bias_key.empty()) {
                    layer.bias = get(bias_key).to(torch::kFloat32).contiguous();
                }
                layer.quant_bits = 4;
                return layer;
            }
            auto qit = qint8_map.find(weight_key);
            if (qit != qint8_map.end()) {
                auto sit = scale_map.find(weight_key);
                if (sit == scale_map.end()) {
                    throw std::runtime_error("Missing scale tensor for quantized weight: " + weight_key);
                }
                layer.weight = qit->second.to(torch::kInt8).contiguous();
                layer.scale = sit->second.to(torch::kFloat32).contiguous();
                layer.out_features = layer.weight.size(0);
                layer.in_features = layer.weight.size(1);
                if (!bias_key.empty()) {
                    layer.bias = get(bias_key).to(torch::kFloat32).contiguous();
                }
                layer.quant_bits = 8;
            } else {
                layer.weight = get(weight_key);
                layer.out_features = layer.weight.size(0);
                layer.in_features = layer.weight.size(1);
                if (!bias_key.empty()) {
                    layer.bias = get(bias_key);
                }
                layer.quant_bits = 0;
            }
            return layer;
        };

        const bool is_v4 = (config.tokenizer_mode == "char_byte_fallback");
        if (is_v4) {
            std::string vocab_path = config.vocab_file;
            if (!vocab_path.empty() && vocab_path.find('/') == std::string::npos && vocab_path.find('\\') == std::string::npos) {
                auto slash = config_path.find_last_of("/\\");
                if (slash != std::string::npos) {
                    vocab_path = config_path.substr(0, slash + 1) + vocab_path;
                }
            }
            char_tokenizer.load(vocab_path);
            v4_token_emb_linear = get_linear("token_embedding.weight");
        } else {
            byte_embedding_w = get("patch_encoder.byte_embedding.weight");
            local_conv.depthwise_w = get("patch_encoder.local_conv.depthwise.weight").squeeze(1);
            local_conv.pointwise = get_linear("patch_encoder.local_conv.pointwise.weight");
            local_norm_w = get("patch_encoder.local_norm.weight");
            patch_proj = get_linear("patch_encoder.patch_proj.weight");
            patch_norm_w = get("patch_encoder.patch_norm.weight");
        }

        int64_t head_dim = config.d_model / config.n_heads;
        int64_t kv_repeat = config.n_heads / config.n_kv_heads;
        int64_t doubling_steps = std::max<int64_t>(1, static_cast<int64_t>(std::ceil(std::log2(static_cast<double>(config.delta_chunk_size)))));

        is_delta.resize(config.n_layers);
        slow_blocks.resize(config.n_layers);
        delta_blocks.resize(config.n_layers);

        for (int64_t i = 0; i < config.n_layers; ++i) {
            std::string p = "blocks." + std::to_string(i) + ".";
            if (config.is_delta_layer(i)) {
                is_delta[i] = true;
                auto& b = delta_blocks[i];
                b.d_model = config.d_model;
                b.n_heads = config.n_heads;
                b.head_dim = head_dim;
                b.chunk_size = config.delta_chunk_size;
                b.doubling_steps = doubling_steps;
                b.norm1_w = get(p + "norm1.weight");
                b.q_proj = get_linear(p + "delta_mem.q_proj.weight");
                b.k_proj = get_linear(p + "delta_mem.k_proj.weight");
                b.v_proj = get_linear(p + "delta_mem.v_proj.weight");
                b.o_proj = get_linear(p + "delta_mem.o_proj.weight");
                b.forget_proj = get_linear(p + "delta_mem.forget_proj.weight", p + "delta_mem.forget_proj.bias");
                b.write_proj = get_linear(p + "delta_mem.write_proj.weight", p + "delta_mem.write_proj.bias");
                b.out_gate = get_linear(p + "delta_mem.out_gate.weight");
                b.out_norm_w = get(p + "delta_mem.out_norm.weight");
                b.norm2_w = get(p + "norm2.weight");
                b.ffn.gate_proj = get_linear(p + "ffn.gate_proj.weight");
                b.ffn.up_proj = get_linear(p + "ffn.up_proj.weight");
                b.ffn.down_proj = get_linear(p + "ffn.down_proj.weight");
            } else {
                is_delta[i] = false;
                auto& b = slow_blocks[i];
                b.d_model = config.d_model;
                b.n_heads = config.n_heads;
                b.n_kv_heads = config.n_kv_heads;
                b.head_dim = head_dim;
                b.kv_repeat = kv_repeat;
                b.norm1_w = get(p + "norm1.weight");
                b.q_proj = get_linear(p + "attn.q_proj.weight");
                b.k_proj = get_linear(p + "attn.k_proj.weight");
                b.v_proj = get_linear(p + "attn.v_proj.weight");
                b.o_proj = get_linear(p + "attn.o_proj.weight");
                b.norm2_w = get(p + "norm2.weight");
                b.ffn.gate_proj = get_linear(p + "ffn.gate_proj.weight");
                b.ffn.up_proj = get_linear(p + "ffn.up_proj.weight");
                b.ffn.down_proj = get_linear(p + "ffn.down_proj.weight");
            }
        }

        backbone_norm_w = get("backbone_norm.weight");
        if (is_v4) {
            if (config.tie_word_embeddings) {
                lm_head = v4_token_emb_linear;
            } else {
                lm_head = get_linear("lm_head.weight");
            }
        } else {
            bos_patch = get("byte_decoder.bos_patch");
            pos_in_patch_w = get("byte_decoder.pos_in_patch.weight");
            fuse_proj = get_linear("byte_decoder.fuse_proj.weight");
            refine_conv.depthwise_w = get("byte_decoder.refine_conv.depthwise.weight").squeeze(1);
            refine_conv.pointwise = get_linear("byte_decoder.refine_conv.pointwise.weight");
            out_norm_w = get("byte_decoder.out_norm.weight");
            lm_head = get_linear("byte_decoder.lm_head.weight");
        }

        int64_t max_rope_len = std::max<int64_t>(1024, (is_v4 ? config.max_seq_len : config.max_byte_len) + 256);
        auto inv_freq = 1.0 / torch::pow(
            config.rope_theta,
            torch::arange(0, head_dim, 2, torch::kFloat32) / static_cast<double>(head_dim));
        auto positions = torch::arange(max_rope_len, torch::kFloat32);
        auto freqs = torch::outer(positions, inv_freq);
        auto emb = torch::cat({freqs, freqs}, -1);
        auto act_dtype = is_v4 ? backbone_norm_w.scalar_type() : byte_embedding_w.scalar_type();
        cos_table = emb.cos().to(act_dtype).unsqueeze(0).unsqueeze(0);
        sin_table = emb.sin().to(act_dtype).unsqueeze(0).unsqueeze(0);
    }

    torch::Tensor v4_lookup_embeddings(const std::vector<int64_t>& ids) const {
        int64_t t = static_cast<int64_t>(ids.size());
        int64_t d = config.d_model;
        if (v4_token_emb_linear.quant_bits == 0) {
            auto idx_t = torch::tensor(ids, torch::kLong).unsqueeze(0);
            return torch::embedding(v4_token_emb_linear.weight, idx_t);
        }
        auto out = torch::empty({1, t, d}, torch::kFloat32);
        float* dst = out.data_ptr<float>();
        if (v4_token_emb_linear.quant_bits == 8) {
            const int8_t* w = v4_token_emb_linear.weight.data_ptr<int8_t>();
            const float* sc = v4_token_emb_linear.scale.data_ptr<float>();
            for (int64_t i = 0; i < t; ++i) {
                int64_t tid = ids[i];
                const int8_t* row = w + tid * d;
                float s = sc[tid];
                float* drow = dst + i * d;
                for (int64_t j = 0; j < d; ++j) {
                    drow[j] = static_cast<float>(row[j]) * s;
                }
            }
            return out;
        }
        throw std::runtime_error("Unsupported quantization bits for V4 token_embedding lookup");
    }

    InferResult infer_single_char(
        const std::string& raw_text,
        const std::string& task_name = "recipient_extraction",
        bool enable_think = false,
        int64_t max_new_tokens = 256) const {
        torch::NoGradGuard no_grad;

        auto prompt_ids = char_tokenizer.build_prompt_ids(raw_text, task_name, enable_think);
        int64_t t0 = static_cast<int64_t>(prompt_ids.size());
        int64_t d = config.d_model;
        int64_t total_cap = t0 + max_new_tokens;
        int64_t head_dim = d / config.n_heads;

        auto h = v4_lookup_embeddings(prompt_ids);
        auto act_dtype = h.scalar_type();

        std::vector<torch::Tensor> k_bufs(config.n_layers);
        std::vector<torch::Tensor> v_bufs(config.n_layers);
        std::vector<int64_t> kv_lens(config.n_layers, 0);
        std::vector<torch::Tensor> delta_states(config.n_layers);

        for (int64_t i = 0; i < config.n_layers; ++i) {
            if (!is_delta[i]) {
                k_bufs[i] = torch::empty({1, config.n_kv_heads, total_cap + 2, head_dim}, h.options());
                v_bufs[i] = torch::empty({1, config.n_kv_heads, total_cap + 2, head_dim}, h.options());
            }
        }

        for (int64_t i = 0; i < config.n_layers; ++i) {
            if (is_delta[i]) {
                h = delta_blocks[i].forward_with_cache(h, delta_states[i]);
            } else {
                h = slow_blocks[i].forward_with_cache(h, k_bufs[i], v_bufs[i], kv_lens[i], cos_table, sin_table);
            }
        }
        h = detail::rms_norm(h, backbone_norm_w);
        auto last_logits = lm_head.forward(h.slice(1, t0 - 1, t0)).select(1, 0);

        std::vector<int64_t> generated_ids;
        generated_ids.reserve(max_new_tokens + 1);
        generated_ids.push_back(prompt_ids.back());

        double logprob_sum = 0.0;
        int64_t gen_steps = 0;
        int utf8_rem = 0;
        int64_t cont_lo = V4_BYTE_FALLBACK_START + 0x80;
        int64_t cont_hi = V4_BYTE_FALLBACK_START + 0xBF;
        std::vector<int64_t> one_tok(1, 0);

        for (int64_t pos = t0; pos < total_cap; ++pos) {
            auto logits_f = last_logits.to(torch::kFloat32).clone();
            float* lp_ptr = logits_f.data_ptr<float>();
            const float neg_inf = -std::numeric_limits<float>::infinity();

            if (utf8_rem > 0) {
                for (int64_t v = 0; v < config.vocab_size; ++v) {
                    if (v < cont_lo || v > cont_hi) lp_ptr[v] = neg_inf;
                }
            } else {
                lp_ptr[V4_PAD_ID] = neg_inf;
                lp_ptr[V4_BOS_ID] = neg_inf;
                lp_ptr[V4_TASK_ID] = neg_inf;
                for (int64_t v = 8; v < 16; ++v) lp_ptr[v] = neg_inf;
                for (int64_t b = 0x80; b <= 0xC1; ++b) lp_ptr[V4_BYTE_FALLBACK_START + b] = neg_inf;
                for (int64_t b = 0xF5; b <= 0xFF; ++b) lp_ptr[V4_BYTE_FALLBACK_START + b] = neg_inf;
                for (int64_t v = char_tokenizer.first_inactive_reserved; v < config.vocab_size; ++v) {
                    lp_ptr[v] = neg_inf;
                }
            }

            auto log_probs = torch::log_softmax(logits_f, -1);
            int64_t next_tok = log_probs.argmax(-1).item<int64_t>();
            double tok_lp = log_probs[0][next_tok].item<double>();

            logprob_sum += tok_lp;
            gen_steps += 1;
            generated_ids.push_back(next_tok);

            if (utf8_rem > 0) {
                utf8_rem -= 1;
                cont_lo = V4_BYTE_FALLBACK_START + 0x80;
                cont_hi = V4_BYTE_FALLBACK_START + 0xBF;
            } else if (next_tok >= V4_BYTE_FALLBACK_START && next_tok <= V4_BYTE_FALLBACK_END) {
                int64_t b = next_tok - V4_BYTE_FALLBACK_START;
                if (b >= 0xC2 && b <= 0xDF) {
                    utf8_rem = 1;
                    cont_lo = V4_BYTE_FALLBACK_START + 0x80;
                    cont_hi = V4_BYTE_FALLBACK_START + 0xBF;
                } else if (b >= 0xE0 && b <= 0xEF) {
                    utf8_rem = 2;
                    cont_lo = V4_BYTE_FALLBACK_START + (b == 0xE0 ? 0xA0 : 0x80);
                    cont_hi = V4_BYTE_FALLBACK_START + (b == 0xED ? 0x9F : 0xBF);
                } else if (b >= 0xF0 && b <= 0xF4) {
                    utf8_rem = 3;
                    cont_lo = V4_BYTE_FALLBACK_START + (b == 0xF0 ? 0x90 : 0x80);
                    cont_hi = V4_BYTE_FALLBACK_START + (b == 0xF4 ? 0x8F : 0xBF);
                }
            }

            if (next_tok == V4_EOS_ID || pos == total_cap - 1) {
                break;
            }

            one_tok[0] = next_tok;
            auto h_1 = v4_lookup_embeddings(one_tok).to(act_dtype);
            for (int64_t i = 0; i < config.n_layers; ++i) {
                if (is_delta[i]) {
                    h_1 = delta_blocks[i].forward_with_cache(h_1, delta_states[i]);
                } else {
                    h_1 = slow_blocks[i].forward_with_cache(h_1, k_bufs[i], v_bufs[i], kv_lens[i], cos_table, sin_table);
                }
            }
            h_1 = detail::rms_norm(h_1, backbone_norm_w);
            last_logits = lm_head.forward(h_1).select(1, 0);
        }

        double mean_lp = logprob_sum / std::max<int64_t>(1, gen_steps);
        double confidence = std::clamp(std::exp(mean_lp), 0.0, 1.0);
        confidence = std::round(confidence * 10000.0) / 10000.0;

        auto [think_text, json_text] = char_tokenizer.extract_json_payload(generated_ids);

        static const char* kCanonicalKeys[] = {
            "recipient_name", "phone", "province", "city", "district", "street", "detail_address"
        };
        nlohmann::json fields = nlohmann::json::object();
        for (const char* k : kCanonicalKeys) {
            fields[k] = "";
        }

        bool json_valid = false;
        try {
            auto candidate = nlohmann::json::parse(json_text);
            if (candidate.is_object()) {
                bool all_present = true;
                for (const char* k : kCanonicalKeys) {
                    if (candidate.contains(k)) {
                        fields[k] = candidate[k].is_string() ? candidate[k].get<std::string>() : candidate[k].dump();
                    } else {
                        all_present = false;
                    }
                }
                json_valid = all_present;
            }
        } catch (...) {
            json_valid = false;
        }

        InferResult out;
        out.fields = std::move(fields);
        out.raw_json = std::move(json_text);
        out.json_valid = json_valid;
        out.think_trace = std::move(think_text);
        out.thinking_mode = enable_think ? "slow_think" : "fast_direct";
        out.confidence = confidence;
        out.arch_hash = config.arch_hash;
        return out;
    }

    InferResult infer_single(
        const std::string& raw_text,
        const std::string& task_name = "recipient_extraction",
        bool enable_think = false,
        int64_t max_new_bytes = 512) const {
        if (config.tokenizer_mode == "char_byte_fallback") {
            return infer_single_char(raw_text, task_name, enable_think, max_new_bytes);
        }
        if (config.patch_mode == "utf8_boundary_4b") {
            return infer_single_utf8(raw_text, task_name, enable_think, max_new_bytes);
        }
        torch::NoGradGuard no_grad;

        auto prompt_ids = ByteTokenizer::build_prompt_ids(raw_text, task_name, enable_think);
        int64_t t0 = static_cast<int64_t>(prompt_ids.size());
        int64_t d = config.d_model;
        int64_t p = config.patch_size;
        int64_t total_cap = t0 + max_new_bytes;

        auto prefix = torch::tensor(prompt_ids, torch::kLong).unsqueeze(0);
        auto byte_emb = torch::embedding(byte_embedding_w, prefix);
        auto [conv_out, enc_conv_state] = local_conv.forward_with_cache(byte_emb, torch::Tensor());
        auto byte_hidden = detail::rms_norm(byte_emb + conv_out, local_norm_w);
        auto act_dtype = byte_hidden.scalar_type();

        int64_t n_complete = t0 / p;
        int64_t rem_start = n_complete * p;
        std::vector<torch::Tensor> pending_list;
        for (int64_t i = 0; i < t0 - rem_start; ++i) {
            pending_list.push_back(byte_hidden.slice(1, rem_start + i, rem_start + i + 1));
        }

        int64_t max_patches = (total_cap / p) + 2;
        int64_t head_dim = d / config.n_heads;

        std::vector<torch::Tensor> k_bufs(config.n_layers);
        std::vector<torch::Tensor> v_bufs(config.n_layers);
        std::vector<int64_t> kv_lens(config.n_layers, 0);
        std::vector<torch::Tensor> delta_states(config.n_layers);

        for (int64_t i = 0; i < config.n_layers; ++i) {
            if (!is_delta[i]) {
                k_bufs[i] = torch::empty({1, config.n_kv_heads, max_patches, head_dim}, byte_hidden.options());
                v_bufs[i] = torch::empty({1, config.n_kv_heads, max_patches, head_dim}, byte_hidden.options());
            }
        }

        torch::Tensor patch_hidden;
        torch::Tensor last_patch_hidden;
        if (n_complete > 0) {
            auto grouped = byte_hidden.slice(1, 0, rem_start).reshape({1, n_complete, p * d});
            auto h = detail::rms_norm(patch_proj.forward(grouped), patch_norm_w);
            for (int64_t i = 0; i < config.n_layers; ++i) {
                if (is_delta[i]) {
                    h = delta_blocks[i].forward_with_cache(h, delta_states[i]);
                } else {
                    h = slow_blocks[i].forward_with_cache(h, k_bufs[i], v_bufs[i], kv_lens[i], cos_table, sin_table);
                }
            }
            patch_hidden = detail::rms_norm(h, backbone_norm_w);
            last_patch_hidden = patch_hidden.slice(1, patch_hidden.size(1) - 1, patch_hidden.size(1));
        } else {
            patch_hidden = torch::empty({1, 0, d}, byte_hidden.options());
            last_patch_hidden = bos_patch.to(act_dtype);
        }

        auto bos = bos_patch.to(act_dtype);
        auto shifted = torch::cat({bos, patch_hidden}, 1);
        auto bpos = torch::arange(t0, torch::kLong);
        auto cidx = torch::clamp(torch::div(bpos + 1, p, "floor"), 0, shifted.size(1) - 1).to(torch::kLong);
        auto aligned = shifted.index_select(1, cidx) + torch::embedding(pos_in_patch_w, bpos % p).unsqueeze(0);
        auto fused = fuse_proj.forward(torch::cat({byte_hidden, aligned}, -1));
        auto [ref_out, dec_conv_state] = refine_conv.forward_with_cache(fused, torch::Tensor());
        auto last_logits = lm_head.forward(detail::rms_norm(fused + ref_out, out_norm_w)).select(1, t0 - 1);

        std::vector<torch::Tensor> pos_emb_slices;
        for (int64_t i = 0; i < p; ++i) {
            pos_emb_slices.push_back(pos_in_patch_w.select(0, i).to(act_dtype).view({1, 1, d}));
        }

        std::vector<int64_t> generated_ids;
        generated_ids.reserve(max_new_bytes + 1);
        generated_ids.push_back(prompt_ids.back());

        double logprob_sum = 0.0;
        int64_t gen_steps = 0;
        auto tok_in = torch::empty({1, 1}, torch::kLong);

        for (int64_t pos = t0; pos < total_cap; ++pos) {
            auto log_probs = torch::log_softmax(last_logits.to(torch::kFloat32), -1);
            int64_t next_tok = log_probs.argmax(-1).item<int64_t>();
            double tok_lp = log_probs[0][next_tok].item<double>();

            logprob_sum += tok_lp;
            gen_steps += 1;
            generated_ids.push_back(next_tok);

            if (next_tok == EOS_ID || pos == total_cap - 1) {
                break;
            }

            tok_in[0][0] = next_tok;
            auto emb_1 = torch::embedding(byte_embedding_w, tok_in);
            auto [conv_1, next_enc_state] = local_conv.forward_with_cache(emb_1, enc_conv_state);
            enc_conv_state = next_enc_state;
            auto bh_1 = detail::rms_norm(emb_1 + conv_1, local_norm_w);
            pending_list.push_back(bh_1);

            if (static_cast<int64_t>(pending_list.size()) == p) {
                torch::Tensor grouped_1 = (p == 1)
                    ? pending_list[0].reshape({1, 1, d})
                    : torch::cat(pending_list, 1).reshape({1, 1, p * d});
                pending_list.clear();
                auto h = detail::rms_norm(patch_proj.forward(grouped_1), patch_norm_w);
                for (int64_t i = 0; i < config.n_layers; ++i) {
                    if (is_delta[i]) {
                        h = delta_blocks[i].forward_with_cache(h, delta_states[i]);
                    } else {
                        h = slow_blocks[i].forward_with_cache(h, k_bufs[i], v_bufs[i], kv_lens[i], cos_table, sin_table);
                    }
                }
                last_patch_hidden = detail::rms_norm(h, backbone_norm_w);
            }

            auto aligned_1 = last_patch_hidden + pos_emb_slices[pos % p];
            auto fused_1 = fuse_proj.forward(torch::cat({bh_1, aligned_1}, -1));
            auto [ref_1, next_dec_state] = refine_conv.forward_with_cache(fused_1, dec_conv_state);
            dec_conv_state = next_dec_state;
            last_logits = lm_head.forward(detail::rms_norm(fused_1 + ref_1, out_norm_w)).select(1, 0);
        }

        double mean_lp = logprob_sum / std::max<int64_t>(1, gen_steps);
        double confidence = std::clamp(std::exp(mean_lp), 0.0, 1.0);
        confidence = std::round(confidence * 10000.0) / 10000.0;

        auto [think_text, json_text] = ByteTokenizer::extract_json_payload(generated_ids);

        static const char* kCanonicalKeys[] = {
            "recipient_name", "phone", "province", "city", "district", "street", "detail_address"
        };
        nlohmann::json fields = nlohmann::json::object();
        for (const char* k : kCanonicalKeys) {
            fields[k] = "";
        }

        bool json_valid = false;
        try {
            auto candidate = nlohmann::json::parse(json_text);
            if (candidate.is_object()) {
                bool all_present = true;
                for (const char* k : kCanonicalKeys) {
                    if (candidate.contains(k)) {
                        fields[k] = candidate[k].is_string() ? candidate[k].get<std::string>() : candidate[k].dump();
                    } else {
                        all_present = false;
                    }
                }
                json_valid = all_present;
            }
        } catch (...) {
            json_valid = false;
        }

        InferResult out;
        out.fields = std::move(fields);
        out.raw_json = std::move(json_text);
        out.json_valid = json_valid;
        out.think_trace = std::move(think_text);
        out.thinking_mode = enable_think ? "slow_think" : "fast_direct";
        out.confidence = confidence;
        out.arch_hash = config.arch_hash;
        return out;
    }

    InferResult infer_single_utf8(
        const std::string& raw_text,
        const std::string& task_name = "recipient_extraction",
        bool enable_think = false,
        int64_t max_new_bytes = 512) const {
        torch::NoGradGuard no_grad;

        auto prompt_ids = ByteTokenizer::build_prompt_ids(raw_text, task_name, enable_think);
        int64_t t0 = static_cast<int64_t>(prompt_ids.size());
        int64_t d = config.d_model;
        int64_t p = config.patch_size; // 4
        int64_t total_cap = t0 + max_new_bytes;

        auto prefix = torch::tensor(prompt_ids, torch::kLong).unsqueeze(0);
        auto byte_emb = torch::embedding(byte_embedding_w, prefix);
        auto [conv_out, enc_conv_state] = local_conv.forward_with_cache(byte_emb, torch::Tensor());
        auto byte_hidden = detail::rms_norm(byte_emb + conv_out, local_norm_w);
        auto act_dtype = byte_hidden.scalar_type();

        // Compute strictly causal UTF-8 boundary plan on prefix
        std::vector<int64_t> patch_ids(t0, 0);
        std::vector<int64_t> offsets(t0, 0);
        std::vector<int64_t> cidx_vec(t0, 0);

        int64_t cur_pid = -1;
        int64_t pending_cnt = 0;
        int pending_kind = 0; // 0=none, 1=ascii, 2=utf8, 3=ctrl/orphan
        int64_t pending_exp = 0;
        bool last_closed = true;

        for (int64_t i = 0; i < t0; ++i) {
            int64_t b = prompt_ids[i];
            bool continues = false;
            if (!last_closed) {
                if (pending_kind == 1 && b < 128 && pending_cnt < p) {
                    continues = true;
                } else if (pending_kind == 2 && b >= 128 && b < 192 && pending_cnt < pending_exp) {
                    continues = true;
                }
            }
            if (!continues) {
                cur_pid += 1;
                pending_cnt = 0;
                if (b >= 256) {
                    pending_kind = 3; pending_exp = 1;
                } else if (b < 128) {
                    pending_kind = 1; pending_exp = p;
                } else if (b >= 192 && b < 224) {
                    pending_kind = 2; pending_exp = 2;
                } else if (b >= 224 && b < 240) {
                    pending_kind = 2; pending_exp = 3;
                } else if (b >= 240 && b < 256) {
                    pending_kind = 2; pending_exp = 4;
                } else {
                    pending_kind = 3; pending_exp = 1;
                }
            }
            patch_ids[i] = cur_pid;
            offsets[i] = pending_cnt;
            pending_cnt += 1;
            last_closed = (pending_cnt >= pending_exp);
            cidx_vec[i] = cur_pid + (last_closed ? 1 : 0);
        }

        int64_t n_closed = cur_pid + (last_closed ? 1 : 0);
        int64_t max_patches = total_cap + 2;
        int64_t head_dim = d / config.n_heads;

        std::vector<torch::Tensor> k_bufs(config.n_layers);
        std::vector<torch::Tensor> v_bufs(config.n_layers);
        std::vector<int64_t> kv_lens(config.n_layers, 0);
        std::vector<torch::Tensor> delta_states(config.n_layers);

        for (int64_t i = 0; i < config.n_layers; ++i) {
            if (!is_delta[i]) {
                k_bufs[i] = torch::empty({1, config.n_kv_heads, max_patches, head_dim}, byte_hidden.options());
                v_bufs[i] = torch::empty({1, config.n_kv_heads, max_patches, head_dim}, byte_hidden.options());
            }
        }

        torch::Tensor patch_hidden;
        torch::Tensor last_patch_hidden;
        if (n_closed > 0) {
            auto slots = torch::zeros({1, n_closed, p, d}, byte_hidden.options());
            for (int64_t i = 0; i < t0; ++i) {
                if (patch_ids[i] < n_closed) {
                    slots[0][patch_ids[i]][offsets[i]].copy_(byte_hidden[0][i]);
                }
            }
            auto grouped = slots.view({1, n_closed, p * d});
            auto h = detail::rms_norm(patch_proj.forward(grouped), patch_norm_w);
            for (int64_t i = 0; i < config.n_layers; ++i) {
                if (is_delta[i]) {
                    h = delta_blocks[i].forward_with_cache(h, delta_states[i]);
                } else {
                    h = slow_blocks[i].forward_with_cache(h, k_bufs[i], v_bufs[i], kv_lens[i], cos_table, sin_table);
                }
            }
            patch_hidden = detail::rms_norm(h, backbone_norm_w);
            last_patch_hidden = patch_hidden.slice(1, patch_hidden.size(1) - 1, patch_hidden.size(1));
        } else {
            patch_hidden = torch::empty({1, 0, d}, byte_hidden.options());
            last_patch_hidden = bos_patch.to(act_dtype);
        }

        std::vector<torch::Tensor> pending_list;
        if (!last_closed) {
            for (int64_t i = t0 - pending_cnt; i < t0; ++i) {
                pending_list.push_back(byte_hidden.slice(1, i, i + 1));
            }
        } else {
            pending_kind = 0;
            pending_exp = 0;
        }

        auto bos = bos_patch.to(act_dtype);
        auto shifted = torch::cat({bos, patch_hidden}, 1);
        auto cidx_t = torch::tensor(cidx_vec, torch::kLong);
        auto off_t = torch::tensor(offsets, torch::kLong);
        auto aligned = shifted.index_select(1, cidx_t) + torch::embedding(pos_in_patch_w, off_t).unsqueeze(0);
        auto fused = fuse_proj.forward(torch::cat({byte_hidden, aligned}, -1));
        auto [ref_out, dec_conv_state] = refine_conv.forward_with_cache(fused, torch::Tensor());
        auto last_logits = lm_head.forward(detail::rms_norm(fused + ref_out, out_norm_w)).select(1, t0 - 1);

        std::vector<torch::Tensor> pos_emb_slices;
        for (int64_t i = 0; i < p; ++i) {
            pos_emb_slices.push_back(pos_in_patch_w.select(0, i).to(act_dtype).view({1, 1, d}));
        }
        auto zero_slot = torch::zeros({1, 1, d}, byte_hidden.options());

        auto flush_pending = [&]() {
            while (static_cast<int64_t>(pending_list.size()) < p) {
                pending_list.push_back(zero_slot);
            }
            auto grouped_1 = torch::cat(pending_list, 1).reshape({1, 1, p * d});
            pending_list.clear();
            pending_kind = 0;
            pending_exp = 0;
            auto h = detail::rms_norm(patch_proj.forward(grouped_1), patch_norm_w);
            for (int64_t i = 0; i < config.n_layers; ++i) {
                if (is_delta[i]) {
                    h = delta_blocks[i].forward_with_cache(h, delta_states[i]);
                } else {
                    h = slow_blocks[i].forward_with_cache(h, k_bufs[i], v_bufs[i], kv_lens[i], cos_table, sin_table);
                }
            }
            last_patch_hidden = detail::rms_norm(h, backbone_norm_w);
        };

        std::vector<int64_t> generated_ids;
        generated_ids.reserve(max_new_bytes + 1);
        generated_ids.push_back(prompt_ids.back());

        double logprob_sum = 0.0;
        int64_t gen_steps = 0;
        auto tok_in = torch::empty({1, 1}, torch::kLong);

        for (int64_t pos = t0; pos < total_cap; ++pos) {
            auto log_probs = torch::log_softmax(last_logits.to(torch::kFloat32), -1);
            int64_t next_tok = log_probs.argmax(-1).item<int64_t>();
            double tok_lp = log_probs[0][next_tok].item<double>();

            logprob_sum += tok_lp;
            gen_steps += 1;
            generated_ids.push_back(next_tok);

            if (next_tok == EOS_ID || pos == total_cap - 1) {
                break;
            }

            tok_in[0][0] = next_tok;
            auto emb_1 = torch::embedding(byte_embedding_w, tok_in);
            auto [conv_1, next_enc_state] = local_conv.forward_with_cache(emb_1, enc_conv_state);
            enc_conv_state = next_enc_state;
            auto bh_1 = detail::rms_norm(emb_1 + conv_1, local_norm_w);

            if (!pending_list.empty()) {
                bool continues = (pending_kind == 1 && next_tok < 128 && static_cast<int64_t>(pending_list.size()) < p)
                              || (pending_kind == 2 && next_tok >= 128 && next_tok < 192 && static_cast<int64_t>(pending_list.size()) < pending_exp);
                if (!continues) {
                    flush_pending();
                }
            }

            pending_list.push_back(bh_1);
            int64_t cur_offset = static_cast<int64_t>(pending_list.size()) - 1;
            if (pending_list.size() == 1) {
                if (next_tok >= 256) {
                    pending_kind = 3; pending_exp = 1;
                } else if (next_tok < 128) {
                    pending_kind = 1; pending_exp = p;
                } else if (next_tok >= 192 && next_tok < 224) {
                    pending_kind = 2; pending_exp = 2;
                } else if (next_tok >= 224 && next_tok < 240) {
                    pending_kind = 2; pending_exp = 3;
                } else if (next_tok >= 240 && next_tok < 256) {
                    pending_kind = 2; pending_exp = 4;
                } else {
                    pending_kind = 3; pending_exp = 1;
                }
            }

            if (static_cast<int64_t>(pending_list.size()) >= pending_exp) {
                flush_pending();
            }

            auto aligned_1 = last_patch_hidden + pos_emb_slices[cur_offset];
            auto fused_1 = fuse_proj.forward(torch::cat({bh_1, aligned_1}, -1));
            auto [ref_1, next_dec_state] = refine_conv.forward_with_cache(fused_1, dec_conv_state);
            dec_conv_state = next_dec_state;
            last_logits = lm_head.forward(detail::rms_norm(fused_1 + ref_1, out_norm_w)).select(1, 0);
        }

        double mean_lp = logprob_sum / std::max<int64_t>(1, gen_steps);
        double confidence = std::clamp(std::exp(mean_lp), 0.0, 1.0);
        confidence = std::round(confidence * 10000.0) / 10000.0;

        auto [think_text, json_text] = ByteTokenizer::extract_json_payload(generated_ids);

        static const char* kCanonicalKeys[] = {
            "recipient_name", "phone", "province", "city", "district", "street", "detail_address"
        };
        nlohmann::json fields = nlohmann::json::object();
        for (const char* k : kCanonicalKeys) {
            fields[k] = "";
        }

        bool json_valid = false;
        try {
            auto candidate = nlohmann::json::parse(json_text);
            if (candidate.is_object()) {
                bool all_present = true;
                for (const char* k : kCanonicalKeys) {
                    if (candidate.contains(k)) {
                        fields[k] = candidate[k].is_string() ? candidate[k].get<std::string>() : candidate[k].dump();
                    } else {
                        all_present = false;
                    }
                }
                json_valid = all_present;
            }
        } catch (...) {
            json_valid = false;
        }

        InferResult out;
        out.fields = std::move(fields);
        out.raw_json = std::move(json_text);
        out.json_valid = json_valid;
        out.think_trace = std::move(think_text);
        out.thinking_mode = enable_think ? "slow_think" : "fast_direct";
        out.confidence = confidence;
        out.arch_hash = config.arch_hash;
        return out;
    }
};

} // namespace biochain
