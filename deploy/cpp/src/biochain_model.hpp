#pragma once

#include <torch/script.h>
#include <torch/torch.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "byte_tokenizer.hpp"

namespace biochain {

struct BioChainConfig {
    std::string tier = "v2_base";
    std::string arch_hash;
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
        cfg.arch_hash = j.value("arch_hash", "");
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
        cfg.rope_theta = j.value("rope_theta", 10000.0);
        return cfg;
    }

    bool is_delta_layer(int64_t layer_idx) const {
        return ((layer_idx + 1) % delta_layer_stride) == 0;
    }
};

namespace detail {

inline torch::Tensor rms_norm(const torch::Tensor& x, const torch::Tensor& weight, double eps = 1e-6) {
    auto x_f = x.to(torch::kFloat32);
    auto inv_rms = torch::rsqrt(x_f.pow(2).mean(-1, /*keepdim=*/true) + eps);
    return (x_f * inv_rms).to(x.scalar_type()) * weight;
}

inline torch::Tensor linear_no_bias(const torch::Tensor& x, const torch::Tensor& weight) {
    return torch::nn::functional::linear(x, weight);
}

inline torch::Tensor linear_with_bias(const torch::Tensor& x, const torch::Tensor& weight, const torch::Tensor& bias) {
    return torch::nn::functional::linear(x, weight, bias);
}

inline torch::Tensor rotate_half(const torch::Tensor& x) {
    int64_t half = x.size(-1) / 2;
    auto x1 = x.slice(-1, 0, half);
    auto x2 = x.slice(-1, half, x.size(-1));
    return torch::cat({-x2, x1}, -1);
}

} // namespace detail

struct CausalByteConv1d {
    torch::Tensor depthwise_w; // [D, K]
    torch::Tensor pointwise_w; // [D, D]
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
            return {detail::linear_no_bias(torch::silu(out), pointwise_w), new_state};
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
        return {detail::linear_no_bias(torch::silu(out), pointwise_w), new_state};
    }
};

struct SwiGLUFFN {
    torch::Tensor gate_proj_w;
    torch::Tensor up_proj_w;
    torch::Tensor down_proj_w;

    torch::Tensor forward(const torch::Tensor& x) const {
        auto g = torch::silu(detail::linear_no_bias(x, gate_proj_w));
        auto u = detail::linear_no_bias(x, up_proj_w);
        return detail::linear_no_bias(g * u, down_proj_w);
    }
};

struct SlowBlock {
    torch::Tensor norm1_w;
    torch::Tensor q_proj_w;
    torch::Tensor k_proj_w;
    torch::Tensor v_proj_w;
    torch::Tensor o_proj_w;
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

        auto q = detail::linear_no_bias(h, q_proj_w).view({bsz, seq_len, n_heads, head_dim}).transpose(1, 2);
        auto k = detail::linear_no_bias(h, k_proj_w).view({bsz, seq_len, n_kv_heads, head_dim}).transpose(1, 2);
        auto v = detail::linear_no_bias(h, v_proj_w).view({bsz, seq_len, n_kv_heads, head_dim}).transpose(1, 2);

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
        auto out = x + detail::linear_no_bias(attn_out, o_proj_w);
        out = out + ffn.forward(detail::rms_norm(out, norm2_w));
        return out;
    }
};

struct DeltaBlock {
    torch::Tensor norm1_w;
    torch::Tensor q_proj_w;
    torch::Tensor k_proj_w;
    torch::Tensor v_proj_w;
    torch::Tensor o_proj_w;
    torch::Tensor forget_proj_w;
    torch::Tensor forget_proj_b;
    torch::Tensor write_proj_w;
    torch::Tensor write_proj_b;
    torch::Tensor out_gate_w;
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
                detail::linear_no_bias(h, q_proj_w).view({bsz, n_heads, head_dim}),
                F::NormalizeFuncOptions().p(2).dim(-1).eps(1e-6)).to(torch::kFloat32);
            auto k = F::normalize(
                detail::linear_no_bias(h, k_proj_w).view({bsz, n_heads, head_dim}),
                F::NormalizeFuncOptions().p(2).dim(-1).eps(1e-6)).to(torch::kFloat32);
            auto v = detail::linear_no_bias(h, v_proj_w).view({bsz, n_heads, head_dim}).to(torch::kFloat32);
            auto lam = torch::sigmoid(detail::linear_with_bias(h, forget_proj_w, forget_proj_b).squeeze(1))
                           .to(torch::kFloat32).clamp(1e-4, 1.0).unsqueeze(-1).unsqueeze(-1);
            auto beta = torch::sigmoid(detail::linear_with_bias(h, write_proj_w, write_proj_b).squeeze(1))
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
            out = out * torch::silu(detail::linear_no_bias(h, out_gate_w));
            mem_out = detail::linear_no_bias(out, o_proj_w);
        } else {
            int64_t c = chunk_size;
            auto q = F::normalize(
                detail::linear_no_bias(h, q_proj_w).view({bsz, seq_len, n_heads, head_dim}).transpose(1, 2),
                F::NormalizeFuncOptions().p(2).dim(-1).eps(1e-6));
            auto k = F::normalize(
                detail::linear_no_bias(h, k_proj_w).view({bsz, seq_len, n_heads, head_dim}).transpose(1, 2),
                F::NormalizeFuncOptions().p(2).dim(-1).eps(1e-6));
            auto v = detail::linear_no_bias(h, v_proj_w).view({bsz, seq_len, n_heads, head_dim}).transpose(1, 2);
            auto lam = torch::sigmoid(detail::linear_with_bias(h, forget_proj_w, forget_proj_b)).transpose(1, 2).unsqueeze(-1);
            auto beta = torch::sigmoid(detail::linear_with_bias(h, write_proj_w, write_proj_b)).transpose(1, 2).unsqueeze(-1);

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
            out = out * torch::silu(detail::linear_no_bias(h, out_gate_w));
            mem_out = detail::linear_no_bias(out, o_proj_w);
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

    // Encoder
    torch::Tensor byte_embedding_w;
    CausalByteConv1d local_conv;
    torch::Tensor local_norm_w;
    torch::Tensor patch_proj_w;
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
    torch::Tensor fuse_proj_w;
    CausalByteConv1d refine_conv;
    torch::Tensor out_norm_w;
    torch::Tensor lm_head_w;

    void load(const std::string& config_path, const std::string& weights_path) {
        config = BioChainConfig::from_json_file(config_path);

        torch::jit::script::Module archive = torch::jit::load(weights_path, torch::kCPU);
        std::unordered_map<std::string, torch::Tensor> tensors;
        for (const auto& buf : archive.named_buffers(/*recurse=*/false)) {
            std::string key = buf.name;
            // Convert '__' back to '.'
            size_t pos = 0;
            while ((pos = key.find("__", pos)) != std::string::npos) {
                key.replace(pos, 2, ".");
                pos += 1;
            }
            tensors.emplace(std::move(key), buf.value.contiguous());
        }

        auto get = [&](const std::string& k) -> torch::Tensor {
            auto it = tensors.find(k);
            if (it == tensors.end()) {
                throw std::runtime_error("Missing weight tensor: " + k);
            }
            return it->second;
        };

        byte_embedding_w = get("patch_encoder.byte_embedding.weight");
        local_conv.depthwise_w = get("patch_encoder.local_conv.depthwise.weight").squeeze(1);
        local_conv.pointwise_w = get("patch_encoder.local_conv.pointwise.weight");
        local_norm_w = get("patch_encoder.local_norm.weight");
        patch_proj_w = get("patch_encoder.patch_proj.weight");
        patch_norm_w = get("patch_encoder.patch_norm.weight");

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
                b.q_proj_w = get(p + "delta_mem.q_proj.weight");
                b.k_proj_w = get(p + "delta_mem.k_proj.weight");
                b.v_proj_w = get(p + "delta_mem.v_proj.weight");
                b.o_proj_w = get(p + "delta_mem.o_proj.weight");
                b.forget_proj_w = get(p + "delta_mem.forget_proj.weight");
                b.forget_proj_b = get(p + "delta_mem.forget_proj.bias");
                b.write_proj_w = get(p + "delta_mem.write_proj.weight");
                b.write_proj_b = get(p + "delta_mem.write_proj.bias");
                b.out_gate_w = get(p + "delta_mem.out_gate.weight");
                b.out_norm_w = get(p + "delta_mem.out_norm.weight");
                b.norm2_w = get(p + "norm2.weight");
                b.ffn.gate_proj_w = get(p + "ffn.gate_proj.weight");
                b.ffn.up_proj_w = get(p + "ffn.up_proj.weight");
                b.ffn.down_proj_w = get(p + "ffn.down_proj.weight");
            } else {
                is_delta[i] = false;
                auto& b = slow_blocks[i];
                b.d_model = config.d_model;
                b.n_heads = config.n_heads;
                b.n_kv_heads = config.n_kv_heads;
                b.head_dim = head_dim;
                b.kv_repeat = kv_repeat;
                b.norm1_w = get(p + "norm1.weight");
                b.q_proj_w = get(p + "attn.q_proj.weight");
                b.k_proj_w = get(p + "attn.k_proj.weight");
                b.v_proj_w = get(p + "attn.v_proj.weight");
                b.o_proj_w = get(p + "attn.o_proj.weight");
                b.norm2_w = get(p + "norm2.weight");
                b.ffn.gate_proj_w = get(p + "ffn.gate_proj.weight");
                b.ffn.up_proj_w = get(p + "ffn.up_proj.weight");
                b.ffn.down_proj_w = get(p + "ffn.down_proj.weight");
            }
        }

        backbone_norm_w = get("backbone_norm.weight");
        bos_patch = get("byte_decoder.bos_patch");
        pos_in_patch_w = get("byte_decoder.pos_in_patch.weight");
        fuse_proj_w = get("byte_decoder.fuse_proj.weight");
        refine_conv.depthwise_w = get("byte_decoder.refine_conv.depthwise.weight").squeeze(1);
        refine_conv.pointwise_w = get("byte_decoder.refine_conv.pointwise.weight");
        out_norm_w = get("byte_decoder.out_norm.weight");
        lm_head_w = get("byte_decoder.lm_head.weight");

        // Precompute RoPE cos/sin table up to max_byte_len patches
        int64_t max_rope_len = std::max<int64_t>(1024, config.max_byte_len + 256);
        auto inv_freq = 1.0 / torch::pow(
            config.rope_theta,
            torch::arange(0, head_dim, 2, torch::kFloat32) / static_cast<double>(head_dim));
        auto positions = torch::arange(max_rope_len, torch::kFloat32);
        auto freqs = torch::outer(positions, inv_freq);
        auto emb = torch::cat({freqs, freqs}, -1);
        auto act_dtype = byte_embedding_w.scalar_type();
        cos_table = emb.cos().to(act_dtype).unsqueeze(0).unsqueeze(0);
        sin_table = emb.sin().to(act_dtype).unsqueeze(0).unsqueeze(0);
    }

    InferResult infer_single(
        const std::string& raw_text,
        const std::string& task_name = "recipient_extraction",
        bool enable_think = false,
        int64_t max_new_bytes = 512) const {
        torch::NoGradGuard no_grad;

        auto prompt_ids = ByteTokenizer::build_prompt_ids(raw_text, task_name, enable_think);
        int64_t t0 = static_cast<int64_t>(prompt_ids.size());
        int64_t d = config.d_model;
        int64_t p = config.patch_size;
        int64_t total_cap = t0 + max_new_bytes;

        auto prefix = torch::tensor(prompt_ids, torch::kLong).unsqueeze(0); // [1, t0]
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
            auto h = detail::rms_norm(detail::linear_no_bias(grouped, patch_proj_w), patch_norm_w);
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

        // Prefill local byte decoder
        auto bos = bos_patch.to(act_dtype);
        auto shifted = torch::cat({bos, patch_hidden}, 1);
        auto bpos = torch::arange(t0, torch::kLong);
        auto cidx = torch::clamp(torch::div(bpos + 1, p, "floor"), 0, shifted.size(1) - 1).to(torch::kLong);
        auto aligned = shifted.index_select(1, cidx) + torch::embedding(pos_in_patch_w, bpos % p).unsqueeze(0);
        auto fused = detail::linear_no_bias(torch::cat({byte_hidden, aligned}, -1), fuse_proj_w);
        auto [ref_out, dec_conv_state] = refine_conv.forward_with_cache(fused, torch::Tensor());
        auto last_logits = detail::linear_no_bias(detail::rms_norm(fused + ref_out, out_norm_w), lm_head_w)
                               .select(1, t0 - 1); // [1, 264]

        std::vector<torch::Tensor> pos_emb_slices;
        for (int64_t i = 0; i < p; ++i) {
            pos_emb_slices.push_back(pos_in_patch_w.select(0, i).to(act_dtype).view({1, 1, d}));
        }

        std::vector<int64_t> generated_ids;
        generated_ids.reserve(max_new_bytes + 1);
        // Match Python's full_ids[0, len(prompt_ids) - 1:]
        generated_ids.push_back(prompt_ids.back());

        double logprob_sum = 0.0;
        int64_t gen_steps = 0;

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

            auto tok_in = torch::tensor({{next_tok}}, torch::kLong);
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
                auto h = detail::rms_norm(detail::linear_no_bias(grouped_1, patch_proj_w), patch_norm_w);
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
            auto fused_1 = detail::linear_no_bias(torch::cat({bh_1, aligned_1}, -1), fuse_proj_w);
            auto [ref_1, next_dec_state] = refine_conv.forward_with_cache(fused_1, dec_conv_state);
            dec_conv_state = next_dec_state;
            last_logits = detail::linear_no_bias(detail::rms_norm(fused_1 + ref_1, out_norm_w), lm_head_w).select(1, 0);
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
