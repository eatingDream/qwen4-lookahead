// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Self-contained zero-dependency C++ loader & AVX2-ready forward helper for Qwen4-Lookahead
// (`lookahead_routers.safetensors`, 41.46 MB FP16) integrated into Niko1221/Strata v0.2.26+.
//
// Reads the universal 234-tensor FP16 safetensors file natively, converts U_L [64, 8448] and
// V_L [256, 64] to BF16 so Strata's existing AVX2 `bf16_rows_dot_multi` kernel executes the
// 4-stream HyperConnection residual lookahead asynchronously on the `strata-lookahead` CPU thread.

#pragma once

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace strata::core {

// Thread-local handoff of Layer L-1's precomputed GPU 4-stream HC residual delta `[n_tok, 256]` FP32
// plus zero-overhead side-stream sequence fence (`g_q4la_seq_ptr` / `g_q4la_seq_want`) from
// VerifyWindow host dispatch into `expert_pool_dispatch_multi` -> `RouterLookahead::submit`
// without altering any callback ABI or blocking `doorbell_publish*`.
inline thread_local const float* g_q4la_hc_ptr = nullptr;
inline thread_local int64_t g_q4la_hc_dim = 0;
inline thread_local const float* g_q4la_delta_ptr = nullptr;
inline thread_local int64_t g_q4la_delta_dim = 0;
inline thread_local const volatile uint32_t* g_q4la_seq_ptr = nullptr;
inline thread_local uint32_t g_q4la_seq_want = 0;

struct Qwen4LookaheadLayer {
    std::vector<uint16_t> u_bf16;   // [64, 8448] row-major BF16
    std::vector<int8_t>   u_i8;     // [64, 8448] row-major per-row symmetric INT8 (21.1 MiB GPU)
    std::vector<float>    u_scale;  // [64]       per-row FP32 dequant scales
    std::vector<uint16_t> v_bf16;   // [256, 64]  row-major BF16
    std::vector<float>    bias;     // [256]      FP32
    float x_scale = 1.0f;
    float cal_scale = 1.0f;
    float cal_bias = 0.0f;
    float margin_thresh = -1e30f;
    bool  valid = false;
};

class Qwen4LookaheadWeights {
public:
    static constexpr int kRank = 64;
    static constexpr int kHcCount = 4;
    static constexpr int kHidden = 2048;
    static constexpr int kHcDim = kHcCount * kHidden;        // 8192
    static constexpr int kExperts = 256;
    static constexpr int kFeatDim = kHcDim + kExperts;       // 8448

    bool loaded = false;
    float tau = 0.0f;   // 0.0 => disabled (strict apples-to-apples top-k vs native); >0 => calibrated margin gate
    std::vector<Qwen4LookaheadLayer> layers;
    std::atomic<uint64_t> calls{0};
    std::atomic<uint64_t> hc_nonzero_calls{0};

    static inline float fp16_to_f32(uint16_t h) noexcept {
        const uint32_t sign = (uint32_t)(h >> 15) << 31;
        uint32_t exp = (h >> 10) & 0x1Fu;
        uint32_t mant = h & 0x3FFu;
        uint32_t f = 0;
        if (exp == 0) {
            if (mant == 0) {
                f = sign;
            } else {
                // Subnormal
                exp = 1;
                while ((mant & 0x400u) == 0) {
                    mant <<= 1;
                    --exp;
                }
                mant &= 0x3FFu;
                f = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
            }
        } else if (exp == 31) {
            f = sign | 0x7F800000u | (mant << 13);
        } else {
            f = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
        }
        float out = 0.0f;
        std::memcpy(&out, &f, sizeof(out));
        return out;
    }

    static inline uint16_t f32_to_bf16(float x) noexcept {
        uint32_t u = 0;
        std::memcpy(&u, &x, sizeof(u));
        const uint32_t lsb = (u >> 16) & 1u;
        return static_cast<uint16_t>((u + 0x7FFFu + lsb) >> 16);
    }

    static bool parse_safetensors_offsets(
        const std::string& header,
        std::unordered_map<std::string, std::pair<uint64_t, uint64_t>>& out) {
        size_t pos = 0;
        while ((pos = header.find("\"layer_", pos)) != std::string::npos) {
            const size_t key_end = header.find('"', pos + 1);
            if (key_end == std::string::npos) break;
            const std::string key = header.substr(pos + 1, key_end - pos - 1);
            const size_t off_key = header.find("\"data_offsets\"", key_end);
            if (off_key == std::string::npos) break;
            const size_t lb = header.find('[', off_key);
            const size_t comma = header.find(',', lb);
            const size_t rb = header.find(']', comma);
            if (lb == std::string::npos || comma == std::string::npos || rb == std::string::npos) break;
            const uint64_t a = std::strtoull(header.c_str() + lb + 1, nullptr, 10);
            const uint64_t b = std::strtoull(header.c_str() + comma + 1, nullptr, 10);
            out[key] = {a, b};
            pos = rb + 1;
        }
        return !out.empty();
    }

    bool load_from_env(int64_t n_layers, int64_t n_embd, int64_t n_expert) {
        const char* path = std::getenv("STRATA_QWEN4_LOOKAHEAD");
        if (path == nullptr || path[0] == '\0') return false;
        if (n_embd != kHidden || n_expert != kExperts) {
            std::fprintf(stderr, "strata q4la: skipped (expected 2048x256, got %lldx%lld)\n",
                         (long long)n_embd, (long long)n_expert);
            return false;
        }
        if (const char* tv = std::getenv("STRATA_QWEN4_LOOKAHEAD_TAU"); tv != nullptr && tv[0] != '\0') {
            tau = std::strtof(tv, nullptr);
        }
        return load_file(path, n_layers);
    }

    bool load_file(const char* path, int64_t n_layers) {
        std::ifstream ifs(path, std::ios::binary);
        if (!ifs) {
            std::fprintf(stderr, "strata q4la: failed to open %s\n", path);
            return false;
        }
        uint64_t header_len = 0;
        ifs.read(reinterpret_cast<char*>(&header_len), 8);
        if (!ifs || header_len == 0 || header_len > (16ull << 20)) {
            std::fprintf(stderr, "strata q4la: invalid safetensors header length %llu\n",
                         (unsigned long long)header_len);
            return false;
        }
        std::string header(header_len, '\0');
        ifs.read(header.data(), static_cast<std::streamsize>(header_len));
        if (!ifs) return false;

        std::unordered_map<std::string, std::pair<uint64_t, uint64_t>> offsets;
        if (!parse_safetensors_offsets(header, offsets)) {
            std::fprintf(stderr, "strata q4la: failed to parse safetensors offsets in %s\n", path);
            return false;
        }

        const uint64_t data_base = 8ull + header_len;
        auto read_fp16_vec = [&](const std::string& name, size_t expected_elems, std::vector<uint16_t>& raw) -> bool {
            const auto it = offsets.find(name);
            if (it == offsets.end()) return false;
            const uint64_t bytes = it->second.second - it->second.first;
            if (bytes != expected_elems * 2ull) return false;
            raw.resize(expected_elems);
            ifs.seekg(static_cast<std::streamoff>(data_base + it->second.first), std::ios::beg);
            ifs.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(bytes));
            return static_cast<bool>(ifs);
        };

        layers.assign(static_cast<size_t>(n_layers), Qwen4LookaheadLayer{});
        int ok_layers = 0;
        std::vector<uint16_t> raw;
        for (int64_t l = 1; l < n_layers; ++l) {
            char pfx[32];
            std::snprintf(pfx, sizeof(pfx), "layer_%02lld", (long long)l);
            const std::string sp(pfx);
            auto& L = layers[static_cast<size_t>(l)];

            if (!read_fp16_vec(sp + ".u_proj.weight", (size_t)kRank * kFeatDim, raw)) continue;
            L.u_bf16.resize(raw.size());
            L.u_i8.resize(raw.size());
            L.u_scale.resize(kRank);
            for (int r = 0; r < kRank; ++r) {
                const size_t row_off = (size_t)r * kFeatDim;
                float amax = 0.0f;
                for (int c = 0; c < kFeatDim; ++c) {
                    const float fv = fp16_to_f32(raw[row_off + c]);
                    L.u_bf16[row_off + c] = f32_to_bf16(fv);
                    const float av = std::fabs(fv);
                    if (av > amax) amax = av;
                }
                const float sc = amax > 1e-12f ? (amax / 127.0f) : 1.0f;
                const float inv_sc = 1.0f / sc;
                L.u_scale[(size_t)r] = sc;
                for (int c = 0; c < kFeatDim; ++c) {
                    const float qf = fp16_to_f32(raw[row_off + c]) * inv_sc;
                    int qi = static_cast<int>(std::lrintf(qf));
                    qi = std::max(-127, std::min(127, qi));
                    L.u_i8[row_off + c] = static_cast<int8_t>(qi);
                }
            }

            if (!read_fp16_vec(sp + ".v_proj.weight", (size_t)kExperts * kRank, raw)) continue;
            L.v_bf16.resize(raw.size());
            for (size_t i = 0; i < raw.size(); ++i) L.v_bf16[i] = f32_to_bf16(fp16_to_f32(raw[i]));

            if (!read_fp16_vec(sp + ".v_proj.bias", (size_t)kExperts, raw)) continue;
            L.bias.resize(raw.size());
            for (size_t i = 0; i < raw.size(); ++i) L.bias[i] = fp16_to_f32(raw[i]);

            if (!read_fp16_vec(sp + ".x_scale", 1, raw)) continue;
            L.x_scale = fp16_to_f32(raw[0]);

            if (read_fp16_vec(sp + ".cal_scale", 1, raw)) L.cal_scale = fp16_to_f32(raw[0]);
            if (read_fp16_vec(sp + ".cal_bias", 1, raw)) L.cal_bias = fp16_to_f32(raw[0]);

            if (tau > 0.0f) {
                const float tc = std::min(std::max(tau, 1e-4f), 1.0f - 1e-4f);
                const float logit_t = std::log(tc / (1.0f - tc));
                L.margin_thresh = (logit_t - L.cal_bias) / std::max(L.cal_scale, 1e-6f);
            } else {
                L.margin_thresh = -1e30f;
            }
            L.valid = true;
            ++ok_layers;
        }
        loaded = (ok_layers > 0);
        std::fprintf(stderr,
                     "strata q4la: loaded %d/%lld 4-stream HC lookahead layers from %s (tau=%.3f)\n",
                     ok_layers, (long long)(n_layers - 1), path, tau);
        return loaded;
    }

    // Apply GPU-computed residual delta `[nt, 256]` directly into `logits` on CPU (< 0.001 ms/layer).
    void apply_gpu_delta(int64_t target_layer, const float* delta, int64_t nt, float* logits) {
        const auto& L = layers[static_cast<size_t>(target_layer)];
        bool any_nz = false;
        for (int64_t t = 0; t < nt; ++t) {
            float* lt = logits + (size_t)t * kExperts;
            const float* dt = delta + (size_t)t * kExperts;
            for (int e = 0; e < kExperts; ++e) {
                const float d = dt[e];
                if (d * d > 1e-10f) any_nz = true;
                lt[e] = L.x_scale * lt[e] + d + L.bias[(size_t)e];
            }
        }
        calls.fetch_add(1, std::memory_order_relaxed);
        if (any_nz) hc_nonzero_calls.fetch_add(1, std::memory_order_relaxed);
    }

    // Build normalized feature row `[nt, 8448]` = [RMSNorm_per_stream(hc [4,2048]), LayerNorm(z_prev [256])].
    void build_features(const float* hc, const float* z_prev, int64_t nt, float* feat_out) {
        bool any_nz = false;
        for (int64_t t = 0; t < nt; ++t) {
            const float* h_tok = hc + (size_t)t * kHcDim;
            float* f_tok = feat_out + (size_t)t * kFeatDim;
            for (int s = 0; s < kHcCount; ++s) {
                const float* hs = h_tok + (size_t)s * kHidden;
                float* fd = f_tok + (size_t)s * kHidden;
                float ss = 0.0f;
                for (int d = 0; d < kHidden; ++d) ss += hs[d] * hs[d];
                if (ss > 1e-8f) any_nz = true;
                const float inv = 1.0f / std::sqrt(ss / (float)kHidden + 1e-6f);
                for (int d = 0; d < kHidden; ++d) fd[d] = hs[d] * inv;
            }
            const float* zp = z_prev + (size_t)t * kExperts;
            float* fz = f_tok + kHcDim;
            float mu = 0.0f;
            for (int e = 0; e < kExperts; ++e) mu += zp[e];
            mu /= (float)kExperts;
            float var = 0.0f;
            for (int e = 0; e < kExperts; ++e) {
                const float dv = zp[e] - mu;
                var += dv * dv;
            }
            const float inv = 1.0f / std::sqrt(var / (float)kExperts + 1e-5f);
            for (int e = 0; e < kExperts; ++e) fz[e] = (zp[e] - mu) * inv;
        }
        calls.fetch_add(1, std::memory_order_relaxed);
        if (any_nz) hc_nonzero_calls.fetch_add(1, std::memory_order_relaxed);
    }
};

}  // namespace strata::core
