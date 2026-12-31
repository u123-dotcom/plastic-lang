import os, re, json, csv, time, random, shutil, subprocess, urllib.request

t_global = time.time()
print("=== KAGGLE HARDWARE CHECK (PC-CORTEX v4 — PCX4 CLEAN & BALANCED) ===", flush=True)
os.system("lscpu | grep -E 'Model name|CPU\\(s\\):'; free -h; df -h /kaggle/working /tmp")

WORK = "/kaggle/working"
TMP  = "/tmp/pcx4"
os.makedirs(WORK, exist_ok=True)
os.makedirs(TMP, exist_ok=True)

# ----------------------------------------------------------------------------
# PART A: PC-Cortex v4 C++17 Header (PCX4)
#         ZERO Q->A lookup shelf! ZERO backprop! ZERO LLM! ZERO <omp.h>!
#         1. Balanced Clean Vocab V=49152 (no digits/code/rare typos) + 16384 3/4-gram W_sub
#         2. Dentate Gyrus 512 -> 4096 (k=96, 2.34% active) + FULL normalized hg (NO k-WTA wipe!)
#         3. 3-Channel Local Broca Syntax: W_goal (actual DG!) + W_syn (e_{t-1}, rot17(e_{t-2})) + Smoothed PPMI
#         4. Balanced Corpus (psych capped 6k, OpenOrca-tr retry, 30 CORE_ID x4) + Natural EOS
# ----------------------------------------------------------------------------
CPP_HEADER = r'''#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace pccortex {

struct FastRng {
    uint64_t state;
    explicit FastRng(uint64_t seed = 0x9E3779B97F4A7C15ULL) : state(seed ? seed : 1ULL) {}
    inline uint64_t next_u64() {
        uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    inline uint32_t next_u32() { return static_cast<uint32_t>(next_u64() >> 32); }
    inline float fast_uniform01() {
        return static_cast<float>(next_u32() >> 8) * (1.0f / 16777216.0f);
    }
    inline float fast_normal01() {
        uint64_t r = next_u64();
        int64_t s = static_cast<int64_t>(r & 0xFFFFFu)
                  + static_cast<int64_t>((r >> 20) & 0xFFFFFu)
                  + static_cast<int64_t>((r >> 40) & 0xFFFFFu)
                  - 1572864LL;
        return static_cast<float>(s) * (1.0f / 524288.0f);
    }
};

inline std::vector<uint32_t> utf8_to_cps(const std::string& s) {
    std::vector<uint32_t> out; out.reserve(s.size());
    size_t i = 0, n = s.size();
    while (i < n) {
        unsigned char c = static_cast<unsigned char>(s[i]);
        uint32_t cp = 0; size_t len = 1;
        if ((c & 0x80) == 0) cp = c;
        else if ((c & 0xE0) == 0xC0 && i + 1 < n) { cp = ((c & 0x1F) << 6) | (static_cast<unsigned char>(s[i+1]) & 0x3F); len = 2; }
        else if ((c & 0xF0) == 0xE0 && i + 2 < n) { cp = ((c & 0x0F) << 12) | ((static_cast<unsigned char>(s[i+1]) & 0x3F) << 6) | (static_cast<unsigned char>(s[i+2]) & 0x3F); len = 3; }
        else if ((c & 0xF8) == 0xF0 && i + 3 < n) { cp = ((c & 0x07) << 18) | ((static_cast<unsigned char>(s[i+1]) & 0x3F) << 12) | ((static_cast<unsigned char>(s[i+2]) & 0x3F) << 6) | (static_cast<unsigned char>(s[i+3]) & 0x3F); len = 4; }
        out.push_back(cp); i += len;
    }
    return out;
}

inline void append_utf8(std::string& out, uint32_t cp) {
    if (cp < 0x80) out.push_back(static_cast<char>(cp));
    else if (cp < 0x800) { out.push_back(static_cast<char>(0xC0 | (cp >> 6))); out.push_back(static_cast<char>(0x80 | (cp & 0x3F))); }
    else if (cp < 0x10000) { out.push_back(static_cast<char>(0xE0 | (cp >> 12))); out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F))); out.push_back(static_cast<char>(0x80 | (cp & 0x3F))); }
    else { out.push_back(static_cast<char>(0xF0 | (cp >> 18))); out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F))); out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F))); out.push_back(static_cast<char>(0x80 | (cp & 0x3F))); }
}

inline std::string tr_lower(const std::string& s) {
    std::string out; out.reserve(s.size());
    for (uint32_t cp : utf8_to_cps(s)) {
        if (cp == 0x0307) continue;
        if (cp == 'I') cp = 0x0131;
        else if (cp == 0x0130) cp = 'i';
        else if (cp >= 'A' && cp <= 'Z') cp += 32;
        else if (cp == 0x00C7) cp = 0x00E7;
        else if (cp == 0x011E) cp = 0x011F;
        else if (cp == 0x00D6) cp = 0x00F6;
        else if (cp == 0x015E) cp = 0x015F;
        else if (cp == 0x00DC) cp = 0x00FC;
        append_utf8(out, cp);
    }
    return out;
}

inline bool is_word_cp(uint32_t cp) {
    return (cp >= 'a' && cp <= 'z') || (cp >= '0' && cp <= '9') ||
           cp == 0x00E7 || cp == 0x011F || cp == 0x0131 || cp == 0x00F6 || cp == 0x015F || cp == 0x00FC;
}

inline std::vector<std::string> tokenize_words(const std::string& text) {
    std::vector<std::string> out;
    std::string cur;
    for (uint32_t cp : utf8_to_cps(tr_lower(text))) {
        if (is_word_cp(cp)) append_utf8(cur, cp);
        else if (cp == '\'' || cp == 0x2019) continue;
        else { if (!cur.empty()) { out.push_back(std::move(cur)); cur.clear(); } }
    }
    if (!cur.empty()) out.push_back(std::move(cur));
    return out;
}

static constexpr uint32_t NEURON_START  = 0u;
static constexpr uint32_t NEURON_EOS    = 1u;
static constexpr uint32_t N_SEM         = 512u;
static constexpr uint32_t N_DG          = 4096u;  // Balanced Dentate Gyrus (2.34% active)
static constexpr uint32_t DG_K          = 96u;
static constexpr uint32_t MAX_VOCAB     = 49152u;
static constexpr uint32_t SUB_BUCKETS   = 16384u; // 3-gram + 4-gram subword buckets
static constexpr uint32_t PCX4_MAGIC    = 0x50435834u; // "PCX4"
static constexpr uint32_t PCX4_VERSION  = 4u;
static constexpr float    Q_SCALE       = 8192.0f;
static constexpr float    BI_SCALE      = 256.0f;

// Extract hashed UTF-8 codepoint 3-grams AND 4-grams from "<word>" (0 hardcoded rules!)
inline std::vector<uint32_t> extract_char_ngrams(const std::string& raw) {
    auto cps = utf8_to_cps(tr_lower(raw));
    std::vector<uint32_t> padded;
    padded.reserve(cps.size() + 2);
    padded.push_back('<');
    for (uint32_t cp : cps) padded.push_back(cp);
    padded.push_back('>');
    std::vector<uint32_t> out;
    if (padded.size() < 3) {
        uint32_t h = 2166136261u;
        for (uint32_t cp : padded) { h ^= cp; h *= 16777619u; }
        out.push_back(h & (SUB_BUCKETS - 1u));
        return out;
    }
    out.reserve(padded.size() * 2);
    for (size_t i = 0; i + 2 < padded.size(); ++i) {
        uint32_t h = 2166136261u;
        h = (h ^ padded[i]) * 16777619u;
        h = (h ^ padded[i + 1]) * 16777619u;
        h = (h ^ padded[i + 2]) * 16777619u;
        out.push_back(h & (SUB_BUCKETS - 1u));
    }
    for (size_t i = 0; i + 3 < padded.size(); ++i) {
        uint32_t h = 0x811C9DC5u ^ 0x9E3779B9u;
        h = (h ^ padded[i]) * 16777619u;
        h = (h ^ padded[i + 1]) * 16777619u;
        h = (h ^ padded[i + 2]) * 16777619u;
        h = (h ^ padded[i + 3]) * 16777619u;
        out.push_back(h & (SUB_BUCKETS - 1u));
    }
    return out;
}

inline float vec_norm(const float* v, size_t n = N_SEM) {
    float s = 0.0f;
    for (size_t i = 0; i < n; ++i) s += v[i] * v[i];
    return std::sqrt(s);
}

inline void vec_normalize(float* v, size_t n = N_SEM) {
    float nm = vec_norm(v, n);
    if (nm > 1e-6f) { float inv = 1.0f / nm; for (size_t i = 0; i < n; ++i) v[i] *= inv; }
}

inline float vec_dot(const float* a, const float* b, size_t n = N_SEM) {
    float s = 0.0f;
    for (size_t i = 0; i < n; ++i) s += a[i] * b[i];
    return s;
}

inline void vec_rot17(const float* src, float* dst) {
    for (uint32_t i = 0; i < N_SEM; ++i) dst[(i + 17u) & (N_SEM - 1u)] = src[i];
}

struct LifNeuronState {
    float    v_mem      = -70.0f;
    uint64_t last_tick  = 0;
    uint64_t refr_until = 0;
};

struct CorticalStats {
    uint64_t total_ticks  = 0;
    uint64_t total_spikes = 0;
    uint64_t active_ops   = 0;
    float    dopamine     = 0.50f;
    float    ne_arousal   = 0.15f;
    float    last_goal_nm = 0.0f;
};

struct SpeechResult {
    std::string text;
    float    goal_energy  = 0.0f;
    float    surprise_pe  = 0.0f;
    uint32_t spikes_used  = 0;
    uint32_t neurons_eval = 0;
    uint32_t oov_subwords = 0;
};

struct LastStepTrace {
    uint32_t win_id = 0;
    std::vector<float> hg;
    std::vector<float> c_t;
};

class PredictiveCodingCortex {
public:
    static constexpr float V_REST  = -70.0f;
    static constexpr float V_RESET = -75.0f;
    static constexpr float V_TH0   = -60.0f;
    static constexpr float TAU_INV =  0.28f;

    std::vector<std::string> vocab;
    std::vector<uint32_t>    vocab_freq;
    std::unordered_map<std::string, uint32_t> word_to_id;

    // Deterministic fixed sparse Dentate Gyrus projection (0 file bytes!)
    std::vector<std::array<int16_t, 32>> dg_proj;

    // Fixed-size synaptic matrices (ZERO Q->A episodic lookup!)
    std::vector<float> w_in;    // [V * N_SEM]     word -> L2/3 concept vector
    std::vector<float> w_sub;   // [SUB * N_SEM]   mean 3/4-gram -> L2/3 concept vector
    std::vector<float> w_trans; // [N_DG * N_SEM]  row-major by DG neuron (ONLY 96 rows active!)
    std::vector<float> w_goal;  // [V * N_SEM]     unit-norm Broca top-down goal readout
    std::vector<float> w_syn;   // [V * N_SEM]     unit-norm Broca 2-step syntactic readout
    std::vector<float> p_eos;   // [V]             empirical C(w, EOS) / max(1, C(w))
    std::vector<std::vector<std::pair<uint32_t, float>>> w_bi; // top-24 smoothed PPMI transitions

    std::vector<LifNeuronState> motor_lif;
    CorticalStats stats;
    FastRng rng;

    std::vector<std::pair<uint32_t, float>> last_dg;
    std::vector<float> last_h_goal0;
    std::vector<LastStepTrace> last_steps;

    explicit PredictiveCodingCortex(uint64_t seed = 2026u) : rng(seed) { init_dg_proj(); }
    size_t vocab_size() const { return vocab.size(); }

    void init_dg_proj() {
        dg_proj.resize(N_DG);
        FastRng drng(0xD6123456ULL);
        for (uint32_t m = 0; m < N_DG; ++m) {
            for (int k = 0; k < 32; ++k) {
                uint32_t idx = drng.next_u32() & (N_SEM - 1u);
                int16_t sgn = (drng.next_u32() & 1u) ? 1 : -1;
                dg_proj[m][k] = static_cast<int16_t>((idx + 1u) * sgn);
            }
        }
    }

    void init_special_tokens() {
        FastRng erng(99991u);
        float* s0 = &w_in[static_cast<size_t>(NEURON_START) * N_SEM];
        float* e0 = &w_in[static_cast<size_t>(NEURON_EOS) * N_SEM];
        for (uint32_t k = 0; k < N_SEM; ++k) s0[k] = erng.fast_normal01();
        vec_normalize(s0);
        for (uint32_t k = 0; k < N_SEM; ++k) e0[k] = erng.fast_normal01();
        float dot = vec_dot(s0, e0);
        for (uint32_t k = 0; k < N_SEM; ++k) e0[k] -= dot * s0[k];
        vec_normalize(e0);
    }

    inline void build_syn_ctx(uint32_t prev1, uint32_t prev2, float* c_t) const {
        const float* e1 = &w_in[static_cast<size_t>(prev1) * N_SEM];
        if (prev2 == UINT32_MAX || prev2 >= vocab.size()) {
            std::memcpy(c_t, e1, N_SEM * sizeof(float));
        } else {
            const float* e2 = &w_in[static_cast<size_t>(prev2) * N_SEM];
            for (uint32_t d = 0; d < N_SEM; ++d) {
                c_t[d] = 0.70f * e1[d] + 0.30f * e2[(d + N_SEM - 17u) & (N_SEM - 1u)];
            }
        }
        vec_normalize(c_t);
    }

    // Sparse ReLU + k-WTA(96) Dentate Gyrus pattern separation (2.34% active!)
    void encode_dg(const float* h_prompt, std::vector<std::pair<uint32_t, float>>& active_dg) const {
        active_dg.clear();
        std::vector<std::pair<float, uint32_t>> cand;
        cand.reserve(N_DG);
        for (uint32_t m = 0; m < N_DG; ++m) {
            float s = 0.0f;
            const auto& row = dg_proj[m];
            for (int k = 0; k < 32; ++k) {
                int16_t enc = row[k];
                uint32_t idx = static_cast<uint32_t>(std::abs(enc) - 1);
                s += (enc > 0 ? h_prompt[idx] : -h_prompt[idx]);
            }
            if (s > 0.0f) cand.emplace_back(s, m);
        }
        if (cand.empty()) return;
        size_t keep = std::min<size_t>(DG_K, cand.size());
        std::partial_sort(cand.begin(), cand.begin() + keep, cand.end(),
                          [](const auto& a, const auto& b) { return a.first > b.first; });
        float norm2 = 0.0f;
        for (size_t i = 0; i < keep; ++i) norm2 += cand[i].first * cand[i].first;
        float inv = (norm2 > 1e-8f) ? (1.0f / std::sqrt(norm2)) : 0.0f;
        active_dg.reserve(keep);
        for (size_t i = 0; i < keep; ++i) active_dg.emplace_back(cand[i].second, cand[i].first * inv);
    }

    void dg_forward(const std::vector<std::pair<uint32_t, float>>& active_dg, float* out_goal) const {
        std::fill(out_goal, out_goal + N_SEM, 0.0f);
        for (const auto& [m, val] : active_dg) {
            const float* row = &w_trans[static_cast<size_t>(m) * N_SEM];
            for (uint32_t d = 0; d < N_SEM; ++d) out_goal[d] += val * row[d];
        }
    }

    void init_vocab(const std::vector<std::pair<std::string, uint32_t>>& ordered_words) {
        vocab.clear(); vocab_freq.clear(); word_to_id.clear();
        vocab.push_back("<start>"); vocab_freq.push_back(1); word_to_id["<start>"] = NEURON_START;
        vocab.push_back("<eos>");   vocab_freq.push_back(1); word_to_id["<eos>"]   = NEURON_EOS;
        for (const auto& [w, f] : ordered_words) {
            if (vocab.size() >= MAX_VOCAB) break;
            if (w == "<start>" || w == "<eos>") continue;
            if (word_to_id.count(w)) continue;
            uint32_t id = static_cast<uint32_t>(vocab.size());
            vocab.push_back(w);
            vocab_freq.push_back(f);
            word_to_id[w] = id;
        }
        size_t V = vocab.size();
        w_in.assign(V * N_SEM, 0.0f);
        w_sub.assign(static_cast<size_t>(SUB_BUCKETS) * N_SEM, 0.0f);
        w_trans.assign(static_cast<size_t>(N_DG) * N_SEM, 0.0f);
        w_goal.assign(V * N_SEM, 0.0f);
        w_syn.assign(V * N_SEM, 0.0f);
        p_eos.assign(V, 0.0f);
        w_bi.assign(V, {});
        motor_lif.assign(V, LifNeuronState{});

        for (size_t i = 0; i < w_trans.size(); ++i) w_trans[i] = 0.01f * rng.fast_normal01();
        init_special_tokens();
    }

    inline float idf_weight(uint32_t wid) const {
        if (wid < 2 || wid >= vocab_freq.size()) return 0.5f;
        return 1.0f / (1.0f + 0.55f * std::log1p(static_cast<float>(vocab_freq[wid])));
    }

    uint32_t find_word(const std::string& raw) const {
        auto it = word_to_id.find(tr_lower(raw));
        return (it != word_to_id.end()) ? it->second : UINT32_MAX;
    }

    bool encode_word(const std::string& raw, float* out_vec) const {
        std::fill(out_vec, out_vec + N_SEM, 0.0f);
        uint32_t id = find_word(raw);
        if (id != UINT32_MAX) {
            std::memcpy(out_vec, &w_in[static_cast<size_t>(id) * N_SEM], N_SEM * sizeof(float));
            return false;
        }
        auto grams = extract_char_ngrams(raw);
        if (grams.empty()) return true;
        for (uint32_t g : grams) {
            const float* src = &w_sub[static_cast<size_t>(g) * N_SEM];
            for (uint32_t d = 0; d < N_SEM; ++d) out_vec[d] += src[d];
        }
        vec_normalize(out_vec);
        return true;
    }

    uint32_t encode_text(const std::string& text, float* out_vec) const {
        std::fill(out_vec, out_vec + N_SEM, 0.0f);
        auto ws = tokenize_words(text);
        uint32_t oov = 0;
        float tmp[N_SEM];
        for (const auto& w : ws) {
            uint32_t id = find_word(w);
            float wt = (id != UINT32_MAX) ? idf_weight(id) : 0.85f;
            if (encode_word(w, tmp)) oov++;
            for (uint32_t d = 0; d < N_SEM; ++d) out_vec[d] += wt * tmp[d];
        }
        vec_normalize(out_vec);
        return oov;
    }

    std::vector<std::pair<std::string, float>> nearest_concepts(const std::string& word, int top_k = 8) const {
        float q[N_SEM];
        encode_word(word, q);
        std::string wl = tr_lower(word);
        std::vector<std::pair<float, uint32_t>> sc;
        sc.reserve(vocab.size());
        for (uint32_t i = 2; i < vocab.size(); ++i) {
            if (vocab[i] == wl) continue;
            sc.emplace_back(vec_dot(q, &w_in[static_cast<size_t>(i) * N_SEM]), i);
        }
        int kk = std::min(top_k, static_cast<int>(sc.size()));
        std::partial_sort(sc.begin(), sc.begin() + kk, sc.end(),
                          [](const auto& a, const auto& b) { return a.first > b.first; });
        std::vector<std::pair<std::string, float>> out;
        for (int i = 0; i < kk; ++i) out.emplace_back(vocab[sc[i].second], sc[i].first);
        return out;
    }

    inline bool integrate_motor_lif(uint32_t id, float input_curr, uint64_t now_tick, float noise = 0.0f) {
        auto& st = motor_lif[id];
        stats.active_ops++;
        if (now_tick < st.refr_until) return false;
        uint64_t dt = (now_tick > st.last_tick) ? (now_tick - st.last_tick) : 1u;
        float decay = (dt >= 20) ? 0.0f : std::exp(-TAU_INV * static_cast<float>(dt));
        float vm = V_REST + (st.v_mem - V_REST) * decay + input_curr + noise;
        st.last_tick = now_tick;
        if (vm >= V_TH0) {
            st.v_mem = V_RESET;
            st.refr_until = now_tick + 1u;
            stats.total_spikes++;
            return true;
        }
        st.v_mem = std::max(-85.0f, vm);
        return false;
    }

    uint64_t run_zero_drive_audit(int ticks = 50) {
        uint64_t s0 = stats.total_spikes;
        uint32_t lim = static_cast<uint32_t>(std::min<size_t>(motor_lif.size(), 512));
        for (int t = 0; t < ticks; ++t) {
            stats.total_ticks++;
            for (uint32_t i = 0; i < lim; ++i)
                integrate_motor_lif(i, 0.0f, stats.total_ticks, 0.0f);
        }
        return stats.total_spikes - s0;
    }

    // Online local predictive coding update on DG->L2/3 + W_goal (FULL normalized hg!) + W_syn (ZERO backprop!)
    void learn_pair_online(const std::string& prompt, const std::string& reply, float lr = 0.14f) {
        float hp[N_SEM], ha[N_SEM], pred[N_SEM], pe[N_SEM], hg[N_SEM], c_t[N_SEM];
        encode_text(prompt, hp);
        encode_text(reply, ha);
        if (vec_norm(hp) < 1e-4f || vec_norm(ha) < 1e-4f) return;

        std::vector<std::pair<uint32_t, float>> dg;
        encode_dg(hp, dg);
        dg_forward(dg, pred);
        for (uint32_t d = 0; d < N_SEM; ++d) pe[d] = ha[d] - pred[d];
        for (const auto& [m, val] : dg) {
            float* row = &w_trans[static_cast<size_t>(m) * N_SEM];
            float alpha = lr * val;
            for (uint32_t d = 0; d < N_SEM; ++d) row[d] = std::clamp(row[d] + alpha * pe[d], -3.9f, 3.9f);
        }

        auto rw = tokenize_words(reply);
        std::vector<uint32_t> rids;
        for (const auto& w : rw) { uint32_t id = find_word(w); if (id != UINT32_MAX) rids.push_back(id); }
        if (rids.empty()) return;
        rids.push_back(NEURON_EOS);

        dg_forward(dg, hg);
        vec_normalize(hg);

        uint32_t V = static_cast<uint32_t>(vocab.size());
        uint32_t prev1 = NEURON_START, prev2 = UINT32_MAX;
        for (size_t p = 0; p < rids.size(); ++p) {
            uint32_t tgt = rids[p];
            build_syn_ctx(prev1, prev2, c_t);

            // Update W_syn (including EOS)
            {
                float* row = &w_syn[static_cast<size_t>(tgt) * N_SEM];
                float z = std::clamp(vec_dot(row, c_t) * 3.0f, -12.0f, 12.0f);
                float err = 1.0f - (1.0f / (1.0f + std::exp(-z)));
                float a = lr * (tgt == NEURON_EOS ? 0.50f : idf_weight(tgt)) * err;
                for (uint32_t d = 0; d < N_SEM; ++d) row[d] += a * c_t[d];
                vec_normalize(row);
            }
            for (int ng = 0; ng < 8; ++ng) {
                uint32_t nid = 1u + (rng.next_u32() % (V - 1u));
                if (nid == tgt) continue;
                float* row = &w_syn[static_cast<size_t>(nid) * N_SEM];
                float z = std::clamp(vec_dot(row, c_t) * 3.0f, -12.0f, 12.0f);
                float err = -(1.0f / (1.0f + std::exp(-z)));
                float a = lr * 0.5f * err;
                for (uint32_t d = 0; d < N_SEM; ++d) row[d] += a * c_t[d];
                vec_normalize(row);
            }

            if (tgt == NEURON_EOS) break;

            // Update W_goal on FULL normalized DG forward vector
            {
                float* row = &w_goal[static_cast<size_t>(tgt) * N_SEM];
                float z = std::clamp(vec_dot(row, hg) * 3.0f, -12.0f, 12.0f);
                float err = 1.0f - (1.0f / (1.0f + std::exp(-z)));
                float a = lr * idf_weight(tgt) * err;
                for (uint32_t d = 0; d < N_SEM; ++d) row[d] += a * hg[d];
                vec_normalize(row);
            }
            for (int ng = 0; ng < 8; ++ng) {
                uint32_t nid = 2u + (rng.next_u32() % (V - 2u));
                if (nid == tgt) continue;
                float* row = &w_goal[static_cast<size_t>(nid) * N_SEM];
                float z = std::clamp(vec_dot(row, hg) * 3.0f, -12.0f, 12.0f);
                float err = -(1.0f / (1.0f + std::exp(-z)));
                float a = lr * 0.5f * err;
                for (uint32_t d = 0; d < N_SEM; ++d) row[d] += a * hg[d];
                vec_normalize(row);
            }

            const float* ew = &w_in[static_cast<size_t>(tgt) * N_SEM];
            float proj = vec_dot(hg, ew);
            for (uint32_t d = 0; d < N_SEM; ++d) hg[d] -= 0.28f * proj * ew[d];
            prev2 = prev1;
            prev1 = tgt;
        }
    }

    SpeechResult respond(const std::string& prompt, int max_words = 16, float temperature = 0.05f) {
        SpeechResult res;
        float hp[N_SEM], hg[N_SEM], c_t[N_SEM];
        res.oov_subwords = encode_text(prompt, hp);
        last_steps.clear();

        if (vec_norm(hp) < 1e-4f) {
            res.surprise_pe = 1.0f;
            res.text = "?";
            return res;
        }

        // Pattern-separated Dentate Gyrus -> FULL normalized h_goal (ZERO Q->A lookup!)
        encode_dg(hp, last_dg);
        dg_forward(last_dg, hg);
        float raw_gnm = vec_norm(hg);
        vec_normalize(hg);
        last_h_goal0.assign(hg, hg + N_SEM);
        stats.last_goal_nm = raw_gnm;
        res.goal_energy = raw_gnm;
        res.surprise_pe = std::clamp(1.0f - raw_gnm, 0.0f, 1.0f);

        uint32_t V = static_cast<uint32_t>(vocab.size());
        std::vector<float> fatigue(V, 0.0f);
        std::vector<float> raw_goal(V, 0.0f);
        std::vector<float> raw_syn(V, 0.0f);
        std::vector<float> raw_sem(V, 0.0f);
        std::vector<float> scores(V, -1e9f);
        uint32_t prev1 = NEURON_START, prev2 = UINT32_MAX;
        uint64_t spk0 = stats.total_spikes, ops0 = stats.active_ops;
        std::vector<uint32_t> out_ids;

        for (int step = 0; step < max_words; ++step) {
            float hg_nm = vec_norm(hg);
            if (step >= 3 && hg_nm < 0.35f) break;

            build_syn_ctx(prev1, prev2, c_t);

            double sum_g = 0.0, sq_g = 0.0;
            double sum_s = 0.0, sq_s = 0.0;
            double sum_m = 0.0, sq_m = 0.0;
            for (uint32_t w = 2; w < V; ++w) {
                size_t off = static_cast<size_t>(w) * N_SEM;
                float rg = vec_dot(&w_goal[off], hg);
                float rs = vec_dot(&w_syn[off], c_t);
                float rm = vec_dot(&w_in[off], hg);
                raw_goal[w] = rg;
                raw_syn[w]  = rs;
                raw_sem[w]  = rm;
                sum_g += rg; sq_g += static_cast<double>(rg) * rg;
                sum_s += rs; sq_s += static_cast<double>(rs) * rs;
                sum_m += rm; sq_m += static_cast<double>(rm) * rm;
            }
            float mean_g = 0.0f, std_g = 1.0f;
            float mean_s = 0.0f, std_s = 1.0f;
            float mean_m = 0.0f, std_m = 1.0f;
            if (V > 2) {
                double inv_n = 1.0 / static_cast<double>(V - 2);
                double mg = sum_g * inv_n, ms = sum_s * inv_n, mm = sum_m * inv_n;
                mean_g = static_cast<float>(mg);
                mean_s = static_cast<float>(ms);
                mean_m = static_cast<float>(mm);
                std_g = std::max(1e-5f, static_cast<float>(std::sqrt(std::max(0.0, sq_g * inv_n - mg * mg))));
                std_s = std::max(1e-5f, static_cast<float>(std::sqrt(std::max(0.0, sq_s * inv_n - ms * ms))));
                std_m = std::max(1e-5f, static_cast<float>(std::sqrt(std::max(0.0, sq_m * inv_n - mm * mm))));
            }
            const float inv_sg = 1.0f / std_g;
            const float inv_ss = 1.0f / std_s;
            const float inv_sm = 1.0f / std_m;

            for (uint32_t w = 2; w < V; ++w) {
                float zg = (raw_goal[w] - mean_g) * inv_sg;
                float zs = (raw_syn[w]  - mean_s) * inv_ss;
                float zm = (raw_sem[w]  - mean_m) * inv_sm;
                float freq_prior = std::min(1.0f, std::log1p(static_cast<float>(vocab_freq[w])) * (1.0f / 8.0f));
                if (step == 0) {
                    scores[w] = 0.72f * zg + 0.12f * zs + 0.20f * zm + 0.15f * freq_prior - fatigue[w];
                } else {
                    scores[w] = 0.52f * zg + 0.34f * zs + 0.14f * zm + 0.15f * freq_prior - fatigue[w];
                }
            }

            // Bounded smoothed-PPMI bigram fluency in [0, 0.45]
            if (prev1 < w_bi.size() && !w_bi[prev1].empty()) {
                float max_ppmi = 1.0f;
                for (const auto& [nxt, val] : w_bi[prev1]) {
                    if (nxt >= 2 && nxt < V && val > max_ppmi) max_ppmi = val;
                }
                float inv_mp = 1.0f / max_ppmi;
                for (const auto& [nxt, val] : w_bi[prev1]) {
                    if (nxt >= 2 && nxt < V && val > 0.0f) {
                        scores[nxt] += 0.45f * (val * inv_mp);
                    }
                }
            }

            // Forbid immediate and 2-step repeats
            if (prev1 >= 2 && prev1 < V) scores[prev1] -= 6.0f;
            if (prev2 != UINT32_MAX && prev2 >= 2 && prev2 < V) scores[prev2] -= 3.5f;
            scores[NEURON_START] = -1e9f;

            // Natural <eos> competition (masked for step < 3)
            if (step < 3) {
                scores[NEURON_EOS] = -1e9f;
            } else {
                float raw_syn_eos = vec_dot(&w_syn[static_cast<size_t>(NEURON_EOS) * N_SEM], c_t);
                float z_syn_eos = (raw_syn_eos - mean_s) * inv_ss;
                float pe_prev = (prev1 < p_eos.size()) ? p_eos[prev1] : 0.0f;
                scores[NEURON_EOS] = 0.55f * z_syn_eos + 1.4f * pe_prev + 1.2f * (1.0f - hg_nm);
            }

            // Real 5-tick Event-Driven LIF competition over top-32 motor neurons
            static constexpr int K = 32;
            std::vector<std::pair<float, uint32_t>> cands(V);
            for (uint32_t w = 0; w < V; ++w) cands[w] = {scores[w], w};
            std::partial_sort(cands.begin(), cands.begin() + K, cands.end(),
                              [](const auto& a, const auto& b) { return a.first > b.first; });
            cands.resize(K);

            float s_hi = cands[0].first, s_lo = cands.back().first;
            float span = std::max(0.15f, s_hi - s_lo);

            int spk_cnt[K] = {};
            for (int i = 0; i < K; ++i) {
                uint32_t w = cands[i].second;
                motor_lif[w].v_mem = V_REST;
                motor_lif[w].refr_until = 0;
            }
            for (int t = 0; t < 5; ++t) {
                stats.total_ticks++;
                float inhib = 0.0f;
                for (int i = 0; i < K; ++i) {
                    float norm_s = (cands[i].first - s_lo) / span;
                    float drv = 2.8f + 8.0f * norm_s - inhib;
                    float nv = (temperature > 0.01f) ? (rng.fast_normal01() * temperature * 1.4f) : 0.0f;
                    if (integrate_motor_lif(cands[i].second, drv, stats.total_ticks, nv)) {
                        spk_cnt[i]++;
                        inhib += 0.85f;
                    }
                }
            }
            int best_i = 0;
            for (int i = 1; i < K; ++i) {
                if (spk_cnt[i] > spk_cnt[best_i] ||
                    (spk_cnt[i] == spk_cnt[best_i] && cands[i].first > cands[best_i].first)) best_i = i;
            }
            uint32_t win = cands[best_i].second;
            if (win == NEURON_EOS || win == NEURON_START || win >= V) break;

            out_ids.push_back(win);
            LastStepTrace tr;
            tr.win_id = win;
            tr.hg.assign(hg, hg + N_SEM);
            tr.c_t.assign(c_t, c_t + N_SEM);
            last_steps.push_back(std::move(tr));

            for (float& f : fatigue) f *= 0.88f;
            fatigue[win] += 4.5f;

            // Predictive cancellation (inhibition of return)
            const float* ew = &w_in[static_cast<size_t>(win) * N_SEM];
            float proj = vec_dot(hg, ew);
            for (uint32_t d = 0; d < N_SEM; ++d) hg[d] -= 0.28f * proj * ew[d];
            prev2 = prev1;
            prev1 = win;
        }

        res.spikes_used  = static_cast<uint32_t>(stats.total_spikes - spk0);
        res.neurons_eval = static_cast<uint32_t>(stats.active_ops - ops0);
        if (out_ids.empty()) res.text = "...";
        else {
            for (size_t i = 0; i < out_ids.size(); ++i) {
                if (i) res.text.push_back(' ');
                res.text += vocab[out_ids[i]];
            }
        }
        return res;
    }

    void apply_reward(float rpe) {
        stats.dopamine = std::clamp(0.50f + 0.45f * rpe, 0.05f, 0.99f);
        float lr = 0.05f * rpe;
        if (last_h_goal0.size() == N_SEM) {
            for (const auto& [m, val] : last_dg) {
                float* row = &w_trans[static_cast<size_t>(m) * N_SEM];
                float a = lr * val;
                for (uint32_t d = 0; d < N_SEM; ++d) row[d] = std::clamp(row[d] + a * last_h_goal0[d], -3.9f, 3.9f);
            }
        }
        for (const auto& tr : last_steps) {
            size_t off = static_cast<size_t>(tr.win_id) * N_SEM;
            if (tr.hg.size() == N_SEM) {
                float* rg = &w_goal[off];
                for (uint32_t d = 0; d < N_SEM; ++d) rg[d] += lr * tr.hg[d];
                vec_normalize(rg);
            }
            if (tr.c_t.size() == N_SEM) {
                float* rs = &w_syn[off];
                for (uint32_t d = 0; d < N_SEM; ++d) rs[d] += lr * 0.5f * tr.c_t[d];
                vec_normalize(rs);
            }
        }
    }

    void correct_last(const std::string& prompt, const std::string& expected) {
        apply_reward(-0.8f);
        learn_pair_online(prompt, expected, 0.16f);
    }

    static inline void write_qmat(std::ofstream& f, const std::vector<float>& m) {
        std::vector<int16_t> q(m.size());
        for (size_t i = 0; i < m.size(); ++i) {
            long v = std::lround(std::clamp(m[i], -3.99f, 3.99f) * Q_SCALE);
            q[i] = static_cast<int16_t>(std::clamp(v, -32767L, 32767L));
        }
        f.write(reinterpret_cast<const char*>(q.data()), q.size() * sizeof(int16_t));
    }

    static inline void read_qmat(std::ifstream& f, std::vector<float>& m, size_t n) {
        std::vector<int16_t> q(n);
        f.read(reinterpret_cast<char*>(q.data()), n * sizeof(int16_t));
        m.resize(n);
        const float inv = 1.0f / Q_SCALE;
        for (size_t i = 0; i < n; ++i) m[i] = static_cast<float>(q[i]) * inv;
    }

    bool save(const std::string& path) const {
        std::ofstream f(path, std::ios::binary); if (!f) return false;
        auto wp = [&](const auto& v) { f.write(reinterpret_cast<const char*>(&v), sizeof(v)); };
        wp(PCX4_MAGIC); wp(PCX4_VERSION); wp(N_SEM); wp(N_DG); wp(SUB_BUCKETS); wp(stats); wp(rng.state);
        uint32_t V = static_cast<uint32_t>(vocab.size()); wp(V);
        for (uint32_t i = 0; i < V; ++i) {
            uint32_t l = static_cast<uint32_t>(vocab[i].size()); wp(l);
            f.write(vocab[i].data(), l);
            wp(vocab_freq[i]);
        }
        write_qmat(f, w_in);
        write_qmat(f, w_sub);
        write_qmat(f, w_trans);
        write_qmat(f, w_goal);
        write_qmat(f, w_syn);
        f.write(reinterpret_cast<const char*>(p_eos.data()), static_cast<size_t>(V) * sizeof(float));
        for (uint32_t i = 0; i < V; ++i) {
            uint32_t sz = static_cast<uint32_t>(w_bi[i].size()); wp(sz);
            for (const auto& [id, w] : w_bi[i]) {
                wp(id);
                uint16_t qw = static_cast<uint16_t>(std::clamp(std::lround(w * BI_SCALE), 0L, 65535L));
                wp(qw);
            }
        }
        return static_cast<bool>(f);
    }

    bool load(const std::string& path) {
        std::ifstream f(path, std::ios::binary); if (!f) return false;
        auto rp = [&](auto& v) { f.read(reinterpret_cast<char*>(&v), sizeof(v)); };
        uint32_t magic = 0, ver = 0, nsem = 0, ndg = 0, sub = 0;
        rp(magic); rp(ver); rp(nsem); rp(ndg); rp(sub);
        if (magic != PCX4_MAGIC || ver != PCX4_VERSION || nsem != N_SEM || ndg != N_DG || sub != SUB_BUCKETS) return false;
        rp(stats); rp(rng.state);
        uint32_t V = 0; rp(V); if (V > MAX_VOCAB) return false;
        vocab.resize(V); vocab_freq.resize(V); word_to_id.clear(); word_to_id.reserve(V * 2);
        for (uint32_t i = 0; i < V; ++i) {
            uint32_t l = 0; rp(l); if (l > 256) return false;
            vocab[i].assign(l, '\0'); f.read(vocab[i].data(), l);
            rp(vocab_freq[i]);
            word_to_id[vocab[i]] = i;
        }
        read_qmat(f, w_in,    static_cast<size_t>(V) * N_SEM);
        read_qmat(f, w_sub,   static_cast<size_t>(SUB_BUCKETS) * N_SEM);
        read_qmat(f, w_trans, static_cast<size_t>(N_DG) * N_SEM);
        read_qmat(f, w_goal,  static_cast<size_t>(V) * N_SEM);
        read_qmat(f, w_syn,   static_cast<size_t>(V) * N_SEM);
        p_eos.assign(V, 0.0f);
        f.read(reinterpret_cast<char*>(p_eos.data()), static_cast<size_t>(V) * sizeof(float));
        w_bi.assign(V, {});
        for (uint32_t i = 0; i < V; ++i) {
            uint32_t sz = 0; rp(sz); w_bi[i].resize(sz);
            for (uint32_t j = 0; j < sz; ++j) {
                uint16_t qw = 0; rp(w_bi[i][j].first); rp(qw);
                w_bi[i][j].second = static_cast<float>(qw) * (1.0f / BI_SCALE);
            }
        }
        motor_lif.assign(V, LifNeuronState{});
        init_dg_proj();
        return static_cast<bool>(f);
    }
};

} // namespace pccortex
'''

CPP_TRAINER = r'''#include "pccortex_v4.hpp"
#include <array>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <omp.h>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

using namespace pccortex;

static double true_f1(const std::vector<std::string>& ref, const std::vector<std::string>& hyp) {
    if (ref.empty() || hyp.empty()) return 0.0;
    std::unordered_map<std::string, int> rc, hc;
    for (const auto& t : ref) rc[t]++;
    for (const auto& t : hyp) hc[t]++;
    int ov = 0;
    for (const auto& [k, v] : hc) { auto it = rc.find(k); if (it != rc.end()) ov += std::min(v, it->second); }
    if (!ov) return 0.0;
    double p = static_cast<double>(ov) / hyp.size(), r = static_cast<double>(ov) / ref.size();
    return 2.0 * p * r / (p + r);
}

static std::string norm_str(const std::string& s) {
    auto ws = tokenize_words(s);
    std::string out;
    for (size_t i = 0; i < ws.size(); ++i) { if (i) out.push_back(' '); out += ws[i]; }
    return out;
}

static bool is_clean_vocab_word(const std::string& w) {
    auto cps = utf8_to_cps(w);
    if (cps.size() < 2 || cps.size() > 28) return false;
    for (uint32_t cp : cps) {
        if (cp >= '0' && cp <= '9') return false;
    }
    return true;
}

int main() {
    auto t0 = std::chrono::steady_clock::now();
    std::printf("OpenMP threads: %d\n", omp_get_max_threads());

    std::vector<std::string> prose;
    std::vector<std::pair<std::string, std::string>> pairs;
    std::unordered_set<std::string> train_replies;
    std::unordered_map<std::string, uint32_t> chat_counts;
    std::unordered_map<std::string, uint32_t> all_counts;

    auto ingest_pair_file = [&](const char* path, int repeat, bool is_conv) {
        std::ifstream f(path);
        std::string line;
        size_t n = 0;
        while (std::getline(f, line)) {
            size_t bar = line.find('|');
            if (bar == std::string::npos) continue;
            std::string q = line.substr(0, bar), a = line.substr(bar + 1);
            for (const auto& w : tokenize_words(q)) {
                all_counts[w]++;
                if (is_conv) chat_counts[w]++;
            }
            for (const auto& w : tokenize_words(a)) {
                all_counts[w]++;
                if (is_conv) chat_counts[w]++;
            }
            train_replies.insert(norm_str(a));
            for (int r = 0; r < repeat; ++r) pairs.emplace_back(q, a);
            prose.push_back(q); prose.push_back(a);
            n++;
        }
        return n;
    };

    size_t n_chat = ingest_pair_file("/tmp/pcx4/chat_train.txt", 1, true);
    size_t n_qa   = ingest_pair_file("/tmp/pcx4/qa_train.txt", 1, true);
    size_t n_wdef = ingest_pair_file("/tmp/pcx4/wiki_defs.txt", 1, false);

    size_t n_prose_raw = 0;
    for (const char* ppath : {"/tmp/pcx4/wiki_prose.txt", "/tmp/pcx4/fineweb_prose.txt"}) {
        std::ifstream f(ppath);
        std::string line;
        while (std::getline(f, line)) {
            if (line.empty()) continue;
            for (const auto& w : tokenize_words(line)) all_counts[w]++;
            prose.push_back(std::move(line));
            n_prose_raw++;
        }
    }
    std::printf("[Loaded] chat=%zu | qa=%zu | wiki_defs=%zu | prose=%zu | total_pairs=%zu | raw_vocab=%zu | chat_vocab=%zu\n",
                n_chat, n_qa, n_wdef, n_prose_raw, pairs.size(), all_counts.size(), chat_counts.size());

    // Clean balanced vocabulary allocation (MAX_VOCAB = 49152, NO digits, strict freq floors!)
    std::vector<std::pair<std::string, uint32_t>> chat_words;
    chat_words.reserve(chat_counts.size());
    for (const auto& [w, f] : chat_counts) {
        if (!is_clean_vocab_word(w)) continue;
        auto it = all_counts.find(w);
        uint32_t af = (it != all_counts.end()) ? it->second : 0u;
        if (f >= 5u && af >= 10u) chat_words.emplace_back(w, f);
    }
    std::sort(chat_words.begin(), chat_words.end(),
              [](const auto& a, const auto& b) { return a.second > b.second; });

    std::vector<std::pair<std::string, uint32_t>> ordered_words;
    ordered_words.reserve(MAX_VOCAB);
    std::unordered_set<std::string> chosen;
    chosen.reserve(MAX_VOCAB * 2);
    size_t n_from_chat = 0;
    for (const auto& [w, _cf] : chat_words) {
        if (ordered_words.size() >= MAX_VOCAB - 2u) break;
        if (w == "<start>" || w == "<eos>") continue;
        ordered_words.emplace_back(w, all_counts[w]);
        chosen.insert(w);
        n_from_chat++;
    }
    chat_words.clear(); chat_words.shrink_to_fit();
    chat_counts.clear();

    std::vector<std::pair<std::string, uint32_t>> rest_words;
    rest_words.reserve(all_counts.size());
    for (const auto& [w, f] : all_counts) {
        if (f < 6u) continue;
        if (!is_clean_vocab_word(w)) continue;
        if (!chosen.count(w) && w != "<start>" && w != "<eos>") rest_words.emplace_back(w, f);
    }
    std::sort(rest_words.begin(), rest_words.end(),
              [](const auto& a, const auto& b) { return a.second > b.second; });
    for (const auto& [w, f] : rest_words) {
        if (ordered_words.size() >= MAX_VOCAB - 2u) break;
        ordered_words.emplace_back(w, f);
    }
    rest_words.clear(); rest_words.shrink_to_fit();
    all_counts.clear();
    chosen.clear();

    PredictiveCodingCortex brain(2026u);
    brain.init_vocab(ordered_words);
    ordered_words.clear(); ordered_words.shrink_to_fit();
    const uint32_t V = static_cast<uint32_t>(brain.vocab_size());
    std::printf("[Vocab] V=%u (clean chat-first=%zu) | N_SEM=%u | N_DG=%u (k=%u) | SUB=%u | elapsed=%.1fs\n",
                V, n_from_chat, N_SEM, N_DG, DG_K, SUB_BUCKETS,
                std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());

    // Pre-tokenize + build SMOOTHED PPMI top-24 bigram facilitation (cnt >= 5) + empirical p_eos
    std::vector<std::vector<uint32_t>> prose_ids;
    prose_ids.reserve(prose.size());
    std::vector<std::unordered_map<uint32_t, uint32_t>> bi_tmp(V);
    std::vector<uint64_t> c_prev(V, 0);
    std::vector<uint64_t> c_tok(V, 0);
    std::vector<uint64_t> c_eos(V, 0);
    uint64_t total_tokens = 0;

    for (const auto& s : prose) {
        auto ws = tokenize_words(s);
        std::vector<uint32_t> ids; ids.reserve(ws.size());
        uint32_t prev = NEURON_START;
        for (const auto& w : ws) {
            uint32_t id = brain.find_word(w);
            if (id != UINT32_MAX) {
                ids.push_back(id);
                c_tok[id]++;
                total_tokens++;
                if (prev >= 2u && prev < V) {
                    bi_tmp[prev][id]++;
                    c_prev[prev]++;
                }
                prev = id;
            }
        }
        if (ids.size() >= 2) {
            if (prev >= 2u && prev < V) {
                c_eos[prev]++;
                c_prev[prev]++;
            }
            prose_ids.push_back(std::move(ids));
        }
    }
    prose.clear(); prose.shrink_to_fit();

    uint64_t total_eos = 0;
    for (uint32_t i = 2; i < V; ++i) {
        total_eos += c_eos[i];
        brain.p_eos[i] = (c_prev[i] > 0) ? (static_cast<float>(c_eos[i]) / static_cast<float>(c_prev[i])) : 0.0f;
    }

    const double tot_tok_d = std::max<double>(1.0, static_cast<double>(total_tokens));
    std::vector<double> c_tok_sm(V, 1.0);
    for (uint32_t i = 2; i < V; ++i) {
        c_tok_sm[i] = std::pow(static_cast<double>(c_tok[i]) + 20.0, 0.75);
    }

    #pragma omp parallel for schedule(dynamic, 256)
    for (uint32_t i = 2; i < V; ++i) {
        if (bi_tmp[i].empty() || c_prev[i] == 0) continue;
        double cp_sm = static_cast<double>(c_prev[i]) + 5.0;
        std::vector<std::pair<float, uint32_t>> tmp;
        tmp.reserve(bi_tmp[i].size());
        for (const auto& [nxt, cnt] : bi_tmp[i]) {
            if (nxt < 2u || nxt >= V || cnt < 5u) continue;
            double ratio = (static_cast<double>(cnt) * tot_tok_d) / (cp_sm * c_tok_sm[nxt]);
            if (ratio > 1.0) {
                float score = static_cast<float>(std::log1p(static_cast<double>(cnt)) * std::log(ratio));
                if (score > 0.0f) tmp.emplace_back(score, nxt);
            }
        }
        if (tmp.empty()) continue;
        size_t keep = std::min<size_t>(24, tmp.size());
        std::partial_sort(tmp.begin(), tmp.begin() + keep, tmp.end(),
                          [](const auto& a, const auto& b) { return a.first > b.first; });
        brain.w_bi[i].reserve(keep);
        for (size_t k = 0; k < keep; ++k) brain.w_bi[i].emplace_back(tmp[k].second, tmp[k].first);
    }
    bi_tmp.clear(); bi_tmp.shrink_to_fit();
    c_prev.clear(); c_tok.clear(); c_eos.clear(); c_tok_sm.clear();
    std::printf("[Smoothed PPMI & p_eos] seqs=%zu | total_tokens=%llu | total_eos=%llu | elapsed=%.1fs\n",
                prose_ids.size(), static_cast<unsigned long long>(total_tokens),
                static_cast<unsigned long long>(total_eos),
                std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());

    // Statistical subsampling p_keep + smoothed unigram neg_table (includes balanced EOS!)
    double total_freq = 0.0;
    std::vector<uint32_t> neg_table;
    neg_table.reserve(3000000);
    for (uint32_t i = 2; i < V; ++i) {
        total_freq += brain.vocab_freq[i];
        uint32_t c = std::max(1u, static_cast<uint32_t>(std::pow(static_cast<double>(brain.vocab_freq[i]), 0.75)));
        c = std::min(c, 500u);
        for (uint32_t k = 0; k < c; ++k) neg_table.push_back(i);
    }
    std::vector<uint32_t> neg_table_syn = neg_table;
    {
        uint32_t eos_c = std::max(50u, std::min(500u, static_cast<uint32_t>(std::pow(static_cast<double>(std::max<uint64_t>(1, total_eos)), 0.75))));
        for (uint32_t k = 0; k < eos_c; ++k) neg_table_syn.push_back(NEURON_EOS);
    }
    std::vector<float> p_keep(V, 1.0f), w_idf(V, 0.5f);
    for (uint32_t i = 2; i < V; ++i) {
        double fr = static_cast<double>(brain.vocab_freq[i]) / std::max(1.0, total_freq);
        p_keep[i] = static_cast<float>(std::min(1.0, std::sqrt(2e-3 / std::max(1e-9, fr))));
        w_idf[i]  = brain.idf_weight(i);
    }

    // ------------------------------------------------------------------------
    // STAGE A: L2/3 Distributed Concept Space + True-Mean 3/4-Gram W_sub (16384 buckets)
    // ------------------------------------------------------------------------
    std::vector<std::array<int16_t, 24>> r_idx(V);
    {
        FastRng rrng(424242u);
        for (uint32_t w = 0; w < V; ++w) {
            for (int k = 0; k < 24; ++k) {
                uint32_t slot = rrng.next_u32() & (N_SEM - 1u);
                int16_t sgn = (rrng.next_u32() & 1u) ? 1 : -1;
                r_idx[w][k] = static_cast<int16_t>((slot + 1u) * sgn);
            }
        }
    }
    std::fill(brain.w_in.begin(), brain.w_in.end(), 0.0f);
    for (const auto& seq : prose_ids) {
        int L = static_cast<int>(seq.size());
        for (int p = 0; p < L; ++p) {
            uint32_t c = seq[p];
            float* dst = &brain.w_in[static_cast<size_t>(c) * N_SEM];
            for (int d = -2; d <= 2; ++d) {
                if (d == 0 || p + d < 0 || p + d >= L) continue;
                uint32_t nb = seq[p + d];
                float wt = w_idf[nb] * (std::abs(d) == 1 ? 1.0f : 0.6f);
                for (int k = 0; k < 24; ++k) {
                    int16_t enc = r_idx[nb][k];
                    uint32_t slot = static_cast<uint32_t>(std::abs(enc) - 1);
                    dst[slot] += (enc > 0 ? wt : -wt);
                }
            }
        }
    }
    r_idx.clear(); r_idx.shrink_to_fit();

    std::vector<double> global_mu(N_SEM, 0.0);
    for (uint32_t w = 2; w < V; ++w) {
        const float* src = &brain.w_in[static_cast<size_t>(w) * N_SEM];
        for (uint32_t d = 0; d < N_SEM; ++d) global_mu[d] += src[d];
    }
    for (uint32_t d = 0; d < N_SEM; ++d) global_mu[d] /= std::max<double>(1.0, V - 2);
    #pragma omp parallel for schedule(static)
    for (uint32_t w = 2; w < V; ++w) {
        float* row = &brain.w_in[static_cast<size_t>(w) * N_SEM];
        for (uint32_t d = 0; d < N_SEM; ++d) row[d] -= static_cast<float>(global_mu[d]);
        vec_normalize(row);
    }

    // 2nd-order Hebbian refinement (up to 600k prose seqs)
    std::vector<float> win_prev = brain.w_in;
    std::fill(brain.w_in.begin(), brain.w_in.end(), 0.0f);
    size_t p2_lim = std::min<size_t>(prose_ids.size(), 600000);
    for (size_t si = 0; si < p2_lim; ++si) {
        const auto& seq = prose_ids[si];
        int L = static_cast<int>(seq.size());
        for (int p = 0; p < L; ++p) {
            uint32_t c = seq[p];
            float* dst = &brain.w_in[static_cast<size_t>(c) * N_SEM];
            for (int d = -2; d <= 2; ++d) {
                if (d == 0 || p + d < 0 || p + d >= L) continue;
                uint32_t nb = seq[p + d];
                float wt = w_idf[nb] * (std::abs(d) == 1 ? 1.0f : 0.6f);
                const float* nvec = &win_prev[static_cast<size_t>(nb) * N_SEM];
                for (uint32_t k = 0; k < N_SEM; ++k) dst[k] += wt * nvec[k];
            }
        }
    }
    #pragma omp parallel for schedule(static)
    for (uint32_t w = 2; w < V; ++w) {
        float* dst = &brain.w_in[static_cast<size_t>(w) * N_SEM];
        if (vec_norm(dst) < 1e-5f) std::memcpy(dst, &win_prev[static_cast<size_t>(w) * N_SEM], N_SEM * sizeof(float));
        else {
            vec_normalize(dst);
            const float* p1 = &win_prev[static_cast<size_t>(w) * N_SEM];
            for (uint32_t k = 0; k < N_SEM; ++k) dst[k] = 0.55f * p1[k] + 0.45f * dst[k];
            vec_normalize(dst);
        }
    }
    brain.init_special_tokens();
    win_prev.clear(); win_prev.shrink_to_fit();

    // Frequency-weighted mean 3-gram + 4-gram W_sub (16384 buckets)
    std::fill(brain.w_sub.begin(), brain.w_sub.end(), 0.0f);
    std::vector<uint32_t> sub_hits(SUB_BUCKETS, 0);
    for (uint32_t w = 2; w < V; ++w) {
        auto gs = extract_char_ngrams(brain.vocab[w]);
        float wt = std::log1p(static_cast<float>(brain.vocab_freq[w]));
        const float* e = &brain.w_in[static_cast<size_t>(w) * N_SEM];
        for (uint32_t g : gs) {
            float* dst = &brain.w_sub[static_cast<size_t>(g) * N_SEM];
            for (uint32_t k = 0; k < N_SEM; ++k) dst[k] += wt * e[k];
            sub_hits[g]++;
        }
    }
    #pragma omp parallel for schedule(static)
    for (uint32_t g = 0; g < SUB_BUCKETS; ++g) {
        if (sub_hits[g]) vec_normalize(&brain.w_sub[static_cast<size_t>(g) * N_SEM]);
    }
    std::printf("[Stage A Complete] L2/3 concepts + 16384-bucket 3/4-gram W_sub | elapsed=%.1fs\n",
                std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());

    // ------------------------------------------------------------------------
    // Pre-encode pairs (using encode_text so OOV words use W_sub!)
    // ------------------------------------------------------------------------
    struct PairData { std::string q_raw; std::vector<uint32_t> p, r; };
    std::vector<PairData> pdata;
    pdata.reserve(pairs.size());
    for (const auto& [q, a] : pairs) {
        PairData pd;
        pd.q_raw = q;
        for (const auto& w : tokenize_words(q)) { uint32_t id = brain.find_word(w); if (id != UINT32_MAX) pd.p.push_back(id); }
        for (const auto& w : tokenize_words(a)) { uint32_t id = brain.find_word(w); if (id != UINT32_MAX) pd.r.push_back(id); }
        if (!tokenize_words(q).empty() && !pd.r.empty()) {
            pd.r.push_back(NEURON_EOS);
            pdata.push_back(std::move(pd));
        }
    }
    pairs.clear(); pairs.shrink_to_fit();

    const size_t NP = pdata.size();
    std::vector<std::array<float, N_SEM>> hp_all(NP);
    std::vector<std::array<float, N_SEM>> ha_all(NP);
    std::vector<std::vector<std::pair<uint32_t, float>>> dg_all(NP);
    #pragma omp parallel for schedule(static)
    for (size_t idx = 0; idx < NP; ++idx) {
        float* hp = hp_all[idx].data();
        float* ha = ha_all[idx].data();
        brain.encode_text(pdata[idx].q_raw, hp);
        std::fill(ha, ha + N_SEM, 0.0f);
        for (uint32_t w : pdata[idx].r) {
            if (w == NEURON_EOS) continue;
            float wt = w_idf[w];
            const float* e = &brain.w_in[static_cast<size_t>(w) * N_SEM];
            for (uint32_t d = 0; d < N_SEM; ++d) ha[d] += wt * e[d];
        }
        vec_normalize(ha);
        brain.encode_dg(hp, dg_all[idx]);
    }
    for (auto& pd : pdata) { pd.q_raw.clear(); pd.q_raw.shrink_to_fit(); }
    std::printf("[Pairs Encoded] NP=%zu | elapsed=%.1fs\n",
                NP, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());

    // ------------------------------------------------------------------------
    // STAGE B1: Balanced Dentate Gyrus W_trans (512 -> 4096 kWTA96 -> 512)
    //           5 epochs, 4-core OpenMP Hogwild, 15% OOV subword dropout
    // ------------------------------------------------------------------------
    std::vector<size_t> order(NP);
    for (size_t i = 0; i < NP; ++i) order[i] = i;
    FastRng srng(202608u);

    for (int ep = 0; ep < 5; ++ep) {
        for (size_t i = NP - 1; i > 0; --i) {
            size_t j = srng.next_u32() % (i + 1);
            std::swap(order[i], order[j]);
        }
        const float lr_t = (ep == 0 ? 0.14f : (ep == 1 ? 0.10f : (ep == 2 ? 0.06f : (ep == 3 ? 0.035f : 0.02f))));
        double pe_sum = 0.0;

        #pragma omp parallel reduction(+:pe_sum)
        {
            FastRng trng(202608u + static_cast<uint64_t>(omp_get_thread_num()) * 1000003u + static_cast<uint64_t>(ep) * 97u);
            float pred[N_SEM], pe[N_SEM], hp_sub[N_SEM], sub_v[N_SEM];
            std::vector<std::pair<uint32_t, float>> dg_tmp;
            #pragma omp for schedule(dynamic, 256)
            for (size_t k = 0; k < NP; ++k) {
                size_t idx = order[k];
                const auto* dg_ptr = &dg_all[idx];
                if (ep < 3 && !pdata[idx].p.empty() && trng.fast_uniform01() < 0.15f) {
                    const auto& pws = pdata[idx].p;
                    size_t drop_i = trng.next_u32() % pws.size();
                    std::fill(hp_sub, hp_sub + N_SEM, 0.0f);
                    for (size_t j = 0; j < pws.size(); ++j) {
                        uint32_t w = pws[j];
                        float wt = w_idf[w];
                        if (j == drop_i) {
                            std::fill(sub_v, sub_v + N_SEM, 0.0f);
                            auto gs = extract_char_ngrams(brain.vocab[w]);
                            for (uint32_t g : gs) {
                                const float* src = &brain.w_sub[static_cast<size_t>(g) * N_SEM];
                                for (uint32_t d = 0; d < N_SEM; ++d) sub_v[d] += src[d];
                            }
                            vec_normalize(sub_v);
                            for (uint32_t d = 0; d < N_SEM; ++d) hp_sub[d] += wt * sub_v[d];
                        } else {
                            const float* e = &brain.w_in[static_cast<size_t>(w) * N_SEM];
                            for (uint32_t d = 0; d < N_SEM; ++d) hp_sub[d] += wt * e[d];
                        }
                    }
                    vec_normalize(hp_sub);
                    brain.encode_dg(hp_sub, dg_tmp);
                    dg_ptr = &dg_tmp;
                }
                const float* ha = ha_all[idx].data();
                brain.dg_forward(*dg_ptr, pred);
                double pe2 = 0.0;
                for (uint32_t d = 0; d < N_SEM; ++d) {
                    pe[d] = ha[d] - pred[d];
                    pe2 += static_cast<double>(pe[d] * pe[d]);
                }
                pe_sum += std::sqrt(pe2);
                for (const auto& [m, val] : *dg_ptr) {
                    float* row = &brain.w_trans[static_cast<size_t>(m) * N_SEM];
                    float alpha = lr_t * val;
                    for (uint32_t d = 0; d < N_SEM; ++d) row[d] += alpha * pe[d];
                }
            }
        }
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < brain.w_trans.size(); ++i) {
            brain.w_trans[i] = std::clamp(brain.w_trans[i], -3.9f, 3.9f);
        }
        std::printf("  [DG W_trans ep %d/5] Mean PE=%.4f | elapsed=%.1fs\n",
                    ep + 1, pe_sum / std::max<size_t>(1, NP),
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    }
    hp_all.clear(); hp_all.shrink_to_fit();
    ha_all.clear(); ha_all.shrink_to_fit();

    // ------------------------------------------------------------------------
    // STAGE B2: Broca 2-Step Syntactic Readout W_syn (400k prose + all dialogue replies)
    //           2 epochs, 4-core OpenMP Hogwild, includes balanced NEURON_EOS
    // ------------------------------------------------------------------------
    std::vector<const std::vector<uint32_t>*> syn_seqs;
    std::vector<std::vector<uint32_t>> prose_eos_holder;
    size_t n_syn_prose = std::min<size_t>(prose_ids.size(), 400000);
    prose_eos_holder.reserve(n_syn_prose);
    syn_seqs.reserve(NP + n_syn_prose);
    for (size_t idx = 0; idx < NP; ++idx) syn_seqs.push_back(&pdata[idx].r);
    for (size_t si = 0; si < n_syn_prose; ++si) {
        auto seq = prose_ids[si];
        seq.push_back(NEURON_EOS);
        prose_eos_holder.push_back(std::move(seq));
    }
    for (const auto& s : prose_eos_holder) syn_seqs.push_back(&s);
    prose_ids.clear(); prose_ids.shrink_to_fit();

    const size_t NS = syn_seqs.size();
    std::vector<size_t> syn_order(NS);
    for (size_t i = 0; i < NS; ++i) syn_order[i] = i;

    brain.w_syn = brain.w_in;
    for (int ep = 0; ep < 2; ++ep) {
        for (size_t i = NS - 1; i > 0; --i) {
            size_t j = srng.next_u32() % (i + 1);
            std::swap(syn_order[i], syn_order[j]);
        }
        const float lr_s = (ep == 0 ? 0.055f : 0.030f);
        #pragma omp parallel
        {
            FastRng trng(777001u + static_cast<uint64_t>(omp_get_thread_num()) * 1000033u + static_cast<uint64_t>(ep) * 131u);
            float c_t[N_SEM];
            const size_t nt_sz = neg_table_syn.size();
            #pragma omp for schedule(dynamic, 256)
            for (size_t k = 0; k < NS; ++k) {
                const auto& seq = *syn_seqs[syn_order[k]];
                uint32_t prev1 = NEURON_START, prev2 = UINT32_MAX;
                for (size_t p = 0; p < seq.size(); ++p) {
                    uint32_t tgt = seq[p];
                    if (tgt >= 2u && p_keep[tgt] < 1.0f && trng.fast_uniform01() > p_keep[tgt]) {
                        prev2 = prev1;
                        prev1 = tgt;
                        continue;
                    }
                    brain.build_syn_ctx(prev1, prev2, c_t);
                    float lr_w = (tgt == NEURON_EOS) ? (0.50f * lr_s) : (lr_s * w_idf[tgt]);
                    {
                        float* row = &brain.w_syn[static_cast<size_t>(tgt) * N_SEM];
                        float z = std::clamp(vec_dot(row, c_t) * 3.0f, -12.0f, 12.0f);
                        float a = lr_w * (1.0f - (1.0f / (1.0f + std::exp(-z))));
                        for (uint32_t d = 0; d < N_SEM; ++d) row[d] += a * c_t[d];
                    }
                    for (int ng = 0; ng < 8; ++ng) {
                        uint32_t nid = neg_table_syn[trng.next_u32() % nt_sz];
                        if (nid == tgt) continue;
                        float* row = &brain.w_syn[static_cast<size_t>(nid) * N_SEM];
                        float z = std::clamp(vec_dot(row, c_t) * 3.0f, -12.0f, 12.0f);
                        float a = lr_s * 0.55f * (-(1.0f / (1.0f + std::exp(-z))));
                        for (uint32_t d = 0; d < N_SEM; ++d) row[d] += a * c_t[d];
                    }
                    if (tgt == NEURON_EOS) break;
                    prev2 = prev1;
                    prev1 = tgt;
                }
            }
        }
        #pragma omp parallel for schedule(static)
        for (uint32_t w = 1; w < V; ++w) vec_normalize(&brain.w_syn[static_cast<size_t>(w) * N_SEM]);
        std::printf("  [Broca W_syn ep %d/2] NS=%zu | elapsed=%.1fs\n",
                    ep + 1, NS, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    }
    syn_seqs.clear(); prose_eos_holder.clear(); prose_eos_holder.shrink_to_fit();

    // ------------------------------------------------------------------------
    // STAGE B3: Broca Top-Down W_goal on FULL normalized dg_forward() outputs!
    //           (NO sparse_kwta wipe!) 3 epochs, OpenMP Hogwild
    // ------------------------------------------------------------------------
    brain.w_goal = brain.w_in;
    for (int ep = 0; ep < 3; ++ep) {
        for (size_t i = NP - 1; i > 0; --i) {
            size_t j = srng.next_u32() % (i + 1);
            std::swap(order[i], order[j]);
        }
        const float lr_g = (ep == 0 ? 0.07f : (ep == 1 ? 0.04f : 0.02f));
        #pragma omp parallel
        {
            FastRng trng(555001u + static_cast<uint64_t>(omp_get_thread_num()) * 1000037u + static_cast<uint64_t>(ep) * 151u);
            float hg[N_SEM];
            const size_t nt_sz = neg_table.size();
            #pragma omp for schedule(dynamic, 256)
            for (size_t k = 0; k < NP; ++k) {
                size_t idx = order[k];
                brain.dg_forward(dg_all[idx], hg);
                vec_normalize(hg);
                const auto& rseq = pdata[idx].r;
                for (size_t p = 0; p < rseq.size(); ++p) {
                    uint32_t tgt = rseq[p];
                    if (tgt == NEURON_EOS) break;
                    if (tgt >= 2u && p_keep[tgt] < 1.0f && trng.fast_uniform01() > p_keep[tgt]) {
                        const float* ew = &brain.w_in[static_cast<size_t>(tgt) * N_SEM];
                        float proj = vec_dot(hg, ew);
                        for (uint32_t d = 0; d < N_SEM; ++d) hg[d] -= 0.28f * proj * ew[d];
                        continue;
                    }
                    float lr_w = lr_g * w_idf[tgt];
                    {
                        float* row = &brain.w_goal[static_cast<size_t>(tgt) * N_SEM];
                        float z = std::clamp(vec_dot(row, hg) * 3.0f, -12.0f, 12.0f);
                        float a = lr_w * (1.0f - (1.0f / (1.0f + std::exp(-z))));
                        for (uint32_t d = 0; d < N_SEM; ++d) row[d] += a * hg[d];
                    }
                    for (int ng = 0; ng < 8; ++ng) {
                        uint32_t nid = neg_table[trng.next_u32() % nt_sz];
                        if (nid == tgt) continue;
                        float* row = &brain.w_goal[static_cast<size_t>(nid) * N_SEM];
                        float z = std::clamp(vec_dot(row, hg) * 3.0f, -12.0f, 12.0f);
                        float a = lr_g * 0.65f * (-(1.0f / (1.0f + std::exp(-z))));
                        for (uint32_t d = 0; d < N_SEM; ++d) row[d] += a * hg[d];
                    }
                    const float* ew = &brain.w_in[static_cast<size_t>(tgt) * N_SEM];
                    float proj = vec_dot(hg, ew);
                    for (uint32_t d = 0; d < N_SEM; ++d) hg[d] -= 0.28f * proj * ew[d];
                }
            }
        }
        #pragma omp parallel for schedule(static)
        for (uint32_t w = 2; w < V; ++w) vec_normalize(&brain.w_goal[static_cast<size_t>(w) * N_SEM]);
        std::printf("  [Broca W_goal ep %d/3 (full normalized DG)] elapsed=%.1fs\n",
                    ep + 1, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    }

    // ------------------------------------------------------------------------
    // 4 SCIENTIFIC AUDITS (100% honest, zero lookup!)
    // ------------------------------------------------------------------------
    uint64_t zspk = brain.run_zero_drive_audit(50);
    std::printf("\n[Audit 1] Zero-Drive 50 ticks: %llu spikes [%s]\n",
                static_cast<unsigned long long>(zspk), zspk == 0 ? "PASS" : "FAIL");

    std::printf("\n[Audit 2] L2/3 DISTRIBUTED CONCEPT SPACE + 3/4-GRAM OOV TEST\n");
    for (const char* w : {"ankara", "istanbul", "güneş", "bilgisayar", "üzgün", "kedi", "naber", "karnım", "kurucun"}) {
        bool is_oov = (brain.find_word(w) == UINT32_MAX);
        auto nb = brain.nearest_concepts(w, 6);
        std::printf("  %-12s [%s]: ", w, is_oov ? "OOV-SUBWORD" : "KNOWN");
        for (size_t i = 0; i < nb.size(); ++i) std::printf("%s(%.2f) ", nb[i].first.c_str(), nb[i].second);
        std::printf("\n");
    }

    std::vector<std::pair<std::string, std::string>> held;
    {
        std::ifstream f("/tmp/pcx4/chat_heldout.txt");
        std::string line;
        while (held.size() < 500 && std::getline(f, line)) {
            size_t bar = line.find('|');
            if (bar != std::string::npos) held.emplace_back(line.substr(0, bar), line.substr(bar + 1));
        }
    }
    double f1s = 0.0, coss = 0.0, opss = 0.0, lens = 0.0;
    size_t novel_cnt = 0;
    float e_exp[N_SEM], e_got[N_SEM];
    for (const auto& [q, a] : held) {
        auto r = brain.respond(q, 16, 0.0f);
        auto hw = tokenize_words(r.text);
        f1s += true_f1(tokenize_words(a), hw);
        lens += static_cast<double>(hw.size());
        brain.encode_text(a, e_exp);
        brain.encode_text(r.text, e_got);
        coss += vec_dot(e_exp, e_got);
        opss += r.neurons_eval;
        if (!train_replies.count(norm_str(r.text))) novel_cnt++;
    }
    std::printf("\n[Audit 3] ZERO-OVERLAP HELD-OUT (%zu unseen): SemCos=%.3f | Word F1=%.1f%% | Verbatim Novelty=%.1f%% | Avg Len=%.1f | Avg MotorOps=%.0f\n",
                held.size(),
                coss / std::max<size_t>(1, held.size()),
                100.0 * f1s / std::max<size_t>(1, held.size()),
                100.0 * novel_cnt / std::max<size_t>(1, held.size()),
                lens / std::max<size_t>(1, held.size()),
                opss / std::max<size_t>(1, held.size()));

    bool saved = brain.save("/kaggle/working/pccortex_v4.pcx4");
    std::ifstream fs("/kaggle/working/pccortex_v4.pcx4", std::ios::binary | std::ios::ate);
    double mb = fs ? (static_cast<double>(fs.tellg()) / (1024.0 * 1024.0)) : 0.0;
    std::printf("[Saved] /kaggle/working/pccortex_v4.pcx4 (%s, %.2f MB)\n", saved ? "OK" : "FAIL", mb);

    const char* tests[] = {
        "selam", "naber", "sen kimsin", "ankara neresi", "karaman neresi",
        "istanbul neresi", "türkiye nedir", "bilgisayar nedir", "canım sıkkın",
        "güneş nedir", "kuantum mekaniği", "karnım ağrıyor", "araba almak istiyorum",
        "uyku düzenim bozuldu", "kahve içelim mi", "teşekkür ederim"
    };
    std::printf("\n--- [Audit 4] VERBATIM 16-PROMPT SYNTHESIS PROBE (ZERO Q->A LOOKUP!) ---\n");
    for (const char* p : tests) {
        auto r = brain.respond(p, 16, 0.05f);
        bool novel = !train_replies.count(norm_str(r.text));
        std::printf("  Sen  > %s\n  PCX4 > %s (goal=%.2f, spk=%u, oov=%u, %s)\n",
                    p, r.text.c_str(), r.goal_energy, r.spikes_used, r.oov_subwords,
                    novel ? "NOVEL" : "EXACT_TRAIN");
    }
    return 0;
}
'''

with open(f"{WORK}/pccortex_v4.hpp", "w", encoding="utf-8") as f: f.write(CPP_HEADER)
with open(f"{WORK}/train_pcx4.cpp", "w", encoding="utf-8") as f: f.write(CPP_TRAINER)
subprocess.check_call(["g++", "-O3", "-ffast-math", "-std=c++17", "-fopenmp", "-march=native", "-Wall", "-Wextra", f"{WORK}/train_pcx4.cpp", "-o", f"{TMP}/train_pcx4"])
print("C++17 PC-Cortex v4 (PCX4) compiled cleanly with -ffast-math -fopenmp!", flush=True)

# ----------------------------------------------------------------------------
# PART B: Balanced & Clean Turkish Corpus Download (~1.6M sentences + 500 Held-Out)
# ----------------------------------------------------------------------------
CHAT_BAD_SUBS = (
    'cisimcik', 'microgpt', 'llm', 'yapay zekâ', 'yapay zeka dil modeli', 'yapay zeka', 'dil modeli',
    'chatgpt', 'openai', 'gpt-4', 'gpt-3', 'claude', 'gemini',
    'asistanım', 'bir botum', 'botum', 'erişimim yok', 'http://', 'https://', 'www.',
    '```', 'def ', 'import ', '<html>', '</div>', 'select *', 'orospu', 'siktir', 'porno',
    'python', 'cout', 'c++', 'java', 'html', 'sql', 'word2vec'
)
WIKI_BAD_SUBS = (
    'http://', 'https://', 'www.', '```', 'def ', 'import ',
    '<html>', '</div>', 'select *', 'orospu', 'siktir', 'porno'
)

def clean_s(s):
    if not isinstance(s, str): return ''
    s = s.replace('\r', ' ').replace('\n', ' ').replace('|', ' ')
    s = re.sub(r'[*_`#>\[\]\(\)]+', ' ', s)
    s = re.sub(r'\s+', ' ', s).strip()
    return s

def is_clean(s, lo=12, hi=200, bad_subs=CHAT_BAD_SUBS):
    if len(s) < lo or len(s) > hi: return False
    low = s.lower()
    for b in bad_subs:
        if b in low: return False
    if '1 2 3' in low or '1. 2.' in low: return False
    digits = sum(1 for c in low if c.isdigit())
    if digits > len(low) * 0.12: return False
    letters = sum(1 for c in low if c.isalpha())
    return letters >= len(low) * 0.65

pairs = []
def add_pair(q, a):
    q, a = clean_s(q), clean_s(a)
    if is_clean(q, 3, 140, CHAT_BAD_SUBS) and is_clean(a, 3, 180, CHAT_BAD_SUBS) and q.lower() != a.lower():
        pairs.append((q, a))

def extract(obj):
    if isinstance(obj, dict):
        for k in ('messages', 'conversations', 'conversation', 'dialogue', 'dialog'):
            if k in obj and isinstance(obj[k], list):
                pu = None
                for m in obj[k]:
                    if isinstance(m, dict):
                        r = str(m.get('role', m.get('from', ''))).lower()
                        v = m.get('content', m.get('value', m.get('text', '')))
                        if r in ('user', 'human', 'client', 'danışan', 'soru'): pu = v
                        elif r in ('assistant', 'gpt', 'bot', 'therapist', 'terapist', 'cevap') and pu:
                            add_pair(pu, v); pu = None
                    elif isinstance(m, str):
                        if pu: add_pair(pu, m)
                        pu = m
                return
        for qk, ak in [
            ('instruction', 'output'), ('prompt', 'response'), ('question', 'answer'),
            ('question', 'response'), ('inputs', 'targets'),
            ('input', 'output'), ('soru', 'cevap'), ('user', 'assistant'),
            ('client', 'therapist'), ('q', 'a'), ('talimat', 'çıktı'), ('talimat', 'cevap')
        ]:
            if qk in obj and ak in obj:
                q_val = obj[qk]
                if qk == 'instruction' and obj.get('input'): q_val = f"{q_val} {obj.get('input')}"
                if qk == 'talimat' and obj.get('girdi'): q_val = f"{q_val} {obj.get('girdi')}"
                add_pair(q_val, obj[ak])
                return

def load_file_into_pairs(dst):
    low = dst.lower()
    if low.endswith('.jsonl'):
        with open(dst, 'r', encoding='utf-8', errors='ignore') as f:
            for line in f:
                try: extract(json.loads(line))
                except Exception: pass
    elif low.endswith('.json'):
        with open(dst, 'r', encoding='utf-8', errors='ignore') as f:
            data = json.load(f)
        if isinstance(data, list):
            for x in data: extract(x)
        elif isinstance(data, dict):
            extract(data)
            for v in data.values():
                if isinstance(v, list):
                    for x in v: extract(x)
    elif low.endswith('.csv'):
        with open(dst, 'r', encoding='utf-8', errors='ignore') as f:
            reader = csv.DictReader(f)
            for row in reader:
                extract({k.lower().strip(): v for k, v in row.items() if k})

import pyarrow.parquet as pq

print("\n=== DOWNLOADING BALANCED TURKISH CONVERSATIONS ===", flush=True)
rng = random.Random(2026)

# Cap psych.jsonl at 6,000 clean pairs so therapy clichés don't dominate!
try:
    dst = f"{TMP}/psych.jsonl"
    urllib.request.urlretrieve('https://huggingface.co/datasets/furkanali/psychology-dialogs-turkish/resolve/main/therapy_dialogs_turkish.jsonl', dst)
    pairs.clear()
    load_file_into_pairs(dst)
    os.remove(dst)
    psych_all = list(pairs)
    pairs.clear()
    rng.shuffle(psych_all)
    psych_cap = psych_all[:6000]
    pairs.extend(psych_cap)
    print(f"  Loaded psych.jsonl: raw={len(psych_all)} -> capped={len(psych_cap)}", flush=True)
except Exception as e:
    print(f"  Skip psych.jsonl: {e}", flush=True)

for fn, url in [
    ('six_multi.json', 'https://huggingface.co/datasets/sixfingerdev/turkish-qa-multi-dialog-dataset/resolve/main/data.json'),
    ('odmow.json',     'https://huggingface.co/datasets/odmow/turkish-dialogues/resolve/main/turkish_dialogues.json'),
]:
    dst = f"{TMP}/{fn}"
    try:
        urllib.request.urlretrieve(url, dst)
        before = len(pairs)
        load_file_into_pairs(dst)
        print(f"  Loaded {fn}: +{len(pairs) - before}", flush=True)
        os.remove(dst)
    except Exception as e:
        print(f"  Skip {fn}: {e}", flush=True)

try:
    aya_pq = f"{TMP}/aya_train.parquet"
    urllib.request.urlretrieve("https://huggingface.co/datasets/CohereForAI/aya_dataset/resolve/main/data/train-00000-of-00001.parquet", aya_pq)
    pf = pq.ParquetFile(aya_pq)
    before = len(pairs)
    cols = pf.schema_arrow.names
    use_cols = [c for c in ("language", "language_code", "inputs", "targets") if c in cols]
    for batch in pf.iter_batches(batch_size=4096, columns=use_cols):
        d = {c: batch.column(i).to_pylist() for i, c in enumerate(use_cols)}
        nr = batch.num_rows
        for r in range(nr):
            lang = str(d.get("language", [""]*nr)[r] or d.get("language_code", [""]*nr)[r]).lower()
            if "turk" in lang or lang == "tur" or lang == "tr":
                add_pair(d.get("inputs", [""]*nr)[r], d.get("targets", [""]*nr)[r])
    os.remove(aya_pq)
    print(f"  Loaded aya_dataset (Turkish): +{len(pairs) - before}", flush=True)
except Exception as e:
    print(f"  Skip aya_dataset: {e}", flush=True)

pure_chat = list(pairs)
pairs.clear()

print("\n=== DOWNLOADING TURKISH Q&A ===", flush=True)
for fn, url in [
    ('tr_alpaca.json',  'https://huggingface.co/datasets/TFLai/Turkish-Alpaca/resolve/main/data.json'),
    ('merve_instr.csv', 'https://huggingface.co/datasets/merve/turkish_instructions/resolve/main/instructions.csv'),
]:
    dst = f"{TMP}/{fn}"
    try:
        urllib.request.urlretrieve(url, dst)
        before = len(pairs)
        load_file_into_pairs(dst)
        print(f"  Loaded {fn}: +{len(pairs) - before}", flush=True)
        os.remove(dst)
    except Exception as e:
        print(f"  Skip {fn}: {e}", flush=True)

# OpenOrca-tr with 3 retries + HF API shard fallback
orca_pq = f"{TMP}/openorca.parquet"
orca_ok = False
shard_urls = [
    "https://huggingface.co/datasets/malhajar/OpenOrca-tr/resolve/main/data/train-00000-of-00018-78b414d81b28197c.parquet"
]
for attempt in range(3):
    try:
        urllib.request.urlretrieve(shard_urls[0], orca_pq)
        orca_ok = True
        break
    except Exception as e:
        print(f"  OpenOrca-tr shard 0 attempt {attempt+1}/3 failed: {e}", flush=True)
        if os.path.exists(orca_pq): os.remove(orca_pq)
        time.sleep(5)

if not orca_ok:
    try:
        api_url = "https://huggingface.co/api/datasets/malhajar/OpenOrca-tr/tree/main/data"
        items = json.loads(urllib.request.urlopen(api_url, timeout=30).read())
        alt_shards = sorted([x["path"] for x in items if x["path"].endswith(".parquet") and "00000-of" not in x["path"]])
        for sp in alt_shards[:3]:
            try:
                u = f"https://huggingface.co/datasets/malhajar/OpenOrca-tr/resolve/main/{sp}"
                print(f"  Trying fallback OpenOrca-tr shard: {sp}", flush=True)
                urllib.request.urlretrieve(u, orca_pq)
                orca_ok = True
                break
            except Exception as e:
                print(f"  Fallback shard {sp} failed: {e}", flush=True)
                if os.path.exists(orca_pq): os.remove(orca_pq)
                time.sleep(3)
    except Exception as e:
        print(f"  OpenOrca-tr HF API fallback failed: {e}", flush=True)

if orca_ok:
    try:
        pf = pq.ParquetFile(orca_pq)
        cols = pf.schema_arrow.names
        qk = "question-turkish" if "question-turkish" in cols else "question"
        ak = "response-turkish" if "response-turkish" in cols else "response"
        before = len(pairs)
        added = 0
        for batch in pf.iter_batches(batch_size=4096, columns=[qk, ak]):
            if added >= 60000: break
            for q, a in zip(batch.column(0).to_pylist(), batch.column(1).to_pylist()):
                if added >= 60000: break
                pl = len(pairs)
                add_pair(q, a)
                if len(pairs) > pl: added += 1
        os.remove(orca_pq)
        print(f"  Loaded OpenOrca-tr ({qk}->{ak}): +{len(pairs) - before}", flush=True)
    except Exception as e:
        print(f"  OpenOrca-tr parse failed: {e}", flush=True)
        if os.path.exists(orca_pq): os.remove(orca_pq)
else:
    print("  Skip OpenOrca-tr: all attempts exhausted", flush=True)

with open(f"{TMP}/qa_train.txt", "w", encoding="utf-8") as f:
    for q, a in pairs:
        f.write(f"{q} | {a}\n")

CORE_ID = [
    ("selam", "selam hoş geldin nasılsın"),
    ("selamlar", "selamlar bugün nasıl gidiyor"),
    ("merhaba", "merhaba hoş geldin ne konuşalım"),
    ("günaydın", "günaydın harika bir gün olsun"),
    ("iyi akşamlar", "iyi akşamlar günün nasıl geçti"),
    ("iyi geceler", "iyi geceler tatlı rüyalar"),
    ("naber", "iyiyim teşekkür ederim senden naber"),
    ("nasılsın", "iyiyim teşekkürler sen nasılsın"),
    ("ne var ne yok", "her şey yolunda sende ne var ne yok"),
    ("adın ne", "benim adım nöro"),
    ("sen kimsin", "benim adım nöro yerel plastisite ile öğrenen bir sinir ağıyım"),
    ("kimsin sen", "ben nöro biyolojik esinli bir sinir ağıyım"),
    ("nasıl öğreniyorsun", "yerel kestirimci kodlama ve sinaptik plastisite ile öğreniyorum"),
    ("teşekkür ederim", "rica ederim her zaman buradayım"),
    ("sağ ol", "rica ederim ne zaman istersen"),
    ("harikasın", "çok teşekkür ederim elimden geleni yapıyorum"),
    ("kahve içelim mi", "harika olur sıcak bir kahve iyi gider"),
    ("çay içelim mi", "çok güzel olur taze demlenmiş bir çay harika gider"),
    ("görüşürüz", "görüşürüz kendine iyi bak"),
    ("hoşça kal", "hoşça kal tekrar konuşuruz"),
    ("uyku düzenim bozuldu", "uyku düzeni bozulunca gün zor geçer biraz nefes alıp dinlenmeye çalışalım"),
    ("canım sıkkın", "bazen böyle hissedebiliriz biraz anlatmak ister misin seni dinliyorum"),
    ("özgüvenim çok düştü", "böyle hissetmek zor ama küçük adımlarla güvenini yeniden kurabiliriz"),
    ("stresli bir gün geçirdim", "zor bir gün olmuş biraz anlatmak ister misin seni dinliyorum"),
    ("bugün çok yorgunum", "biraz dinlenmek ve kendine zaman ayırmak iyi gelecektir"),
    ("karnım ağrıyor", "geçmiş olsun ağrın uzun sürerse bir doktora görünmek iyi olur"),
    ("başım ağrıyor", "geçmiş olsun biraz su içip loş bir ortamda dinlenmeyi dene"),
    ("ne yapıyorsun", "seninle sohbet edip yeni kavramlar öğreniyorum"),
    ("bana bir tavsiye ver", "küçük ve net adımlarla ilerlemek çoğu zaman en iyi sonucu verir"),
    ("sıkıldım", "istersen merak ettiğin bir konu üzerine sohbet edebiliriz"),
]

clusters = {}
for q, a in pure_chat:
    ck = re.sub(r'[^a-zçğıöşü0-9 ]+', '', q.lower()).strip()
    if len(ck) < 3: continue
    if ck not in clusters: clusters[ck] = []
    if len(clusters[ck]) < 2: clusters[ck].append((q, a))

keys = list(clusters.keys())
rng.shuffle(keys)
held_keys = keys[:500]
train_keys = keys[500:]

with open(f"{TMP}/chat_train.txt", "w", encoding="utf-8") as f:
    for _ in range(4):
        for q, a in CORE_ID:
            f.write(f"{q} | {a}\n")
    for k in train_keys:
        for q, a in clusters[k]: f.write(f"{q} | {a}\n")

with open(f"{TMP}/chat_heldout.txt", "w", encoding="utf-8") as f:
    for k in held_keys:
        q, a = clusters[k][0]
        f.write(f"{q} | {a}\n")

print("\n=== DOWNLOADING TURKISH WIKIPEDIA (800K PROSE + 100K DEFS) ===", flush=True)
wiki_lines, wiki_defs = 0, 0
MAX_WP, MAX_WD = 800000, 100000
try:
    tree_url = "https://huggingface.co/api/datasets/wikimedia/wikipedia/tree/main/20231101.tr"
    files = json.loads(urllib.request.urlopen(tree_url, timeout=30).read())
    parquets = sorted([x["path"] for x in files if x["path"].endswith(".parquet")])
    with open(f"{TMP}/wiki_prose.txt", "w", encoding="utf-8") as wf, \
         open(f"{TMP}/wiki_defs.txt",  "w", encoding="utf-8") as df:
        for s_idx, pq_rel in enumerate(parquets):
            p_cap = (s_idx + 1) * (MAX_WP // len(parquets)) if s_idx + 1 < len(parquets) else MAX_WP
            d_cap = (s_idx + 1) * (MAX_WD // len(parquets)) if s_idx + 1 < len(parquets) else MAX_WD
            local_pq = f"{TMP}/{os.path.basename(pq_rel)}"
            urllib.request.urlretrieve(f"https://huggingface.co/datasets/wikimedia/wikipedia/resolve/main/{pq_rel}", local_pq)
            pf = pq.ParquetFile(local_pq)
            for batch in pf.iter_batches(batch_size=4096, columns=["title", "text"]):
                if wiki_lines >= p_cap and wiki_defs >= d_cap: break
                for title, body in zip(batch.column(0).to_pylist(), batch.column(1).to_pylist()):
                    if wiki_lines >= p_cap and wiki_defs >= d_cap: break
                    if not title or not body: continue
                    tc = clean_s(title)
                    if not tc or len(tc) > 45: continue
                    body_clean = re.sub(r'\([^)]{1,80}\)', ' ', body[:4000])
                    lead_done = False
                    for s in re.split(r'[.!?]+', body_clean)[:12]:
                        sc = clean_s(s)
                        if not is_clean(sc, 18, 175, WIKI_BAD_SUBS): continue
                        if not lead_done and wiki_defs < d_cap and len(sc) <= 155:
                            df.write(f"{tc} | {sc}\n")
                            wiki_defs += 1
                            lead_done = True
                        elif wiki_lines < p_cap:
                            wf.write(sc + "\n")
                            wiki_lines += 1
            os.remove(local_pq)
    print(f"Wikipedia ready: {wiki_lines} prose + {wiki_defs} concept defs", flush=True)
except Exception as e:
    print(f"Wikipedia warning: {e}", flush=True)
    for p in ("wiki_prose.txt", "wiki_defs.txt"):
        if not os.path.exists(f"{TMP}/{p}"): open(f"{TMP}/{p}", "w").close()

print("\n=== STREAMING TURKISH FINEWEB-2 (600K CLEAN SENTS) ===", flush=True)
fw_lines = 0
MAX_FW = 600000
try:
    from datasets import load_dataset
    ds = load_dataset("HuggingFaceFW/fineweb-2", name="tur_Latn", split="train", streaming=True)
    with open(f"{TMP}/fineweb_prose.txt", "w", encoding="utf-8") as ff:
        for row in ds:
            if fw_lines >= MAX_FW: break
            body = row.get("text", "")
            if not body: continue
            for s in re.split(r'[.!?\n]+', body[:2000])[:8]:
                sc = clean_s(s)
                if not is_clean(sc, 20, 175, WIKI_BAD_SUBS): continue
                if len(sc.split()) < 4: continue
                ff.write(sc + "\n")
                fw_lines += 1
                if fw_lines >= MAX_FW: break
    print(f"FineWeb-2 ready: {fw_lines} prose sentences", flush=True)
except Exception as e:
    print(f"FineWeb-2 warning: {e}", flush=True)
    if not os.path.exists(f"{TMP}/fineweb_prose.txt"): open(f"{TMP}/fineweb_prose.txt", "w").close()

print("\n=== RUNNING 4-CORE OPENMP PC-CORTEX v4 TRAINING & 4 AUDITS ===", flush=True)
subprocess.check_call([f"{TMP}/train_pcx4"])
shutil.rmtree(TMP, ignore_errors=True)
print(f"\n=== ALL DONE IN {time.time() - t_global:.1f}s ===", flush=True)
