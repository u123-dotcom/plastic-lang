#pragma once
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
