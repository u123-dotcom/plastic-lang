#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace dendritic {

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

inline uint64_t hash_pair(uint32_t a, uint32_t b) {
    return (static_cast<uint64_t>(a) << 32) | static_cast<uint64_t>(b);
}

static constexpr uint32_t NEURON_START  = 0u;
static constexpr uint32_t NEURON_EOS    = 1u;
static constexpr uint32_t MINICOLUMN_K  = 128u;
static constexpr uint32_t MAX_COLUMNS   = 5000000u; // x128 = up to 640,000,000 cortical LIF cells!
static constexpr uint32_t DLX7_MAGIC    = 0x444C5837u; // "DLX7"
static constexpr uint32_t DLX7_VERSION  = 7u;
static constexpr float    W_QUANT_SCALE = 4096.0f;

// Cell ID layout (uint32_t): bit31=domain, bits7..30=word_id (24b), bits0..6=slot (7b, 0..127)
static inline uint32_t make_cell(uint8_t dom, uint32_t word_id, uint8_t slot) {
    return (static_cast<uint32_t>(dom & 1u) << 31) | ((word_id & 0x00FFFFFFu) << 7) | (slot & 0x7Fu);
}
static inline uint8_t  cell_domain(uint32_t c) { return static_cast<uint8_t>((c >> 31) & 1u); }
static inline uint32_t cell_word(uint32_t c)   { return (c >> 7) & 0x00FFFFFFu; }
static inline uint8_t  cell_slot(uint32_t c)   { return static_cast<uint8_t>(c & 0x7Fu); }
static inline uint32_t cell_start_d(uint8_t d) { return make_cell(d, NEURON_START, 0u); }
static inline uint32_t cell_eos_d(uint8_t d)   { return make_cell(d, NEURON_EOS, 0u); }

static inline uint32_t fnv1a_ids(const std::vector<uint32_t>& ids) {
    uint32_t h = 2166136261u;
    for (uint32_t v : ids) { h ^= v; h *= 16777619u; }
    return h;
}

struct Minicolumn {
    std::string word;
    uint32_t freq            = 0;
    uint64_t used_mask_d0[2] = {0, 0}; // exact 128-bit recruited cells bitmask for domain=0
    uint64_t used_mask_d1[2] = {0, 0}; // exact 128-bit recruited cells bitmask for domain=1
};

struct LifState {
    float    v_mem      = -70.0f;
    uint64_t last_tick  = 0;
    uint64_t refr_until = 0;
};

struct ApicalContext {
    std::vector<uint32_t> pre_ids;
    std::vector<std::pair<uint32_t, float>> post_cells;
    float salience = 1.0f;
    uint8_t domain = 0;
};

struct CorticalStats {
    uint64_t total_ticks       = 0;
    uint64_t total_spikes      = 0;
    uint64_t active_neuron_ops = 0;
    uint32_t swr_replays       = 0;
    float    last_coincidence  = 0.0f;
    float    dopamine          = 0.50f;
    float    ne_arousal        = 0.15f;
};

struct SpeechResult {
    std::string text;
    float    nmda_match   = 0.0f;
    float    surprise_pe  = 0.0f;
    uint32_t spikes_used  = 0;
    uint32_t neurons_eval = 0;
    uint8_t  domain_used  = 0;
};

class SparseDendriticCortex {
public:
    static constexpr float V_REST  = -70.0f;
    static constexpr float V_RESET = -75.0f;
    static constexpr float V_TH0   = -60.0f;
    static constexpr float TAU_INV =  0.28f;

private:
    FastRng rng;
    CorticalStats stats;
    bool plasticity = true;

    std::vector<Minicolumn> columns;
    std::unordered_map<std::string, uint32_t> word_to_id;
    std::unordered_map<uint32_t, LifState> cell_states;

    std::unordered_map<uint32_t, std::vector<std::pair<uint32_t, float>>> basal_cell;
    std::unordered_map<uint64_t, std::vector<std::pair<uint32_t, float>>> basal_word;

    std::vector<ApicalContext> apical_trees;
    std::unordered_map<uint32_t, std::vector<uint32_t>> pre_to_apical;

    std::vector<uint32_t> last_prompt_ids, last_reply_ids;
    std::vector<std::pair<uint32_t, float>> last_fired_apicals;
    std::vector<std::pair<uint32_t, uint32_t>> last_fired_basal_edges;

    size_t recruited_total = 0;

public:
    explicit SparseDendriticCortex(uint64_t seed = 2026u) : rng(seed) { init_fresh(); }
    const CorticalStats& telemetry() const { return stats; }
    size_t column_count() const { return columns.size(); }
    size_t neuron_count() const { return columns.size() * MINICOLUMN_K; }
    size_t recruited_cell_count() const { return recruited_total; }
    size_t apical_branch_count() const { return apical_trees.size(); }
    size_t basal2_branch_count() const { return basal_cell.size(); }
    size_t basal_word_branch_count() const { return basal_word.size(); }
    size_t synapse_count() const {
        size_t s = 0;
        for (const auto& [k, v] : basal_cell) s += v.size();
        for (const auto& [k, v] : basal_word) s += v.size();
        for (const auto& ac : apical_trees) s += ac.pre_ids.size() + ac.post_cells.size();
        return s;
    }
    void set_plasticity(bool en) { plasticity = en; }

    void init_fresh() {
        stats = CorticalStats{};
        columns.clear(); word_to_id.clear(); cell_states.clear();
        basal_cell.clear(); basal_word.clear();
        apical_trees.clear(); pre_to_apical.clear();
        last_prompt_ids.clear(); last_reply_ids.clear();
        last_fired_apicals.clear(); last_fired_basal_edges.clear();
        recruited_total = 0;
        ensure_column("<start>");
        ensure_column("<eos>");
    }

    uint32_t find_column(const std::string& raw) const {
        auto it = word_to_id.find(tr_lower(raw));
        return (it != word_to_id.end()) ? it->second : UINT32_MAX;
    }

    uint32_t ensure_column(const std::string& raw) {
        std::string w = tr_lower(raw);
        auto it = word_to_id.find(w);
        if (it != word_to_id.end()) return it->second;
        if (columns.size() >= MAX_COLUMNS) return UINT32_MAX;
        uint32_t id = static_cast<uint32_t>(columns.size());
        Minicolumn mc; mc.word = w;
        columns.push_back(std::move(mc));
        word_to_id[w] = id;
        return id;
    }

    // Sharper frequency damping -> squared in respond() to suppress hub tokens like "nedir"
    inline float idf_salience(uint32_t wid) const {
        if (wid < 2 || wid >= columns.size()) return 0.5f;
        return 1.0f / (1.0f + 0.55f * std::log1p(static_cast<float>(columns[wid].freq)));
    }

private:
    inline void mark_recruited(uint32_t wid, uint8_t dom, uint8_t slot) {
        uint8_t s = slot & 0x7Fu;
        uint64_t& mask = (dom == 0u) ? columns[wid].used_mask_d0[s >> 6] : columns[wid].used_mask_d1[s >> 6];
        uint64_t bit = 1ULL << (s & 63u);
        if ((mask & bit) == 0ULL) { mask |= bit; recruited_total++; }
    }

    inline bool integrate_event_lif(uint32_t cell_id, float input_curr, uint64_t now_tick, float noise = 0.0f) {
        auto& st = cell_states[cell_id];
        stats.active_neuron_ops++;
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

    static void add_syn(std::vector<std::pair<uint32_t, float>>& vec, uint32_t tgt, float dw, size_t max_cap) {
        for (auto& [id, w] : vec) {
            if (id == tgt) { w = std::clamp(w + dw, 0.0f, 5.0f); return; }
        }
        if (vec.size() < max_cap) {
            vec.emplace_back(tgt, std::clamp(dw, 0.05f, 5.0f));
        } else {
            size_t mi = 0;
            for (size_t i = 1; i < vec.size(); ++i) if (vec[i].second < vec[mi].second) mi = i;
            if (dw > vec[mi].second) vec[mi] = {tgt, std::clamp(dw, 0.05f, 5.0f)};
        }
    }

    static inline uint16_t pack_w(float w) {
        long q = std::lround(std::clamp(w, 0.0f, 15.0f) * W_QUANT_SCALE);
        return static_cast<uint16_t>(std::clamp(q, 0L, 65535L));
    }
    static inline float unpack_w(uint16_t q) {
        return static_cast<float>(q) * (1.0f / W_QUANT_SCALE);
    }

public:
    uint64_t run_zero_drive_audit(int ticks = 50) {
        uint64_t s0 = stats.total_spikes;
        uint32_t lim = static_cast<uint32_t>(std::min<size_t>(columns.size(), 256));
        for (int t = 0; t < ticks; ++t) {
            stats.total_ticks++;
            for (uint32_t i = 0; i < lim; ++i)
                integrate_event_lif(make_cell(0u, i, 0u), 0.0f, stats.total_ticks, 0.0f);
        }
        return stats.total_spikes - s0;
    }

    // 1-pass K=128 context-hashed prose sequence plasticity (caps: 20 / 24)
    void learn_sequence_1pass(const std::string& sentence, float gain = 0.60f, uint8_t domain = 1) {
        if (!plasticity) return;
        auto words = tokenize_words(sentence);
        if (words.size() < 3) return;
        std::vector<uint32_t> wids; wids.reserve(words.size());
        for (const auto& w : words) {
            if (w.size() > 28) continue;
            uint32_t id = ensure_column(w);
            if (id != UINT32_MAX) { columns[id].freq++; wids.push_back(id); }
        }
        if (wids.size() < 3) return;

        uint32_t prev = cell_start_d(domain);
        uint32_t prev_w = NEURON_START;
        for (size_t t = 0; t < wids.size(); ++t) {
            uint32_t wt = wids[t];
            uint32_t chosen_cell = UINT32_MAX;
            auto it = basal_cell.find(prev);
            if (it != basal_cell.end()) {
                for (const auto& [cid, _w] : it->second) {
                    if (cell_word(cid) == wt) { chosen_cell = cid; break; }
                }
            }
            if (chosen_cell == UINT32_MAX) {
                uint8_t slot = static_cast<uint8_t>((prev_w ^ wt) & 0x7Fu);
                mark_recruited(wt, domain, slot);
                chosen_cell = make_cell(domain, wt, slot);
            }
            add_syn(basal_cell[prev], chosen_cell, 0.55f * gain, 20);
            add_syn(basal_word[hash_pair(domain, prev_w)], wt, 0.18f * gain, 24);
            prev = chosen_cell;
            prev_w = wt;
        }
        add_syn(basal_cell[prev], cell_eos_d(domain), 0.55f * gain, 20);
    }

    // 1-pass K=128 dialogue / definition plasticity (caps: 32 / 28 / 1200)
    void learn_dialogue_1pass(const std::string& prompt, const std::string& reply, float gain = 1.0f, uint8_t domain = 0) {
        if (!plasticity) return;
        auto pw = tokenize_words(prompt);
        auto rw = tokenize_words(reply);
        if (pw.empty() || rw.empty()) return;

        std::vector<uint32_t> pids, rids;
        for (const auto& w : pw) {
            uint32_t id = ensure_column(w);
            if (id != UINT32_MAX) { columns[id].freq++; pids.push_back(id); }
        }
        for (const auto& w : rw) {
            uint32_t id = ensure_column(w);
            if (id != UINT32_MAX) { columns[id].freq++; rids.push_back(id); }
        }
        if (pids.empty() || rids.empty()) return;
        std::sort(pids.begin(), pids.end());
        pids.erase(std::unique(pids.begin(), pids.end()), pids.end());

        uint32_t p_hash = fnv1a_ids(pids);
        uint32_t focus_w = pids[0]; float best_idf = -1.0f;
        for (uint32_t pid : pids) { float s = idf_salience(pid); if (s > best_idf) { best_idf = s; focus_w = pid; } }
        uint32_t focus_anchor = make_cell(domain, focus_w, 0u);

        ApicalContext ac;
        ac.pre_ids = pids;
        ac.salience = gain;
        ac.domain = domain;
        std::unordered_map<uint32_t, float> r_weights;

        uint32_t prev = cell_start_d(domain);
        uint32_t prev_w = NEURON_START;
        for (size_t i = 0; i < rids.size(); ++i) {
            uint32_t wt = rids[i];
            uint8_t slot = static_cast<uint8_t>((p_hash ^ (static_cast<uint32_t>(i) * 2654435761u) ^ (wt * 40503u)) & 0x7Fu);
            mark_recruited(wt, domain, slot);
            uint32_t c_t = make_cell(domain, wt, slot);

            if (i == 0) add_syn(basal_cell[focus_anchor], c_t, 0.95f * gain, 32);
            add_syn(basal_cell[prev], c_t, 0.90f * gain, 32);
            add_syn(basal_word[hash_pair(domain, prev_w)], wt, 0.25f * gain, 28);

            float cw = (i == 0 ? 1.60f : (i == 1 ? 1.30f : 1.00f)) * gain;
            r_weights[c_t] = std::max(r_weights[c_t], cw);
            prev = c_t;
            prev_w = wt;
        }
        add_syn(basal_cell[prev], cell_eos_d(domain), 1.10f * gain, 32);

        ac.post_cells.reserve(r_weights.size());
        for (const auto& [cid, cw] : r_weights) ac.post_cells.emplace_back(cid, cw);

        uint32_t tree_idx = static_cast<uint32_t>(apical_trees.size());
        apical_trees.push_back(std::move(ac));
        for (uint32_t pid : pids) {
            auto& lst = pre_to_apical[pid];
            if (lst.size() < 1200) lst.push_back(tree_idx);
        }
    }

    // NEVER prune domain=0 (conversational) cell synapses!
    void prune_weak_synapses(float min_w_dom1 = 0.55f, size_t max_basal = 9000000) {
        if (basal_cell.size() > max_basal) {
            for (auto it = basal_cell.begin(); it != basal_cell.end(); ) {
                if (cell_domain(it->first) == 0u) { ++it; continue; }
                auto& v = it->second;
                v.erase(std::remove_if(v.begin(), v.end(), [&](const auto& p){ return p.second < min_w_dom1; }), v.end());
                if (v.empty()) it = basal_cell.erase(it);
                else ++it;
            }
        }
        if (basal_word.size() > 3500000) {
            for (auto it = basal_word.begin(); it != basal_word.end(); ) {
                if (((it->first >> 32) & 1ULL) == 0ULL) { ++it; continue; }
                auto& v = it->second;
                v.erase(std::remove_if(v.begin(), v.end(), [&](const auto& p){ return p.second < 0.35f; }), v.end());
                if (v.empty()) it = basal_word.erase(it);
                else ++it;
            }
        }
    }

    SpeechResult respond(const std::string& prompt, int max_words = 18, float temperature = 0.0f) {
        SpeechResult res;
        auto pw = tokenize_words(prompt);
        if (pw.empty()) return res;

        std::vector<uint32_t> pids;
        for (const auto& w : pw) {
            uint32_t id = find_column(w);
            if (id != UINT32_MAX) pids.push_back(id);
        }
        std::sort(pids.begin(), pids.end());
        pids.erase(std::unique(pids.begin(), pids.end()), pids.end());
        last_prompt_ids = pids;
        last_reply_ids.clear();
        last_fired_apicals.clear();
        last_fired_basal_edges.clear();

        if (pids.empty()) {
            res.surprise_pe = 1.0f;
            res.text = pw.front() + " ?";
            return res;
        }

        // Squared-IDF weighting: suppresses hub words like "nedir" ~20x with zero hardcoded lists!
        std::unordered_map<uint32_t, float> tree_hit_idf;
        float prompt_idf_sum = 0.0f;
        uint32_t focus_w = pids[0]; float best_idf = -1.0f;
        for (uint32_t pid : pids) {
            float sal = idf_salience(pid);
            float w_idf = sal * sal;
            prompt_idf_sum += w_idf;
            if (w_idf > best_idf) { best_idf = w_idf; focus_w = pid; }
            auto it = pre_to_apical.find(pid);
            if (it == pre_to_apical.end()) continue;
            for (uint32_t tidx : it->second) tree_hit_idf[tidx] += w_idf;
        }

        std::vector<std::pair<float, uint32_t>> active_apicals;
        for (const auto& [tidx, hit] : tree_hit_idf) {
            const auto& ac = apical_trees[tidx];
            if (ac.salience <= 0.05f) continue;
            float tree_idf = 0.0f;
            for (uint32_t x : ac.pre_ids) { float s = idf_salience(x); tree_idf += s * s; }
            float denom = std::sqrt(std::max(1e-6f, prompt_idf_sum * tree_idf));
            float nmda = (hit / denom) * std::min(1.8f, ac.salience);
            if (nmda >= 0.40f) active_apicals.emplace_back(nmda * nmda, tidx);
        }
        std::sort(active_apicals.begin(), active_apicals.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
        if (active_apicals.size() > 8) active_apicals.resize(8);

        float peak_nmda = active_apicals.empty() ? 0.0f : std::min(1.0f, std::sqrt(active_apicals[0].first));
        stats.last_coincidence = peak_nmda;
        stats.ne_arousal = std::clamp(0.15f + 0.85f * (1.0f - peak_nmda), 0.05f, 1.0f);
        res.nmda_match = peak_nmda;
        res.surprise_pe = 1.0f - peak_nmda;
        uint8_t dom = active_apicals.empty() ? 1u : apical_trees[active_apicals[0].second].domain;
        res.domain_used = dom;

        std::unordered_map<uint32_t, float> apical_prime_cell;
        std::unordered_map<uint32_t, float> apical_prime_word;
        for (const auto& [sc, tidx] : active_apicals) {
            last_fired_apicals.emplace_back(tidx, sc);
            const auto& ac = apical_trees[tidx];
            for (const auto& [cid, w] : ac.post_cells) {
                float val = sc * w;
                apical_prime_cell[cid] += val;
                apical_prime_word[cell_word(cid)] += val * 0.25f;
            }
        }

        std::unordered_map<uint32_t, float> local_fatigue;
        uint32_t prev_cell = cell_start_d(dom);
        uint32_t prev_word = NEURON_START;
        uint32_t focus_anchor = make_cell(dom, focus_w, 0u);
        uint64_t spk0 = stats.total_spikes, ops0 = stats.active_neuron_ops;
        std::vector<uint32_t> out_wids;

        for (int step = 0; step < max_words; ++step) {
            std::unordered_map<uint32_t, float> cand_curr;
            uint32_t edge_src = prev_cell;

            if (step == 0) {
                auto itf = basal_cell.find(focus_anchor);
                if (itf != basal_cell.end()) {
                    edge_src = focus_anchor;
                    for (const auto& [cid, w] : itf->second) cand_curr[cid] += 4.2f * std::log1p(w);
                }
                auto it0 = basal_cell.find(cell_start_d(dom));
                if (it0 != basal_cell.end()) {
                    for (const auto& [cid, w] : it0->second)
                        if (apical_prime_cell.count(cid)) cand_curr[cid] += 2.6f * std::log1p(w);
                }
                for (const auto& [cid, ap] : apical_prime_cell) {
                    if (ap > 0.35f) cand_curr[cid] += 5.4f * ap;
                }
                cand_curr.erase(cell_eos_d(0u));
                cand_curr.erase(cell_eos_d(1u));
            } else {
                auto itc = basal_cell.find(prev_cell);
                if (itc != basal_cell.end() && !itc->second.empty()) {
                    for (const auto& [cid, w] : itc->second) cand_curr[cid] += 5.0f * std::log1p(w);
                } else {
                    auto itw = basal_word.find(hash_pair(dom, prev_word));
                    if (itw != basal_word.end()) {
                        for (const auto& [wid, w] : itw->second)
                            cand_curr[make_cell(dom, wid, 0u)] += 1.2f * std::log1p(w);
                    }
                }
                // Stronger apical plateau gating keeps the active context locked until EOS
                for (auto& [cid, cur] : cand_curr) {
                    auto acit = apical_prime_cell.find(cid);
                    if (acit != apical_prime_cell.end()) cur += 5.2f * acit->second * 1.6f;
                    auto awit = apical_prime_word.find(cell_word(cid));
                    if (awit != apical_prime_word.end()) cur += 0.9f * awit->second;
                }
            }

            if (cand_curr.empty()) break;
            std::vector<std::pair<float, uint32_t>> cands;
            cands.reserve(cand_curr.size());
            for (const auto& [cid, cur] : cand_curr) {
                uint32_t wid = cell_word(cid);
                float net = cur - local_fatigue[wid];
                if (net > 0.5f) cands.emplace_back(net, cid);
            }
            if (cands.empty()) break;
            std::sort(cands.begin(), cands.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
            if (cands.size() > 24) cands.resize(24);

            float max_c = std::max(1.0f, cands[0].first);
            uint32_t winner = cell_eos_d(dom); int win_spks = -1; float win_score = -1e9f;
            for (const auto& [cur, cid] : cands) { auto& st = cell_states[cid]; st.v_mem = V_REST; st.refr_until = 0; }
            std::unordered_map<uint32_t, int> spk_cnt;

            for (int t = 0; t < 5; ++t) {
                stats.total_ticks++;
                float inhib = 0.0f;
                for (const auto& [cur, cid] : cands) {
                    float drv = 2.8f + 7.8f * (cur / max_c) - inhib;
                    float nv = (temperature > 0.01f) ? (rng.fast_normal01() * temperature * 2.5f) : 0.0f;
                    if (integrate_event_lif(cid, drv, stats.total_ticks, nv)) {
                        spk_cnt[cid]++; inhib += 0.9f;
                    }
                }
            }
            for (const auto& [cur, cid] : cands) {
                int sc = spk_cnt[cid];
                if (sc > win_spks || (sc == win_spks && cur > win_score)) {
                    win_spks = sc; win_score = cur; winner = cid;
                }
            }
            uint32_t win_w = cell_word(winner);
            if (win_w == NEURON_EOS || win_w == NEURON_START || win_w >= columns.size()) break;
            out_wids.push_back(win_w);
            last_fired_basal_edges.emplace_back(edge_src, winner);
            for (auto& [k, f] : local_fatigue) f *= 0.72f;
            local_fatigue[win_w] += 8.5f;
            if (apical_prime_cell.count(winner)) apical_prime_cell[winner] *= 0.35f;
            prev_cell = winner;
            prev_word = win_w;
        }

        last_reply_ids = out_wids;
        res.spikes_used  = static_cast<uint32_t>(stats.total_spikes - spk0);
        res.neurons_eval = static_cast<uint32_t>(stats.active_neuron_ops - ops0);
        if (out_wids.empty()) res.text = columns[focus_w].word + " ?";
        else {
            for (size_t i = 0; i < out_wids.size(); ++i) {
                if (i) res.text.push_back(' ');
                res.text += columns[out_wids[i]].word;
            }
        }
        return res;
    }

    void apply_reward(float rpe) {
        if (!plasticity) return;
        stats.dopamine = std::clamp(0.50f + 0.45f * rpe, 0.05f, 0.99f);
        for (const auto& [tidx, sc] : last_fired_apicals)
            if (tidx < apical_trees.size())
                apical_trees[tidx].salience = std::clamp(apical_trees[tidx].salience + 0.45f * rpe * sc, 0.0f, 3.0f);
        for (const auto& [src, tgt] : last_fired_basal_edges) {
            auto it = basal_cell.find(src);
            if (it == basal_cell.end()) continue;
            for (auto& [id, w] : it->second) if (id == tgt) { w = std::clamp(w + 0.40f * rpe, 0.02f, 5.0f); break; }
        }
    }

    void correct_last(const std::string& expected_reply) {
        if (!plasticity || last_prompt_ids.empty() || expected_reply.empty()) return;
        apply_reward(-1.0f);
        std::string p_str;
        for (size_t i = 0; i < last_prompt_ids.size(); ++i) { if (i) p_str.push_back(' '); p_str += columns[last_prompt_ids[i]].word; }
        learn_dialogue_1pass(p_str, expected_reply, 2.2f, 0);
    }

    uint32_t sleep_swr(int n_ripples = 40) {
        if (!plasticity || apical_trees.empty()) return 0;
        uint32_t done = 0;
        for (int r = 0; r < n_ripples; ++r) {
            auto& ac = apical_trees[rng.next_u32() % static_cast<uint32_t>(apical_trees.size())];
            stats.total_ticks++;
            if (ac.salience > 1.1f) {
                for (auto& [cid, w] : ac.post_cells) { integrate_event_lif(cid, 11.0f, stats.total_ticks, 0.0f); w = std::min(5.0f, w + 0.08f); }
            }
            done++; stats.swr_replays++;
        }
        return done;
    }

    bool save(const std::string& path) const {
        std::ofstream f(path, std::ios::binary); if (!f) return false;
        auto wp = [&](const auto& v) { f.write(reinterpret_cast<const char*>(&v), sizeof(v)); };
        wp(DLX7_MAGIC); wp(DLX7_VERSION); wp(stats); wp(rng.state);
        uint32_t C = static_cast<uint32_t>(columns.size()); wp(C);
        for (const auto& mc : columns) {
            uint32_t l = static_cast<uint32_t>(mc.word.size()); wp(l);
            f.write(mc.word.data(), l);
            wp(mc.freq);
            wp(mc.used_mask_d0[0]); wp(mc.used_mask_d0[1]);
            wp(mc.used_mask_d1[0]); wp(mc.used_mask_d1[1]);
        }
        uint32_t BC = static_cast<uint32_t>(basal_cell.size()); wp(BC);
        for (const auto& [k, vec] : basal_cell) {
            wp(k); uint32_t sz = static_cast<uint32_t>(vec.size()); wp(sz);
            for (const auto& [id, w] : vec) { wp(id); uint16_t qw = pack_w(w); wp(qw); }
        }
        uint32_t BW = static_cast<uint32_t>(basal_word.size()); wp(BW);
        for (const auto& [k, vec] : basal_word) {
            wp(k); uint32_t sz = static_cast<uint32_t>(vec.size()); wp(sz);
            for (const auto& [id, w] : vec) { wp(id); uint16_t qw = pack_w(w); wp(qw); }
        }
        uint32_t A = static_cast<uint32_t>(apical_trees.size()); wp(A);
        for (const auto& ac : apical_trees) {
            uint32_t pl = static_cast<uint32_t>(ac.pre_ids.size()); wp(pl);
            if (pl) f.write(reinterpret_cast<const char*>(ac.pre_ids.data()), pl * sizeof(uint32_t));
            uint32_t rl = static_cast<uint32_t>(ac.post_cells.size()); wp(rl);
            for (const auto& [id, w] : ac.post_cells) { wp(id); uint16_t qw = pack_w(w); wp(qw); }
            wp(ac.salience); wp(ac.domain);
        }
        return static_cast<bool>(f);
    }

    bool load(const std::string& path) {
        std::ifstream f(path, std::ios::binary); if (!f) return false;
        auto rp = [&](auto& v) { f.read(reinterpret_cast<char*>(&v), sizeof(v)); };
        uint32_t magic = 0, ver = 0; rp(magic); rp(ver);
        if (magic != DLX7_MAGIC || ver != DLX7_VERSION) return false;
        init_fresh();
        rp(stats); rp(rng.state);
        uint32_t C = 0; rp(C); if (C > MAX_COLUMNS) return false;
        columns.resize(C); word_to_id.clear(); word_to_id.reserve(C * 2);
        recruited_total = 0;
        for (uint32_t i = 0; i < C; ++i) {
            uint32_t l = 0; rp(l); if (l > 256) return false;
            columns[i].word.assign(l, '\0'); f.read(columns[i].word.data(), l);
            rp(columns[i].freq);
            rp(columns[i].used_mask_d0[0]); rp(columns[i].used_mask_d0[1]);
            rp(columns[i].used_mask_d1[0]); rp(columns[i].used_mask_d1[1]);
            recruited_total += __builtin_popcountll(columns[i].used_mask_d0[0])
                             + __builtin_popcountll(columns[i].used_mask_d0[1])
                             + __builtin_popcountll(columns[i].used_mask_d1[0])
                             + __builtin_popcountll(columns[i].used_mask_d1[1]);
            word_to_id[columns[i].word] = i;
        }
        uint32_t BC = 0; rp(BC); basal_cell.reserve(BC);
        for (uint32_t i = 0; i < BC; ++i) {
            uint32_t k = 0, sz = 0; rp(k); rp(sz);
            auto& v = basal_cell[k]; v.resize(sz);
            for (uint32_t j = 0; j < sz; ++j) { uint16_t qw = 0; rp(v[j].first); rp(qw); v[j].second = unpack_w(qw); }
        }
        uint32_t BW = 0; rp(BW); basal_word.reserve(BW);
        for (uint32_t i = 0; i < BW; ++i) {
            uint64_t k = 0; uint32_t sz = 0; rp(k); rp(sz);
            auto& v = basal_word[k]; v.resize(sz);
            for (uint32_t j = 0; j < sz; ++j) { uint16_t qw = 0; rp(v[j].first); rp(qw); v[j].second = unpack_w(qw); }
        }
        uint32_t A = 0; rp(A); apical_trees.resize(A);
        for (uint32_t i = 0; i < A; ++i) {
            auto& ac = apical_trees[i];
            uint32_t pl = 0, rl = 0; rp(pl); ac.pre_ids.resize(pl);
            if (pl) f.read(reinterpret_cast<char*>(ac.pre_ids.data()), pl * sizeof(uint32_t));
            rp(rl); ac.post_cells.resize(rl);
            for (uint32_t j = 0; j < rl; ++j) { uint16_t qw = 0; rp(ac.post_cells[j].first); rp(qw); ac.post_cells[j].second = unpack_w(qw); }
            rp(ac.salience); rp(ac.domain);
            for (uint32_t pid : ac.pre_ids) { auto& lst = pre_to_apical[pid]; if (lst.size() < 1200) lst.push_back(i); }
        }
        return static_cast<bool>(f);
    }
};

} // namespace dendritic
