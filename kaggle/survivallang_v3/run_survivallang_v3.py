import glob, os, shutil, subprocess, time

t0 = time.time()
print("=== KAGGLE HARDWARE CHECK (SURVIVALLANG v3 — 32-AGENT STRICT 4/4 + NE AROUSAL) ===", flush=True)
os.system("lscpu | grep -E 'Model name|CPU\\(s\\):'; free -h; df -h /kaggle/working /tmp")

pcx_hits = glob.glob("/kaggle/input/**/pccortex_v4.pcx4", recursive=True)
hpp_hits = glob.glob("/kaggle/input/**/pccortex_v4.hpp", recursive=True)
print("Found PCX4 model:", pcx_hits, flush=True)
print("Found PCX4 header:", hpp_hits, flush=True)
if not pcx_hits or not hpp_hits:
    raise FileNotFoundError("Could not locate pccortex_v4.pcx4 or pccortex_v4.hpp under /kaggle/input")

pcx_path = pcx_hits[0]
shutil.copyfile(hpp_hits[0], "/kaggle/working/pccortex_v4.hpp")

CPP_SRC = r'''#include "pccortex_v4.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <omp.h>
#include <string>
#include <unordered_set>
#include <vector>

using namespace pccortex;

namespace survival3 {

static constexpr int N_S0     = 8; // Varlik
static constexpr int N_S1     = 8; // Yon
static constexpr int N_S2     = 6; // Durum
static constexpr int N_S3     = 4; // Eylem
static constexpr int N_SENS   = N_S0 + N_S1 + N_S2 + N_S3; // 26
static constexpr int N_POS    = 4;
static constexpr int MAX_ACT  = 8;
static constexpr int LEX_SIZE = 1024;
static constexpr int N_POP    = 32; // 32 evolving agents = 33,024 real LIF neurons!
static constexpr float CLARITY_MIN = 0.62f; // Tight semantic clarity gate on PCX4 ears
static constexpr uint32_t SLX3_MAGIC   = 0x534C5833u;
static constexpr uint32_t SLX3_VERSION = 3u;

static const std::array<std::string, N_S0> S0_WORDS = {"yemek", "su", "tehlike", "sürü", "ateş", "fırtına", "yaralı", "sığınak"};
static const std::array<std::string, N_S1> S1_WORDS = {"sol", "sağ", "ileri", "geri", "kuzey", "güney", "doğu", "batı"};
static const std::array<std::string, N_S2> S2_WORDS = {"yakın", "uzak", "acil", "büyük", "küçük", "sessiz"};
static const std::array<std::string, N_S3> S3_WORDS = {"kaç", "gel", "bekle", "yardım"};

static constexpr int SLOT_OFF[N_POS] = {0, N_S0, N_S0 + N_S1, N_S0 + N_S1 + N_S2};
static constexpr int SLOT_CNT[N_POS] = {N_S0, N_S1, N_S2, N_S3};

inline const std::string& slot_word(int head, int idx) {
    static const std::string unk = "?";
    if (idx < 0 || idx >= SLOT_CNT[head]) return unk;
    if (head == 0) return S0_WORDS[idx];
    if (head == 1) return S1_WORDS[idx];
    if (head == 2) return S2_WORDS[idx];
    return S3_WORDS[idx];
}

struct Situation {
    int s[N_POS];
};

inline std::string sit_label(const Situation& sit) {
    return slot_word(0, sit.s[0]) + " " + slot_word(1, sit.s[1]) + " "
         + slot_word(2, sit.s[2]) + " " + slot_word(3, sit.s[3]);
}

inline std::string act_label(const std::array<int, N_POS>& acts) {
    return slot_word(0, acts[0]) + " " + slot_word(1, acts[1]) + " "
         + slot_word(2, acts[2]) + " " + slot_word(3, acts[3]);
}

struct LifCell {
    float    v_mem      = -70.0f;
    uint64_t last_tick  = 0;
    uint64_t refr_until = 0;
};

struct LifBank {
    static constexpr float V_REST  = -70.0f;
    static constexpr float V_RESET = -75.0f;
    static constexpr float V_TH0   = -60.0f;
    static constexpr float TAU_INV =  0.28f;

    std::vector<LifCell> cells;
    std::vector<std::pair<float, int>> cands_buf;
    uint64_t total_ticks  = 0;
    uint64_t total_spikes = 0;

    explicit LifBank(size_t n = 0) : cells(n), cands_buf(n) {}

    inline bool integrate(size_t id, float input_curr, uint64_t now_tick, float noise = 0.0f) {
        auto& st = cells[id];
        if (now_tick < st.refr_until) return false;
        uint64_t dt = (now_tick > st.last_tick) ? (now_tick - st.last_tick) : 1u;
        float decay = (dt >= 20) ? 0.0f : std::exp(-TAU_INV * static_cast<float>(dt));
        float vm = V_REST + (st.v_mem - V_REST) * decay + input_curr + noise;
        st.last_tick = now_tick;
        if (vm >= V_TH0) {
            st.v_mem = V_RESET;
            st.refr_until = now_tick + 1u;
            total_spikes++;
            return true;
        }
        st.v_mem = std::max(-85.0f, vm);
        return false;
    }

    uint64_t run_zero_drive_audit(int ticks = 50) {
        uint64_t s0 = total_spikes;
        for (int t = 0; t < ticks; ++t) {
            total_ticks++;
            for (size_t i = 0; i < cells.size(); ++i) integrate(i, 0.0f, total_ticks, 0.0f);
        }
        return total_spikes - s0;
    }

    int compete_5tick(const std::vector<float>& scores, int n, int top_k, float noise_std,
                      FastRng& rng, uint64_t& spk_out) {
        int K = std::min(top_k, n);
        for (int i = 0; i < n; ++i) cands_buf[i] = {scores[i], i};
        std::partial_sort(cands_buf.begin(), cands_buf.begin() + K, cands_buf.begin() + n,
                          [](const auto& a, const auto& b) { return a.first > b.first; });

        float s_hi = cands_buf[0].first;
        float s_lo = cands_buf[K - 1].first;
        float span = std::max(0.20f, s_hi - s_lo);

        int spk_cnt[16] = {};
        for (int i = 0; i < K; ++i) {
            int id = cands_buf[i].second;
            cells[id].v_mem = V_REST;
            cells[id].refr_until = 0;
        }
        uint64_t s0 = total_spikes;
        for (int t = 0; t < 5; ++t) {
            total_ticks++;
            float inhib = 0.0f;
            for (int i = 0; i < K; ++i) {
                float norm_s = (cands_buf[i].first - s_lo) / span;
                float drv = 3.0f + 8.0f * norm_s - inhib;
                float nv = (noise_std > 1e-4f) ? (rng.fast_normal01() * noise_std) : 0.0f;
                if (integrate(cands_buf[i].second, drv, total_ticks, nv)) {
                    spk_cnt[i]++;
                    inhib += 0.90f;
                }
            }
        }
        spk_out += (total_spikes - s0);
        int best_i = 0;
        for (int i = 1; i < K; ++i) {
            if (spk_cnt[i] > spk_cnt[best_i] ||
                (spk_cnt[i] == spk_cnt[best_i] && cands_buf[i].first > cands_buf[best_i].first)) {
                best_i = i;
            }
        }
        return cands_buf[best_i].second;
    }
};

struct SurvivalLexicon {
    std::vector<std::string> words;
    std::vector<uint32_t>    vocab_ids;
    std::vector<std::array<float, N_SEM>> vecs;
    std::array<std::array<float, N_SEM>, N_SENS> concept_vecs;
    std::array<uint32_t, N_SENS> target_vocab_ids;
    // Clarity-gated PCX4 Tribe perception table
    std::array<std::vector<int>, N_POS>   tribe_map;
    std::array<std::vector<float>, N_POS> tribe_sim;
};

static bool build_lexicon(const PredictiveCodingCortex& brain, SurvivalLexicon& lex, uint64_t seed = 20261231u) {
    std::vector<std::string> targets;
    targets.reserve(N_SENS);
    for (const auto& w : S0_WORDS) targets.push_back(w);
    for (const auto& w : S1_WORDS) targets.push_back(w);
    for (const auto& w : S2_WORDS) targets.push_back(w);
    for (const auto& w : S3_WORDS) targets.push_back(w);

    std::unordered_set<std::string> used;
    int missing = 0;
    for (size_t i = 0; i < targets.size(); ++i) {
        uint32_t id = brain.find_word(targets[i]);
        if (id == UINT32_MAX) {
            std::printf("  [MISSING] %s\n", targets[i].c_str());
            missing++;
        }
        lex.target_vocab_ids[i] = id;
        used.insert(tr_lower(targets[i]));
        brain.encode_word(targets[i], lex.concept_vecs[i].data());
    }
    std::printf("[Lexicon] 26 target words checked -> missing=%d\n", missing);
    if (missing > 0) return false;

    std::vector<std::pair<std::string, uint32_t>> raw_lex;
    raw_lex.reserve(LEX_SIZE);
    for (const auto& w : targets) raw_lex.emplace_back(w, brain.find_word(w));

    std::vector<std::pair<uint32_t, uint32_t>> by_freq;
    by_freq.reserve(brain.vocab.size());
    for (uint32_t i = 2; i < brain.vocab.size(); ++i) {
        const auto& w = brain.vocab[i];
        if (used.count(w)) continue;
        if (utf8_to_cps(w).size() < 2) continue;
        by_freq.emplace_back(brain.vocab_freq[i], i);
    }
    std::sort(by_freq.begin(), by_freq.end(),
              [](const auto& a, const auto& b) { return a.first > b.first; });

    for (size_t k = 40; k < by_freq.size() && raw_lex.size() < LEX_SIZE; ++k) {
        uint32_t id = by_freq[k].second;
        raw_lex.emplace_back(brain.vocab[id], id);
    }

    FastRng rng(seed);
    for (size_t i = raw_lex.size() - 1; i > 0; --i) {
        size_t j = rng.next_u32() % (i + 1);
        std::swap(raw_lex[i], raw_lex[j]);
    }

    lex.words.resize(raw_lex.size());
    lex.vocab_ids.resize(raw_lex.size());
    lex.vecs.resize(raw_lex.size());
    for (size_t i = 0; i < raw_lex.size(); ++i) {
        lex.words[i] = raw_lex[i].first;
        lex.vocab_ids[i] = raw_lex[i].second;
        std::memcpy(lex.vecs[i].data(),
                    &brain.w_in[static_cast<size_t>(raw_lex[i].second) * N_SEM],
                    N_SEM * sizeof(float));
    }

    for (int pos = 0; pos < N_POS; ++pos) {
        lex.tribe_map[pos].assign(LEX_SIZE, -1);
        lex.tribe_sim[pos].assign(LEX_SIZE, 0.0f);
        int clear_cnt = 0;
        for (int w = 0; w < LEX_SIZE; ++w) {
            const float* wv = lex.vecs[w].data();
            int best = -1;
            float best_sim = -1e9f;
            for (int c = 0; c < SLOT_CNT[pos]; ++c) {
                float sim = vec_dot(wv, lex.concept_vecs[SLOT_OFF[pos] + c].data(), N_SEM);
                if (sim > best_sim) { best_sim = sim; best = c; }
            }
            lex.tribe_sim[pos][w] = std::clamp(best_sim, 0.0f, 1.0f);
            if (best_sim >= CLARITY_MIN) {
                lex.tribe_map[pos][w] = best;
                clear_cnt++;
            }
        }
        std::printf("  [Tribe Ear slot %d] clear words (cos>=%.2f) = %d / %d\n",
                    pos, CLARITY_MIN, clear_cnt, LEX_SIZE);
    }
    return true;
}

struct SurvivalAgent {
    std::vector<float> w_spk; // 4 * 26 * 1024
    std::vector<float> w_lis; // 4 * 4 * 1024 * 8

    LifBank motor_lif;
    LifBank action_lif;
    std::vector<float> spk_scores;
    std::vector<float> lis_scores;

    float energy     = 50.0f;
    float baseline   = 0.0f;
    float exact4_ema = 0.0f; // Drives biological NE arousal!
    int   survivals  = 0;
    int   deaths     = 0;
    float gen_fit    = 0.0f;

    SurvivalAgent()
        : w_spk(static_cast<size_t>(N_POS) * N_SENS * LEX_SIZE, 0.0f),
          w_lis(static_cast<size_t>(N_POS) * N_POS * LEX_SIZE * MAX_ACT, 0.0f),
          motor_lif(LEX_SIZE),
          action_lif(MAX_ACT),
          spk_scores(LEX_SIZE, 0.0f),
          lis_scores(MAX_ACT, 0.0f) {}

    inline float& spk_w(int pos, int s_idx, int w_id) {
        return w_spk[(static_cast<size_t>(pos) * N_SENS + s_idx) * LEX_SIZE + w_id];
    }
    inline float spk_w(int pos, int s_idx, int w_id) const {
        return w_spk[(static_cast<size_t>(pos) * N_SENS + s_idx) * LEX_SIZE + w_id];
    }
    inline float& lis_w(int head, int pos, int w_id, int act) {
        return w_lis[((static_cast<size_t>(head) * N_POS + pos) * LEX_SIZE + w_id) * MAX_ACT + act];
    }
    inline float lis_w(int head, int pos, int w_id, int act) const {
        return w_lis[((static_cast<size_t>(head) * N_POS + pos) * LEX_SIZE + w_id) * MAX_ACT + act];
    }

    inline float ne_arousal() const {
        return std::clamp(1.0f - exact4_ema, 0.05f, 1.0f);
    }

    inline std::array<int, N_POS> speak(const Situation& sit, float explore_std, bool allow_eps,
                                        float eps_prob, FastRng& rng, uint64_t& spk_out) {
        int sa[N_POS];
        for (int p = 0; p < N_POS; ++p) sa[p] = SLOT_OFF[p] + sit.s[p];
        std::array<int, N_POS> utt = {};
        for (int pos = 0; pos < N_POS; ++pos) {
            if (allow_eps && rng.fast_uniform01() < eps_prob) {
                utt[pos] = static_cast<int>(rng.next_u32() % LEX_SIZE);
                continue;
            }
            const float* r0 = &w_spk[(static_cast<size_t>(pos) * N_SENS + sa[0]) * LEX_SIZE];
            const float* r1 = &w_spk[(static_cast<size_t>(pos) * N_SENS + sa[1]) * LEX_SIZE];
            const float* r2 = &w_spk[(static_cast<size_t>(pos) * N_SENS + sa[2]) * LEX_SIZE];
            const float* r3 = &w_spk[(static_cast<size_t>(pos) * N_SENS + sa[3]) * LEX_SIZE];
            if (explore_std > 1e-4f) {
                for (int w = 0; w < LEX_SIZE; ++w)
                    spk_scores[w] = r0[w] + r1[w] + r2[w] + r3[w] + rng.fast_normal01() * explore_std;
            } else {
                for (int w = 0; w < LEX_SIZE; ++w)
                    spk_scores[w] = r0[w] + r1[w] + r2[w] + r3[w];
            }
            utt[pos] = motor_lif.compete_5tick(spk_scores, LEX_SIZE, 16, explore_std * 0.5f, rng, spk_out);
        }
        return utt;
    }

    inline std::array<int, N_POS> listen_plastic(const std::array<int, N_POS>& utt, float explore_std,
                                                 bool allow_eps, float eps_prob, FastRng& rng, uint64_t& spk_out) {
        std::array<int, N_POS> acts = {};
        for (int head = 0; head < N_POS; ++head) {
            int n_act = SLOT_CNT[head];
            if (allow_eps && rng.fast_uniform01() < eps_prob) {
                acts[head] = static_cast<int>(rng.next_u32() % n_act);
                continue;
            }
            for (int a = 0; a < n_act; ++a) {
                float drv = 0.0f;
                for (int pos = 0; pos < N_POS; ++pos) drv += lis_w(head, pos, utt[pos], a);
                if (explore_std > 1e-4f) drv += rng.fast_normal01() * explore_std;
                lis_scores[a] = drv;
            }
            acts[head] = action_lif.compete_5tick(lis_scores, n_act, n_act, explore_std * 0.5f, rng, spk_out);
        }
        return acts;
    }

    inline void update_speaker_rstdp(const Situation& sit, const std::array<int, N_POS>& utt,
                                     float rpe, float lr) {
        float delta = lr * rpe;
        for (int pos = 0; pos < N_POS; ++pos) {
            int w = utt[pos];
            for (int p = 0; p < N_POS; ++p) {
                float& wt = spk_w(pos, SLOT_OFF[p] + sit.s[p], w);
                wt = std::clamp(wt * 0.9996f + delta, -4.0f, 4.0f);
            }
        }
    }

    inline void update_listener_rstdp(const std::array<int, N_POS>& utt, const std::array<int, N_POS>& acts,
                                      float rpe, float lr) {
        float delta = lr * rpe;
        for (int head = 0; head < N_POS; ++head) {
            int a = acts[head];
            for (int pos = 0; pos < N_POS; ++pos) {
                float& wt = lis_w(head, pos, utt[pos], a);
                wt = std::clamp(wt * 0.9996f + delta, -4.0f, 4.0f);
            }
        }
    }

    inline void update_energy(int hits, bool has_rep) {
        if (hits == 4)      { energy += 12.0f; survivals++; }
        else if (hits == 3) { energy -= 1.0f; }
        else if (hits == 2) { energy -= 3.5f; }
        else if (hits == 1) { energy -= 6.0f; }
        else                { energy -= 9.0f; }
        if (has_rep) energy -= 1.5f;
        if (energy > 100.0f) energy = 100.0f;
        if (energy <= 0.0f)  { deaths++; energy = 50.0f; }
        exact4_ema = 0.995f * exact4_ema + 0.005f * (hits == 4 ? 1.0f : 0.0f);
    }

    void mutate_from(const SurvivalAgent& parent, FastRng& rng, float mut_std = 0.025f, bool include_lis = true) {
        for (size_t i = 0; i < w_spk.size(); ++i)
            w_spk[i] = std::clamp(parent.w_spk[i] + rng.fast_normal01() * mut_std, -4.0f, 4.0f);
        if (include_lis) {
            for (size_t i = 0; i < w_lis.size(); ++i)
                w_lis[i] = std::clamp(parent.w_lis[i] + rng.fast_normal01() * mut_std, -4.0f, 4.0f);
        }
        energy = 50.0f;
        baseline = parent.baseline * 0.5f;
        exact4_ema = parent.exact4_ema * 0.5f;
    }
};

inline bool has_repeat(const std::array<int, N_POS>& utt) {
    for (int i = 0; i < N_POS; ++i)
        for (int j = i + 1; j < N_POS; ++j)
            if (utt[i] == utt[j]) return true;
    return false;
}

inline int count_hits(const Situation& sit, const std::array<int, N_POS>& acts) {
    int h = 0;
    for (int p = 0; p < N_POS; ++p) if (acts[p] == sit.s[p]) h++;
    return h;
}

// Childhood-to-Adult Strict 4/4 Survival Reward (breaks v2's 3/4 shortcut trap!)
inline float survival_reward(int hits, bool rep, float avg_clarity, bool adult_phase) {
    float r = 0.0f;
    if (!adult_phase) {
        if (hits == 4)      r =  2.50f + 0.80f * avg_clarity;
        else if (hits == 3) r =  0.20f;
        else if (hits == 2) r =  0.02f;
        else if (hits == 1) r = -0.30f;
        else                r = -0.80f;
    } else {
        if (hits == 4)      r =  2.50f + 1.00f * avg_clarity;
        else if (hits == 3) r = -0.15f;
        else if (hits == 2) r = -0.45f;
        else if (hits == 1) r = -0.75f;
        else                r = -1.00f;
    }
    if (rep) r -= 0.30f;
    return r;
}

inline std::array<int, N_POS> listen_tribe(const SurvivalLexicon& lex, const std::array<int, N_POS>& utt, float& avg_clarity) {
    avg_clarity = 0.25f * (lex.tribe_sim[0][utt[0]] + lex.tribe_sim[1][utt[1]]
                         + lex.tribe_sim[2][utt[2]] + lex.tribe_sim[3][utt[3]]);
    return {lex.tribe_map[0][utt[0]], lex.tribe_map[1][utt[1]],
            lex.tribe_map[2][utt[2]], lex.tribe_map[3][utt[3]]};
}

struct EvalStats {
    float exact4_pct  = 0.0f;
    float ge3_pct     = 0.0f;
    float slot_pct    = 0.0f;
    float avg_clarity = 0.0f;
};

static EvalStats eval_pair(SurvivalAgent& spk, SurvivalAgent& lis,
                           const std::vector<Situation>& sits, bool reverse_order, FastRng& rng) {
    int e4 = 0, g3 = 0, sh = 0;
    uint64_t ds = 0;
    for (const auto& s : sits) {
        auto utt = spk.speak(s, 0.0f, false, 0.0f, rng, ds);
        if (reverse_order) { std::swap(utt[0], utt[3]); std::swap(utt[1], utt[2]); }
        auto acts = lis.listen_plastic(utt, 0.0f, false, 0.0f, rng, ds);
        int h = count_hits(s, acts);
        if (h == 4) e4++;
        if (h >= 3) g3++;
        sh += h;
    }
    float d = std::max(1.0f, static_cast<float>(sits.size()));
    return {100.0f * e4 / d, 100.0f * g3 / d, 100.0f * sh / (4.0f * d), 0.0f};
}

static EvalStats eval_tribe(SurvivalAgent& spk, const SurvivalLexicon& lex,
                            const std::vector<Situation>& sits, bool reverse_order, FastRng& rng) {
    int e4 = 0, g3 = 0, sh = 0;
    double cl_sum = 0.0;
    uint64_t ds = 0;
    for (const auto& s : sits) {
        auto utt = spk.speak(s, 0.0f, false, 0.0f, rng, ds);
        if (reverse_order) { std::swap(utt[0], utt[3]); std::swap(utt[1], utt[2]); }
        float cl = 0.0f;
        auto acts = listen_tribe(lex, utt, cl);
        cl_sum += cl;
        int h = count_hits(s, acts);
        if (h == 4) e4++;
        if (h >= 3) g3++;
        sh += h;
    }
    float d = std::max(1.0f, static_cast<float>(sits.size()));
    return {100.0f * e4 / d, 100.0f * g3 / d, 100.0f * sh / (4.0f * d), static_cast<float>(cl_sum / d)};
}

static bool save_slx3(const std::string& path, const SurvivalLexicon& lex, const SurvivalAgent& best) {
    std::ofstream f(path, std::ios::binary); if (!f) return false;
    auto wp = [&](const auto& v) { f.write(reinterpret_cast<const char*>(&v), sizeof(v)); };
    uint32_t np = N_POS, ns = N_SENS, lx = LEX_SIZE;
    wp(SLX3_MAGIC); wp(SLX3_VERSION); wp(np); wp(ns); wp(lx);
    for (uint32_t i = 0; i < lx; ++i) {
        uint32_t l = static_cast<uint32_t>(lex.words[i].size()); wp(l);
        f.write(lex.words[i].data(), l);
        wp(lex.vocab_ids[i]);
    }
    f.write(reinterpret_cast<const char*>(best.w_spk.data()), best.w_spk.size() * sizeof(float));
    return static_cast<bool>(f);
}

} // namespace survival3

int main(int argc, char** argv) {
    using namespace survival3;
    auto t0 = std::chrono::steady_clock::now();
    std::string model_path = (argc > 1) ? argv[1] : "pccortex_v4.pcx4";

    std::printf("=========================================================================\n");
    std::printf("  SURVIVALLANG v3 — 32-AGENT EVOLVING TRIBE (STRICT 4/4 + NE AROUSAL)\n");
    std::printf("  (4-Slot 1,536 Worlds | 1,024 Turkish Words | %d Real LIF Neurons)\n",
                N_POP * (LEX_SIZE + MAX_ACT));
    std::printf("  (ZERO Backprop | ZERO Q->A | PCX4 Clarity>=%.2f | OpenMP=%d)\n",
                CLARITY_MIN, omp_get_max_threads());
    std::printf("=========================================================================\n");

    PredictiveCodingCortex brain;
    if (!brain.load(model_path)) {
        std::printf("[ERROR] Failed to load %s\n", model_path.c_str());
        return 1;
    }
    std::printf("[Loaded] %s (V=%zu | N_SEM=%u)\n", model_path.c_str(), brain.vocab_size(), N_SEM);

    SurvivalLexicon lex;
    if (!build_lexicon(brain, lex)) return 1;

    std::vector<Situation> train_sits, held_sits;
    for (int a = 0; a < N_S0; ++a)
        for (int b = 0; b < N_S1; ++b)
            for (int c = 0; c < N_S2; ++c)
                for (int d = 0; d < N_S3; ++d) {
                    Situation sit{{a, b, c, d}};
                    if ((a + b + c + d) % 4 == 0) held_sits.push_back(sit);
                    else train_sits.push_back(sit);
                }
    std::printf("[World Split] Total=%zu | Train=%zu | Zero-Overlap Held-Out=%zu\n",
                train_sits.size() + held_sits.size(), train_sits.size(), held_sits.size());

    // Audit 1: Zero-Drive 50-tick LIF Audit across ALL 32 agents (33,024 LIF neurons)
    {
        std::vector<SurvivalAgent> pop(N_POP);
        uint64_t z_tot = 0;
        for (auto& ag : pop) {
            z_tot += ag.motor_lif.run_zero_drive_audit(50);
            z_tot += ag.action_lif.run_zero_drive_audit(50);
        }
        std::printf("\n[Audit 1] Zero-Drive 50 ticks (%d LIF neurons): %llu spikes [%s]\n\n",
                    N_POP * (LEX_SIZE + MAX_ACT), static_cast<unsigned long long>(z_tot),
                    z_tot == 0 ? "PASS" : "FAIL");
    }

    // ------------------------------------------------------------------------
    // EXPERIMENT 1: 32 Blank Plastic Agents — Emergent Strict 4/4 Language
    //               160 generations x 16,000 tribe episodes = 2,560,000 ep
    // ------------------------------------------------------------------------
    std::printf("=== EXPERIMENT 1: SAF ORTAYA CIKIS (32 Agents, 160 gen x 16,000 ep = 2,560,000 ep) ===\n");
    {
        std::vector<SurvivalAgent> pop(N_POP);
        FastRng mrng(2026301u);
        const int GENS = 160;
        const int CHILD_GENS = 24; // first 15%
        const int ROUNDS_PER_GEN = 1000; // 1000 rounds x 16 disjoint pairs = 16,000 ep/gen
        uint64_t total_spikes = 0;

        for (int gen = 0; gen <= GENS; ++gen) {
            if (gen == 0 || gen == 25 || gen == 60 || gen == 100 || gen == 130 || gen == GENS) {
                auto tr = eval_pair(pop[0], pop[1], train_sits, false, mrng);
                auto ho = eval_pair(pop[0], pop[1], held_sits, false, mrng);
                std::printf("  [Gen %3d%s] Train: 4/4=%5.1f%% >=3/4=%5.1f%% Slot=%5.1f%% | Held-Out(384): 4/4=%5.1f%% >=3/4=%5.1f%% Slot=%5.1f%% | NE=%.2f | elapsed=%.1fs\n",
                            gen, (gen < CHILD_GENS ? " C" : " A"),
                            tr.exact4_pct, tr.ge3_pct, tr.slot_pct,
                            ho.exact4_pct, ho.ge3_pct, ho.slot_pct,
                            pop[0].ne_arousal(),
                            std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
            }
            if (gen == GENS) break;

            bool adult = (gen >= CHILD_GENS);
            float frac = static_cast<float>(gen) / static_cast<float>(GENS);
            float base_explore = 0.85f * (1.0f - 0.65f * frac) + 0.12f;
            float base_eps     = 0.30f * (1.0f - 0.70f * frac) + 0.04f;
            float lr           = 0.22f * (1.0f - 0.50f * frac);

            for (int blk = 0; blk < 10; ++blk) {
                std::array<int, N_POP> perm;
                for (int i = 0; i < N_POP; ++i) perm[i] = i;
                for (int i = N_POP - 1; i > 0; --i) std::swap(perm[i], perm[mrng.next_u32() % (i + 1)]);
                int r_blk = ROUNDS_PER_GEN / 10;
                uint64_t blk_spk = 0;

                #pragma omp parallel for reduction(+:blk_spk) schedule(static)
                for (int p_i = 0; p_i < N_POP / 2; ++p_i) {
                    int ia = perm[p_i * 2];
                    int ib = perm[p_i * 2 + 1];
                    FastRng trng(2026301u + static_cast<uint64_t>(gen) * 10007u + static_cast<uint64_t>(blk) * 997u + static_cast<uint64_t>(p_i) * 131u);
                    uint64_t local_spk = 0;
                    for (int r = 0; r < r_blk; ++r) {
                        bool a_spk = ((r & 1) == 0);
                        SurvivalAgent& spk = a_spk ? pop[ia] : pop[ib];
                        SurvivalAgent& lis = a_spk ? pop[ib] : pop[ia];
                        float ne_s = spk.ne_arousal();
                        float ne_l = lis.ne_arousal();
                        const auto& s = train_sits[trng.next_u32() % train_sits.size()];
                        auto utt  = spk.speak(s, base_explore * (0.25f + 0.75f * ne_s), true,
                                              base_eps * (0.15f + 0.85f * ne_s), trng, local_spk);
                        auto acts = lis.listen_plastic(utt, base_explore * 0.6f * (0.25f + 0.75f * ne_l), true,
                                                       base_eps * 0.5f * (0.15f + 0.85f * ne_l), trng, local_spk);
                        int hits  = count_hits(s, acts);
                        bool rep  = has_repeat(utt);
                        float rw  = survival_reward(hits, rep, 0.0f, adult);
                        float rpe_s = rw - spk.baseline;
                        float rpe_l = rw - lis.baseline;
                        spk.baseline = 0.99f * spk.baseline + 0.01f * rw;
                        lis.baseline = 0.99f * lis.baseline + 0.01f * rw;
                        spk.update_speaker_rstdp(s, utt, rpe_s, lr);
                        lis.update_listener_rstdp(utt, acts, rpe_l, lr);
                        spk.update_energy(hits, rep);
                        lis.update_energy(hits, rep);
                    }
                    blk_spk += local_spk;
                }
                total_spikes += blk_spk;
            }

            std::vector<int> rank(N_POP);
            for (int i = 0; i < N_POP; ++i) {
                rank[i] = i;
                pop[i].gen_fit = static_cast<float>(pop[i].survivals) * 15.0f + pop[i].energy;
            }
            std::sort(rank.begin(), rank.end(), [&](int a, int b) { return pop[a].gen_fit > pop[b].gen_fit; });
            if (gen < GENS - 1) {
                for (int k = 0; k < 8; ++k) {
                    pop[rank[N_POP - 1 - k]].mutate_from(pop[rank[k]], mrng, 0.025f, true);
                }
                for (auto& ag : pop) ag.survivals = 0;
            }
            if (rank[0] != 0) std::swap(pop[0], pop[rank[0]]);
            int r1 = rank[1];
            if (r1 == 0) r1 = rank[0];
            if (r1 != 1) std::swap(pop[1], pop[r1]);
        }

        auto ho_ok  = eval_pair(pop[0], pop[1], held_sits, false, mrng);
        auto ho_rev = eval_pair(pop[0], pop[1], held_sits, true, mrng);
        std::printf("  [Order Sensitivity Held-Out(384)] Normal 4/4=%.1f%% vs Reversed(w3 w2 w1 w0) 4/4=%.1f%% | LIF spikes=%llu\n",
                    ho_ok.exact4_pct, ho_rev.exact4_pct, static_cast<unsigned long long>(total_spikes));
        std::printf("  [10 Verbatim Emergent 4-Word Utterances on UNSEEN Held-Out Situations]:\n");
        uint64_t ds = 0;
        for (size_t i = 0; i < 10 && i < held_sits.size(); ++i) {
            const auto& s = held_sits[(i * 37) % held_sits.size()];
            auto utt  = pop[0].speak(s, 0.0f, false, 0.0f, mrng, ds);
            auto acts = pop[1].listen_plastic(utt, 0.0f, false, 0.0f, mrng, ds);
            std::string u_str = lex.words[utt[0]] + " " + lex.words[utt[1]] + " " + lex.words[utt[2]] + " " + lex.words[utt[3]];
            std::printf("    %-28s -> %-36s -> %-28s (%d/4)\n",
                        sit_label(s).c_str(), u_str.c_str(), act_label(acts).c_str(), count_hits(s, acts));
        }
    }

    std::printf("\n");

    // ------------------------------------------------------------------------
    // EXPERIMENT 2: 32 Blank Plastic Speakers vs Clarity>=0.62 PCX4 Turkish Tribe
    //               180 generations x 32 agents x 2,000 ep = 11,520,000 ep!
    // ------------------------------------------------------------------------
    std::printf("=== EXPERIMENT 2: SURUYE UYUM (32 Agents x 180 gen x 2,000 ep = 11,520,000 ep) ===\n");
    {
        std::vector<SurvivalAgent> pop(N_POP);
        FastRng mrng(2026402u);
        const int GENS = 180;
        const int CHILD_GENS = 27; // first 15%
        const int EP_PER_AGENT = 2000;
        uint64_t total_spikes = 0;
        int best_idx = 0;

        for (int gen = 0; gen <= GENS; ++gen) {
            if (gen == 0 || gen == 25 || gen == 60 || gen == 100 || gen == 140 || gen == GENS) {
                auto tr = eval_tribe(pop[best_idx], lex, train_sits, false, mrng);
                auto ho = eval_tribe(pop[best_idx], lex, held_sits, false, mrng);
                std::printf("  [Gen %3d%s] Best=%2d | Train: 4/4=%5.1f%% >=3/4=%5.1f%% Slot=%5.1f%% | Held-Out(384): 4/4=%5.1f%% >=3/4=%5.1f%% Slot=%5.1f%% | Cl=%.2f NE=%.2f E=%.1f D=%d | elapsed=%.1fs\n",
                            gen, (gen < CHILD_GENS ? " C" : " A"), best_idx,
                            tr.exact4_pct, tr.ge3_pct, tr.slot_pct,
                            ho.exact4_pct, ho.ge3_pct, ho.slot_pct,
                            ho.avg_clarity, pop[best_idx].ne_arousal(),
                            pop[best_idx].energy, pop[best_idx].deaths,
                            std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
            }
            if (gen == GENS) break;

            bool adult = (gen >= CHILD_GENS);
            float frac = static_cast<float>(gen) / static_cast<float>(GENS);
            float base_explore = 0.85f * (1.0f - 0.65f * frac) + 0.12f;
            float base_eps     = 0.30f * (1.0f - 0.70f * frac) + 0.04f;
            float lr           = 0.24f * (1.0f - 0.50f * frac);

            uint64_t gen_spk = 0;
            #pragma omp parallel for reduction(+:gen_spk) schedule(static)
            for (int i = 0; i < N_POP; ++i) {
                FastRng trng(2026402u + static_cast<uint64_t>(gen) * 10007u + static_cast<uint64_t>(i) * 997u);
                uint64_t local_spk = 0;
                SurvivalAgent& ag = pop[i];
                for (int ep = 0; ep < EP_PER_AGENT; ++ep) {
                    float ne = ag.ne_arousal();
                    const auto& s = train_sits[trng.next_u32() % train_sits.size()];
                    auto utt  = ag.speak(s, base_explore * (0.25f + 0.75f * ne), true,
                                         base_eps * (0.15f + 0.85f * ne), trng, local_spk);
                    float cl = 0.0f;
                    auto acts = listen_tribe(lex, utt, cl);
                    int hits  = count_hits(s, acts);
                    bool rep  = has_repeat(utt);
                    float rw  = survival_reward(hits, rep, cl, adult);
                    float rpe = rw - ag.baseline;
                    ag.baseline = 0.99f * ag.baseline + 0.01f * rw;
                    ag.update_speaker_rstdp(s, utt, rpe, lr);
                    ag.update_energy(hits, rep);
                }
                gen_spk += local_spk;
            }
            total_spikes += gen_spk;

            #pragma omp parallel for schedule(static)
            for (int i = 0; i < N_POP; ++i) {
                FastRng erng(9991u + i);
                auto st = eval_tribe(pop[i], lex, train_sits, false, erng);
                pop[i].gen_fit = st.exact4_pct * 3.0f + st.slot_pct + 0.1f * pop[i].energy;
            }
            std::vector<int> rank(N_POP);
            for (int i = 0; i < N_POP; ++i) rank[i] = i;
            std::sort(rank.begin(), rank.end(), [&](int a, int b) { return pop[a].gen_fit > pop[b].gen_fit; });
            best_idx = rank[0];
            if (gen < GENS - 1) {
                for (int k = 0; k < 8; ++k) {
                    pop[rank[N_POP - 1 - k]].mutate_from(pop[rank[k]], mrng, 0.025f, false);
                }
            }
        }

        auto ho_ok  = eval_tribe(pop[best_idx], lex, held_sits, false, mrng);
        auto ho_rev = eval_tribe(pop[best_idx], lex, held_sits, true, mrng);
        std::printf("  [Order Sensitivity Held-Out(384)] Normal 4/4=%.1f%% vs Reversed(w3 w2 w1 w0) 4/4=%.1f%% | LIF spikes=%llu\n",
                    ho_ok.exact4_pct, ho_rev.exact4_pct, static_cast<unsigned long long>(total_spikes));

        // Exact-Turkish-word match diagnostics across all 384 unseen held-out situations
        int exact_slot[N_POS] = {};
        int exact_all4 = 0;
        uint64_t ds = 0;
        for (const auto& s : held_sits) {
            auto utt = pop[best_idx].speak(s, 0.0f, false, 0.0f, mrng, ds);
            int m = 0;
            for (int p = 0; p < N_POS; ++p) {
                if (lex.vocab_ids[utt[p]] == lex.target_vocab_ids[SLOT_OFF[p] + s.s[p]]) {
                    exact_slot[p]++;
                    m++;
                }
            }
            if (m == 4) exact_all4++;
        }
        float hd = static_cast<float>(held_sits.size());
        std::printf("  [Exact Turkish Word Match on Held-Out(384)] s0=%.1f%% s1=%.1f%% s2=%.1f%% s3=%.1f%% | Exact 4/4 Turkish=%.1f%%\n",
                    100.0f * exact_slot[0] / hd, 100.0f * exact_slot[1] / hd,
                    100.0f * exact_slot[2] / hd, 100.0f * exact_slot[3] / hd,
                    100.0f * exact_all4 / hd);

        std::printf("  [20 Verbatim 4-Word Turkish Utterances on UNSEEN Held-Out Situations]:\n");
        for (int i = 0; i < 20; ++i) {
            const auto& s = held_sits[(i * 19) % held_sits.size()];
            auto utt = pop[best_idx].speak(s, 0.0f, false, 0.0f, mrng, ds);
            float cl = 0.0f;
            auto acts = listen_tribe(lex, utt, cl);
            std::string u_str = lex.words[utt[0]] + " " + lex.words[utt[1]] + " " + lex.words[utt[2]] + " " + lex.words[utt[3]];
            std::printf("    %-28s -> %-36s -> %-28s (%d/4, cl=%.2f)\n",
                        sit_label(s).c_str(), u_str.c_str(), act_label(acts).c_str(), count_hits(s, acts), cl);
        }

        bool saved = save_slx3("/kaggle/working/survivallang_v3.slx3", lex, pop[best_idx]);
        std::ifstream fs("/kaggle/working/survivallang_v3.slx3", std::ios::binary | std::ios::ate);
        double kb = fs ? (static_cast<double>(fs.tellg()) / 1024.0) : 0.0;
        std::printf("[Saved] /kaggle/working/survivallang_v3.slx3 (%s, %.1f KB)\n", saved ? "OK" : "FAIL", kb);
    }

    std::printf("\n=== ALL DONE IN %.1fs ===\n",
                std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    return 0;
}
'''

with open("/kaggle/working/survivallang_v3.cpp", "w", encoding="utf-8") as f:
    f.write(CPP_SRC)

subprocess.check_call([
    "g++", "-O3", "-ffast-math", "-std=c++17", "-fopenmp", "-march=native",
    "-Wall", "-Wextra", "/kaggle/working/survivallang_v3.cpp", "-o", "/tmp/survivallang_v3"
])
print("Compiled /tmp/survivallang_v3 cleanly!", flush=True)
subprocess.check_call(["/tmp/survivallang_v3", pcx_path])
print(f"Python wrapper total elapsed: {time.time() - t0:.1f}s", flush=True)
