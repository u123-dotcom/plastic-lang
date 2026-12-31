#include "../pccortex/pccortex_core.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <sstream>
#include <string>
#include <unordered_set>
#include <vector>

using namespace pccortex;

namespace survival {

static constexpr int N_NE     = 4;
static constexpr int N_YON    = 4;
static constexpr int N_DURUM  = 3;
static constexpr int N_SENS   = N_NE + N_YON + N_DURUM; // 11
static constexpr int N_POS    = 3;
static constexpr int LEX_SIZE = 192;
static constexpr int MAX_ACT  = 4;

static const std::array<std::string, N_NE>    NE_WORDS    = {"yemek", "su", "tehlike", "sürü"};
static const std::array<std::string, N_YON>   YON_WORDS   = {"sol", "sağ", "ileri", "geri"};
static const std::array<std::string, N_DURUM> DURUM_WORDS = {"yakın", "uzak", "acil"};

inline int slot_size(int head) {
    return (head == 0) ? N_NE : ((head == 1) ? N_YON : N_DURUM);
}

struct Situation {
    int ne;
    int yon;
    int durum;
};

inline std::string sit_label(const Situation& s) {
    return NE_WORDS[s.ne] + " " + YON_WORDS[s.yon] + " " + DURUM_WORDS[s.durum];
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
    uint64_t total_ticks  = 0;
    uint64_t total_spikes = 0;

    explicit LifBank(size_t n = 0) : cells(n) {}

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

    // Real 5-tick LIF competition over top-K candidates with lateral inhibition
    int compete_5tick(const std::vector<float>& scores, int top_k, float noise_std, FastRng& rng, uint32_t& spk_out) {
        int n = static_cast<int>(scores.size());
        int K = std::min(top_k, n);
        std::vector<std::pair<float, int>> cands(n);
        for (int i = 0; i < n; ++i) cands[i] = {scores[i], i};
        std::partial_sort(cands.begin(), cands.begin() + K, cands.end(),
                          [](const auto& a, const auto& b) { return a.first > b.first; });
        cands.resize(K);

        float s_hi = cands[0].first;
        float s_lo = cands.back().first;
        float span = std::max(0.20f, s_hi - s_lo);

        for (int i = 0; i < K; ++i) {
            int id = cands[i].second;
            cells[id].v_mem = V_REST;
            cells[id].refr_until = 0;
        }
        std::vector<int> spk_cnt(K, 0);
        uint64_t s0 = total_spikes;
        for (int t = 0; t < 5; ++t) {
            total_ticks++;
            float inhib = 0.0f;
            for (int i = 0; i < K; ++i) {
                float norm_s = (cands[i].first - s_lo) / span;
                float drv = 3.0f + 8.0f * norm_s - inhib;
                float nv = (noise_std > 1e-4f) ? (rng.fast_normal01() * noise_std) : 0.0f;
                if (integrate(cands[i].second, drv, total_ticks, nv)) {
                    spk_cnt[i]++;
                    inhib += 0.90f;
                }
            }
        }
        spk_out += static_cast<uint32_t>(total_spikes - s0);
        int best_i = 0;
        for (int i = 1; i < K; ++i) {
            if (spk_cnt[i] > spk_cnt[best_i] ||
                (spk_cnt[i] == spk_cnt[best_i] && cands[i].first > cands[best_i].first)) {
                best_i = i;
            }
        }
        return cands[best_i].second;
    }
};

struct SurvivalLexicon {
    std::vector<std::string> words;
    std::vector<uint32_t>    vocab_ids;
    std::vector<std::array<float, N_SEM>> vecs;
    std::array<std::array<float, N_SEM>, N_SENS> concept_vecs;
};

static bool build_lexicon(const PredictiveCodingCortex& brain, SurvivalLexicon& lex, uint64_t seed = 20261230u) {
    std::vector<std::string> targets;
    targets.reserve(N_SENS);
    for (const auto& w : NE_WORDS) targets.push_back(w);
    for (const auto& w : YON_WORDS) targets.push_back(w);
    for (const auto& w : DURUM_WORDS) targets.push_back(w);

    std::printf("[Survival Lexicon] Checking 11 target concepts in PCX4 vocab:\n");
    std::unordered_set<std::string> used;
    bool all_ok = true;
    for (size_t i = 0; i < targets.size(); ++i) {
        uint32_t id = brain.find_word(targets[i]);
        bool ok = (id != UINT32_MAX);
        std::printf("  %-10s : %s (id=%u)\n", targets[i].c_str(), ok ? "KNOWN" : "MISSING", id);
        if (!ok) all_ok = false;
        used.insert(tr_lower(targets[i]));
        brain.encode_word(targets[i], lex.concept_vecs[i].data());
    }
    if (!all_ok) return false;

    // Add 11 targets + 181 frequent real Turkish distractor words from PCX4 vocab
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

    // Skip top 40 ultra-generic glue tokens to grab rich real Turkish distractors
    for (size_t k = 40; k < by_freq.size() && raw_lex.size() < LEX_SIZE; ++k) {
        uint32_t id = by_freq[k].second;
        raw_lex.emplace_back(brain.vocab[id], id);
    }

    // Shuffle so target words are scattered randomly (ZERO positional hint!)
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
    return true;
}

// Plastic Speaker & Listener Agent (real LIF motor/action populations + 3-factor R-STDP)
struct SurvivalAgent {
    // Speaker weights: [pos][sensory_idx][lex_word]
    std::vector<float> w_spk; // 3 * 11 * LEX_SIZE
    // Listener weights: [head][pos][lex_word][action]
    std::vector<float> w_lis; // 3 * 3 * LEX_SIZE * MAX_ACT

    LifBank motor_lif;  // LEX_SIZE
    LifBank action_lif; // MAX_ACT

    float energy   = 50.0f;
    float baseline = 0.0f;
    int   survivals = 0;
    int   deaths    = 0;

    SurvivalAgent()
        : w_spk(static_cast<size_t>(N_POS) * N_SENS * LEX_SIZE, 0.0f),
          w_lis(static_cast<size_t>(N_POS) * N_POS * LEX_SIZE * MAX_ACT, 0.0f),
          motor_lif(LEX_SIZE),
          action_lif(MAX_ACT) {}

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

    std::array<int, N_POS> speak(const Situation& sit, float explore_std, bool allow_eps,
                                 float eps_prob, FastRng& rng, uint32_t& spk_out) {
        std::array<int, N_SENS> sens_active = {sit.ne, N_NE + sit.yon, N_NE + N_YON + sit.durum};
        std::array<int, N_POS> utt = {};
        std::vector<float> scores(LEX_SIZE, 0.0f);

        for (int pos = 0; pos < N_POS; ++pos) {
            if (allow_eps && rng.fast_uniform01() < eps_prob) {
                utt[pos] = static_cast<int>(rng.next_u32() % LEX_SIZE);
                continue;
            }
            for (int w = 0; w < LEX_SIZE; ++w) {
                float drv = spk_w(pos, sens_active[0], w)
                          + spk_w(pos, sens_active[1], w)
                          + spk_w(pos, sens_active[2], w);
                if (explore_std > 1e-4f) drv += rng.fast_normal01() * explore_std;
                scores[w] = drv;
            }
            utt[pos] = motor_lif.compete_5tick(scores, 16, explore_std * 0.6f, rng, spk_out);
        }
        return utt;
    }

    std::array<int, N_POS> listen_plastic(const std::array<int, N_POS>& utt, float explore_std,
                                          bool allow_eps, float eps_prob, FastRng& rng, uint32_t& spk_out) {
        std::array<int, N_POS> acts = {};
        for (int head = 0; head < N_POS; ++head) {
            int n_act = slot_size(head);
            if (allow_eps && rng.fast_uniform01() < eps_prob) {
                acts[head] = static_cast<int>(rng.next_u32() % n_act);
                continue;
            }
            std::vector<float> scores(n_act, 0.0f);
            for (int a = 0; a < n_act; ++a) {
                float drv = 0.0f;
                for (int pos = 0; pos < N_POS; ++pos) drv += lis_w(head, pos, utt[pos], a);
                if (explore_std > 1e-4f) drv += rng.fast_normal01() * explore_std;
                scores[a] = drv;
            }
            acts[head] = action_lif.compete_5tick(scores, n_act, explore_std * 0.5f, rng, spk_out);
        }
        return acts;
    }

    // Pure 3-factor scalar R-STDP update on Speaker emitted pathway ONLY (ZERO backprop!)
    void update_speaker_rstdp(const Situation& sit, const std::array<int, N_POS>& utt,
                              float rpe, float lr) {
        std::array<int, N_SENS> sens_active = {sit.ne, N_NE + sit.yon, N_NE + N_YON + sit.durum};
        float delta = lr * rpe;
        for (int pos = 0; pos < N_POS; ++pos) {
            int w = utt[pos];
            for (int s : sens_active) {
                float& wt = spk_w(pos, s, w);
                wt = std::clamp(wt * 0.9995f + delta, -4.0f, 4.0f);
            }
        }
    }

    // Pure 3-factor scalar R-STDP update on Listener heard pathway ONLY (ZERO backprop!)
    void update_listener_rstdp(const std::array<int, N_POS>& utt, const std::array<int, N_POS>& acts,
                               float rpe, float lr) {
        float delta = lr * rpe;
        for (int head = 0; head < N_POS; ++head) {
            int a = acts[head];
            for (int pos = 0; pos < N_POS; ++pos) {
                float& wt = lis_w(head, pos, utt[pos], a);
                wt = std::clamp(wt * 0.9995f + delta, -4.0f, 4.0f);
            }
        }
    }

    void update_energy(float reward, int hits) {
        if (hits == 3) { energy += 8.0f; survivals++; }
        else if (hits == 2) energy += 2.0f;
        else energy -= 6.0f;
        if (reward < -0.65f) energy -= 2.0f;
        if (energy > 100.0f) energy = 100.0f;
        if (energy <= 0.0f) { deaths++; energy = 50.0f; }
    }
};

// Turkish-Grounded Tribe Listener: ears use PCX4's REAL 512-D w_in cosine similarity!
// (ZERO hardcoded string equality!)
static std::array<int, N_POS> listen_turkish_tribe(const SurvivalLexicon& lex,
                                                   const std::array<int, N_POS>& utt) {
    std::array<int, N_POS> acts = {};
    // Slot 0: ne (concept_vecs[0..3]), Slot 1: yon (4..7), Slot 2: durum (8..10)
    static constexpr int OFF[N_POS] = {0, N_NE, N_NE + N_YON};
    static constexpr int CNT[N_POS] = {N_NE, N_YON, N_DURUM};
    for (int pos = 0; pos < N_POS; ++pos) {
        const float* wv = lex.vecs[utt[pos]].data();
        int best = 0;
        float best_sim = -1e9f;
        for (int c = 0; c < CNT[pos]; ++c) {
            float sim = vec_dot(wv, lex.concept_vecs[OFF[pos] + c].data(), N_SEM);
            if (sim > best_sim) { best_sim = sim; best = c; }
        }
        acts[pos] = best;
    }
    return acts;
}

inline int count_hits(const Situation& sit, const std::array<int, N_POS>& acts) {
    return (acts[0] == sit.ne ? 1 : 0)
         + (acts[1] == sit.yon ? 1 : 0)
         + (acts[2] == sit.durum ? 1 : 0);
}

inline float survival_reward(int hits, const std::array<int, N_POS>& utt) {
    float r = (hits == 3) ? 1.0f : ((hits == 2) ? 0.25f : -0.60f);
    if (utt[0] == utt[1] || utt[1] == utt[2] || utt[0] == utt[2]) r -= 0.20f;
    return r;
}

struct EvalStats {
    float exact3_pct = 0.0f;
    float slot_pct   = 0.0f;
    float surv_rate  = 0.0f;
};

static EvalStats eval_emergent(SurvivalAgent& spk, SurvivalAgent& lis,
                               const std::vector<Situation>& sits, bool reverse_order, FastRng& rng) {
    EvalStats st;
    int exact = 0, slot_hits = 0, surv = 0;
    uint32_t dummy_spk = 0;
    for (const auto& s : sits) {
        auto utt = spk.speak(s, 0.0f, false, 0.0f, rng, dummy_spk);
        if (reverse_order) std::swap(utt[0], utt[2]);
        auto acts = lis.listen_plastic(utt, 0.0f, false, 0.0f, rng, dummy_spk);
        int h = count_hits(s, acts);
        if (h == 3) { exact++; surv++; }
        else if (h == 2) surv++;
        slot_hits += h;
    }
    float denom = std::max(1.0f, static_cast<float>(sits.size()));
    st.exact3_pct = 100.0f * exact / denom;
    st.slot_pct   = 100.0f * slot_hits / (3.0f * denom);
    st.surv_rate  = 100.0f * surv / denom;
    return st;
}

static EvalStats eval_tribe(SurvivalAgent& spk, const SurvivalLexicon& lex,
                            const std::vector<Situation>& sits, bool reverse_order, FastRng& rng) {
    EvalStats st;
    int exact = 0, slot_hits = 0, surv = 0;
    uint32_t dummy_spk = 0;
    for (const auto& s : sits) {
        auto utt = spk.speak(s, 0.0f, false, 0.0f, rng, dummy_spk);
        if (reverse_order) std::swap(utt[0], utt[2]);
        auto acts = listen_turkish_tribe(lex, utt);
        int h = count_hits(s, acts);
        if (h == 3) { exact++; surv++; }
        else if (h == 2) surv++;
        slot_hits += h;
    }
    float denom = std::max(1.0f, static_cast<float>(sits.size()));
    st.exact3_pct = 100.0f * exact / denom;
    st.slot_pct   = 100.0f * slot_hits / (3.0f * denom);
    st.surv_rate  = 100.0f * surv / denom;
    return st;
}

static void train_tribe_loop(SurvivalAgent& spk, const SurvivalLexicon& lex,
                             const std::vector<Situation>& train_sits,
                             const std::vector<Situation>& held_sits,
                             int total_ep, bool verbose, FastRng& rng) {
    uint32_t spikes = 0;
    for (int ep = 0; ep <= total_ep; ++ep) {
        if (verbose && (ep == 0 || ep == 3000 || ep == 8000 || ep == total_ep)) {
            auto tr = eval_tribe(spk, lex, train_sits, false, rng);
            auto ho = eval_tribe(spk, lex, held_sits, false, rng);
            std::printf("  [Ep %5d] Train: 3/3=%5.1f%% Slot=%5.1f%% Surv=%5.1f%% | Held-Out(12): 3/3=%5.1f%% Slot=%5.1f%% Surv=%5.1f%% | E=%.1f (D=%d)\n",
                        ep, tr.exact3_pct, tr.slot_pct, tr.surv_rate,
                        ho.exact3_pct, ho.slot_pct, ho.surv_rate, spk.energy, spk.deaths);
        }
        if (ep == total_ep) break;

        float frac = static_cast<float>(ep) / static_cast<float>(total_ep);
        float explore_std = 0.85f * (1.0f - frac) + 0.05f;
        float eps_prob    = 0.35f * (1.0f - frac) + 0.02f;
        float lr          = 0.22f * (1.0f - 0.55f * frac);

        const auto& s = train_sits[rng.next_u32() % train_sits.size()];
        auto utt  = spk.speak(s, explore_std, true, eps_prob, rng, spikes);
        auto acts = listen_turkish_tribe(lex, utt);
        int hits  = count_hits(s, acts);
        float r   = survival_reward(hits, utt);
        float rpe = r - spk.baseline;
        spk.baseline = 0.99f * spk.baseline + 0.01f * r;

        spk.update_speaker_rstdp(s, utt, rpe, lr);
        spk.update_energy(r, hits);
    }
    if (verbose) {
        auto ho_ok  = eval_tribe(spk, lex, held_sits, false, rng);
        auto ho_rev = eval_tribe(spk, lex, held_sits, true, rng);
        std::printf("  [Order Sensitivity on Held-Out] Normal 3/3=%.1f%% vs Reversed(w2 w1 w0) 3/3=%.1f%% | Total LIF spikes=%u\n",
                    ho_ok.exact3_pct, ho_rev.exact3_pct, spikes);
    }
}

static int parse_slot(const std::string& tok, int head) {
    std::string tl = tr_lower(tok);
    if (head == 0) {
        for (int i = 0; i < N_NE; ++i) if (tl == NE_WORDS[i]) return i;
    } else if (head == 1) {
        for (int i = 0; i < N_YON; ++i) if (tl == YON_WORDS[i]) return i;
    } else {
        for (int i = 0; i < N_DURUM; ++i) if (tl == DURUM_WORDS[i]) return i;
    }
    return -1;
}

} // namespace survival

int main(int argc, char** argv) {
    using namespace survival;

    std::string model_path = "kaggle_out_pcx4/pccortex_v4.pcx4";
    bool interactive = false;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--interactive") interactive = true;
        else model_path = a;
    }

    std::printf("=========================================================================\n");
    std::printf("  SURVIVALLANG — SPEAKER-LISTENER SURVIVAL LOOP ON PCX4 CONCEPT SPACE\n");
    std::printf("  (ZERO Backprop | ZERO Q->A Pairs | Real 5-Tick LIF | 3-Factor R-STDP)\n");
    std::printf("=========================================================================\n");

    PredictiveCodingCortex brain;
    if (!brain.load(model_path)) {
        std::printf("[HATA] %s yuklenemedi.\n", model_path.c_str());
        return 1;
    }
    std::printf("[YUKLENDI] %s (V=%zu | N_SEM=%u)\n\n", model_path.c_str(), brain.vocab_size(), N_SEM);

    SurvivalLexicon lex;
    if (!build_lexicon(brain, lex)) {
        std::printf("[HATA] Hedef hayatta kalma kelimelerinden biri sozlukte yok!\n");
        return 1;
    }
    std::printf("[Lexicon Ready] %d real Turkish words (11 target + 181 distractors, shuffled)\n",
                static_cast<int>(lex.words.size()));

    // Build compositional 4 x 4 x 3 = 48 world with strict 36 Train / 12 Held-Out split
    std::vector<Situation> train_sits, held_sits;
    for (int ne = 0; ne < N_NE; ++ne) {
        for (int yon = 0; yon < N_YON; ++yon) {
            for (int durum = 0; durum < N_DURUM; ++durum) {
                if ((ne + yon + durum) % 4 == 0) held_sits.push_back({ne, yon, durum});
                else train_sits.push_back({ne, yon, durum});
            }
        }
    }
    std::printf("[World Split] Total=%zu | Train=%zu | Zero-Overlap Held-Out=%zu\n\n",
                train_sits.size() + held_sits.size(), train_sits.size(), held_sits.size());

    // Audit 1: Zero-Drive 50-tick LIF Audit on both Speaker and Listener banks
    {
        SurvivalAgent a, b;
        uint64_t z_spk = a.motor_lif.run_zero_drive_audit(50);
        uint64_t z_lis = b.action_lif.run_zero_drive_audit(50);
        std::printf("[Audit 1] Zero-Drive 50 ticks: Speaker=%llu spikes | Listener=%llu spikes [%s]\n\n",
                    static_cast<unsigned long long>(z_spk),
                    static_cast<unsigned long long>(z_lis),
                    (z_spk == 0 && z_lis == 0) ? "PASS" : "FAIL");
    }

    FastRng rng(202612301u);

    if (interactive) {
        SurvivalAgent spk;
        std::printf("[Interactive] Training blank plastic Speaker vs Turkish-Grounded Tribe (15000 ep)...\n");
        train_tribe_loop(spk, lex, train_sits, held_sits, 15000, true, rng);
        std::printf("\nFormat: <ne> <yon> <durum>  (ornek: tehlike sol acil) | /cikis\n");
        std::printf("  ne   : yemek, su, tehlike, sürü\n  yon  : sol, sağ, ileri, geri\n  durum: yakın, uzak, acil\n\n");
        std::string line;
        while (true) {
            std::printf("Durum > "); std::fflush(stdout);
            if (!std::getline(std::cin, line)) break;
            if (line == "/cikis" || line == "/exit") break;
            std::istringstream iss(line);
            std::string t0, t1, t2;
            if (!(iss >> t0 >> t1 >> t2)) { std::printf("  3 kelime girin: <ne> <yon> <durum>\n"); continue; }
            int i0 = parse_slot(t0, 0), i1 = parse_slot(t1, 1), i2 = parse_slot(t2, 2);
            if (i0 < 0 || i1 < 0 || i2 < 0) { std::printf("  Gecersiz deger.\n"); continue; }
            Situation s{i0, i1, i2};
            uint32_t spikes = 0;
            auto utt = spk.speak(s, 0.0f, false, 0.0f, rng, spikes);
            auto acts = listen_turkish_tribe(lex, utt);
            int hits = count_hits(s, acts);
            std::printf("  Konusan > %s %s %s (spk=%u)\n",
                        lex.words[utt[0]].c_str(), lex.words[utt[1]].c_str(), lex.words[utt[2]].c_str(), spikes);
            std::printf("  Sürü    > %s %s %s (%d/3 %s)\n",
                        NE_WORDS[acts[0]].c_str(), YON_WORDS[acts[1]].c_str(), DURUM_WORDS[acts[2]].c_str(),
                        hits, hits == 3 ? "HAYATTA KALDI" : (hits == 2 ? "KISMI" : "BASARISIZ"));
        }
        return 0;
    }

    // ------------------------------------------------------------------------
    // EXPERIMENT 1: Symmetric Emergent Tribe (2 Blank Plastic Agents, 12,000 ep)
    // ------------------------------------------------------------------------
    std::printf("=== EXPERIMENT 1: SAF ORTAYA CIKIS (2 Blank Plastic Agents, 12000 ep) ===\n");
    {
        SurvivalAgent agentA, agentB;
        uint32_t spikes = 0;
        const int total_ep = 12000;
        for (int ep = 0; ep <= total_ep; ++ep) {
            if (ep == 0 || ep == 2000 || ep == 6000 || ep == total_ep) {
                auto tr = eval_emergent(agentA, agentB, train_sits, false, rng);
                auto ho = eval_emergent(agentA, agentB, held_sits, false, rng);
                std::printf("  [Ep %5d] Train: 3/3=%5.1f%% Slot=%5.1f%% Surv=%5.1f%% | Held-Out(12): 3/3=%5.1f%% Slot=%5.1f%% Surv=%5.1f%% | EA=%.1f(D=%d) EB=%.1f(D=%d)\n",
                            ep, tr.exact3_pct, tr.slot_pct, tr.surv_rate,
                            ho.exact3_pct, ho.slot_pct, ho.surv_rate,
                            agentA.energy, agentA.deaths, agentB.energy, agentB.deaths);
            }
            if (ep == total_ep) break;

            float frac = static_cast<float>(ep) / static_cast<float>(total_ep);
            float explore_std = 0.70f * (1.0f - frac) + 0.04f;
            float eps_prob    = 0.25f * (1.0f - frac) + 0.01f;
            float lr          = 0.24f * (1.0f - 0.55f * frac);

            bool a_speaks = ((ep & 1) == 0);
            SurvivalAgent& spk = a_speaks ? agentA : agentB;
            SurvivalAgent& lis = a_speaks ? agentB : agentA;

            const auto& s = train_sits[rng.next_u32() % train_sits.size()];
            auto utt  = spk.speak(s, explore_std, true, eps_prob, rng, spikes);
            auto acts = lis.listen_plastic(utt, explore_std * 0.6f, true, eps_prob * 0.5f, rng, spikes);
            int hits  = count_hits(s, acts);
            float r   = survival_reward(hits, utt);

            float rpe_s = r - spk.baseline;
            float rpe_l = r - lis.baseline;
            spk.baseline = 0.99f * spk.baseline + 0.01f * r;
            lis.baseline = 0.99f * lis.baseline + 0.01f * r;

            spk.update_speaker_rstdp(s, utt, rpe_s, lr);
            lis.update_listener_rstdp(utt, acts, rpe_l, lr);
            spk.update_energy(r, hits);
            lis.update_energy(r, hits);
        }

        auto ho_ok  = eval_emergent(agentA, agentB, held_sits, false, rng);
        auto ho_rev = eval_emergent(agentA, agentB, held_sits, true, rng);
        std::printf("  [Order Sensitivity on Held-Out] Normal 3/3=%.1f%% vs Reversed(w2 w1 w0) 3/3=%.1f%% | Total LIF spikes=%u\n",
                    ho_ok.exact3_pct, ho_rev.exact3_pct, spikes);
        std::printf("  [8 Verbatim Emergent Utterances on UNSEEN Held-Out Situations]:\n");
        uint32_t dspk = 0;
        for (size_t i = 0; i < std::min<size_t>(8, held_sits.size()); ++i) {
            const auto& s = held_sits[i];
            auto utt  = agentA.speak(s, 0.0f, false, 0.0f, rng, dspk);
            auto acts = agentB.listen_plastic(utt, 0.0f, false, 0.0f, rng, dspk);
            int h = count_hits(s, acts);
            std::printf("    Durum: %-20s -> AgA: %-26s -> AgB: %-20s (%d/3)\n",
                        sit_label(s).c_str(),
                        (lex.words[utt[0]] + " " + lex.words[utt[1]] + " " + lex.words[utt[2]]).c_str(),
                        (NE_WORDS[acts[0]] + " " + YON_WORDS[acts[1]] + " " + DURUM_WORDS[acts[2]]).c_str(),
                        h);
        }
    }

    std::printf("\n");

    // ------------------------------------------------------------------------
    // EXPERIMENT 2: Turkish-Grounded Tribe Listener (Blank Speaker, 15,000 ep)
    // ------------------------------------------------------------------------
    std::printf("=== EXPERIMENT 2: SURUYE UYUM (Blank Plastic Speaker vs PCX4 Turkish Tribe, 15000 ep) ===\n");
    {
        SurvivalAgent spk;
        train_tribe_loop(spk, lex, train_sits, held_sits, 15000, true, rng);
        std::printf("  [ALL 12 Verbatim Utterances on UNSEEN Held-Out Situations]:\n");
        uint32_t dspk = 0;
        for (size_t i = 0; i < held_sits.size(); ++i) {
            const auto& s = held_sits[i];
            auto utt  = spk.speak(s, 0.0f, false, 0.0f, rng, dspk);
            auto acts = listen_turkish_tribe(lex, utt);
            int h = count_hits(s, acts);
            std::printf("    Durum: %-20s -> Spk: %-26s -> Sürü: %-20s (%d/3)\n",
                        sit_label(s).c_str(),
                        (lex.words[utt[0]] + " " + lex.words[utt[1]] + " " + lex.words[utt[2]]).c_str(),
                        (NE_WORDS[acts[0]] + " " + YON_WORDS[acts[1]] + " " + DURUM_WORDS[acts[2]]).c_str(),
                        h);
        }
    }

    return 0;
}
