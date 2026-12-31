#include "pccortex_core.hpp"

#include <cstdio>
#include <iostream>
#include <string>

using namespace pccortex;

int main(int argc, char** argv) {
    std::string path = "kaggle_out_pcx4/pccortex_v4.pcx4";
    if (argc > 1) path = argv[1];

    PredictiveCodingCortex brain;
    std::printf("=========================================================================\n");
    std::printf("  PC-CORTEX v4 (PCX4) — CLEAN BALANCED DENTATE GYRUS CORTEX\n");
    std::printf("  (ZERO Q->A Lookup | 512->4096 kWTA96->512 | Full hg + W_syn + Smoothed PPMI)\n");
    std::printf("=========================================================================\n");
    if (brain.load(path)) {
        std::printf("[YUKLENDI] %s (V=%zu kelime | N_SEM=%u | N_DG=%u | SUB=%u)\n",
                    path.c_str(), brain.vocab_size(), N_SEM, N_DG, SUB_BUCKETS);
    } else {
        std::printf("[HATA] %s yuklenemedi.\n", path.c_str());
        return 1;
    }
    std::printf("Komutlar: <mesaj> | /kavram <kelime> | + / - | /duzelt <cevap> | /ogret Q | A | /kaydet | /cikis\n\n");

    std::string line, last_prompt;
    while (true) {
        std::printf("Sen > "); std::fflush(stdout);
        if (!std::getline(std::cin, line)) break;
        if (line.empty()) continue;
        if (line == "/cikis" || line == "/exit") break;
        if (line == "+") { brain.apply_reward(+1.0f); std::printf("  [+DA] Son kavram/motor sinapslari guclendirildi.\n"); continue; }
        if (line == "-") { brain.apply_reward(-1.0f); std::printf("  [-DA] Son kavram/motor sinapslari zayiflatildi.\n"); continue; }
        if (line.rfind("/kavram ", 0) == 0) {
            std::string w = line.substr(8);
            bool oov = (brain.find_word(w) == UINT32_MAX);
            auto nb = brain.nearest_concepts(w, 8);
            std::printf("  [L2/3 Kavram: \"%s\" (%s)]\n", w.c_str(), oov ? "OOV alt-kelime" : "bilinen");
            for (const auto& [nw, sc] : nb) std::printf("    %-20s %.3f\n", nw.c_str(), sc);
            continue;
        }
        if (line.rfind("/duzelt ", 0) == 0) {
            if (!last_prompt.empty()) {
                brain.correct_last(last_prompt, line.substr(8));
                std::printf("  [Yerel Kestirimci Duzeltme] W_trans + W_out guncellendi (0 backprop).\n");
            }
            continue;
        }
        if (line.rfind("/ogret ", 0) == 0) {
            auto b = line.substr(7); auto bar = b.find('|');
            if (bar != std::string::npos) {
                brain.learn_pair_online(b.substr(0, bar), b.substr(bar + 1), 0.16f);
                std::printf("  [Canli Plastisite] W_trans + W_out guncellendi.\n");
            }
            continue;
        }
        if (line == "/kaydet") { std::printf("  [Kaydet] %s -> %s\n", path.c_str(), brain.save(path) ? "OK" : "HATA"); continue; }

        last_prompt = line;
        auto r = brain.respond(line, 16, 0.1f);
        std::printf("PCX4 > %s\n  [Spk:%u | MotorOp:%u | Goal:%.2f | PE:%.2f | OOV-sub:%u | DA:%.2f]\n",
                    r.text.c_str(), r.spikes_used, r.neurons_eval, r.goal_energy,
                    r.surprise_pe, r.oov_subwords, brain.stats.dopamine);
    }
    return 0;
}
