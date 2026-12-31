#include "dendritic_core.hpp"

#include <cstdio>
#include <fstream>
#include <iostream>
#include <string>

using namespace dendritic;

int main(int argc, char** argv) {
    std::string path = "kaggle_out_v7/dendritic_v7.dlx7";
    if (argc > 1) path = argv[1];

    SparseDendriticCortex brain;
    std::printf("=========================================================================\n");
    std::printf("  DENDRITICLANG v7 — ULTRA-DEEP K=128 CORTICAL MINICOLUMN LIF CORTEX\n");
    std::printf("  (0 Epochs | 0 Backprop | DLX7 uint16 | K=128 Cells/Col | 0.000066%% Active)\n");
    std::printf("=========================================================================\n");
    if (brain.load(path)) {
        std::printf("[YUKLENDI] %s (%zu kolon | %zu aktif / %zu kortikal LIF | %zu sinaps | %zu apikal | %zu bazal)\n",
                    path.c_str(), brain.column_count(), brain.recruited_cell_count(),
                    brain.neuron_count(), brain.synapse_count(), brain.apical_branch_count(), brain.basal2_branch_count());
    } else {
        std::printf("[BILGI] %s yok — boş dendritik korteks başlatıldı.\n", path.c_str());
    }
    std::printf("Komutlar: <mesaj> | + / - (cerrahi dopamin) | /duzelt <cevap> | /ogret Q | A | /uyu | /kaydet | /cikis\n\n");

    std::string line;
    while (true) {
        std::printf("Sen > "); std::fflush(stdout);
        if (!std::getline(std::cin, line)) break;
        if (line.empty()) continue;
        if (line == "/cikis" || line == "/exit") break;
        if (line == "+") { brain.apply_reward(+1.0f); std::printf("  [+DA] Aktif dendrit dalları kalınlaştırıldı.\n"); continue; }
        if (line == "-") { brain.apply_reward(-1.0f); std::printf("  [-DA] Hatalı dendrit dalları cerrahi LTD ile inceltildi.\n"); continue; }
        if (line.rfind("/duzelt ", 0) == 0) { brain.correct_last(line.substr(8)); std::printf("  [1-Shot Düzeltme] Yeni dendrit dalı büyütüldü (0 epoch).\n"); continue; }
        if (line.rfind("/ogret ", 0) == 0) {
            auto b = line.substr(7); auto bar = b.find('|');
            if (bar != std::string::npos) { brain.learn_dialogue_1pass(b.substr(0, bar), b.substr(bar + 1), 2.0f); std::printf("  [1-Shot Öğrenildi]\n"); }
            continue;
        }
        if (line == "/uyu") { std::printf("  [SWR Uyku] %u çevrimdışı pekiştirme tamamlandı.\n", brain.sleep_swr(64)); continue; }
        if (line == "/kaydet") { std::printf("  [Kaydet] %s -> %s\n", path.c_str(), brain.save(path) ? "OK" : "HATA"); continue; }

        auto r = brain.respond(line, 18, 0.15f);
        std::printf("Nöro > %s\n  [Spk:%u | Aktif-Op:%u/%zu | NMDA:%.2f | PE:%.2f | DA:%.2f]\n",
                    r.text.c_str(), r.spikes_used, r.neurons_eval, brain.neuron_count(),
                    r.nmda_match, r.surprise_pe, brain.telemetry().dopamine);
    }
    return 0;
}
