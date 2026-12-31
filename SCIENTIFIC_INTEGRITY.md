# Bilimsel Dürüstlük ve Mimari Bütünlük Kuralları (SCIENTIFIC INTEGRITY)

Bu proje (`ai engine` / `NeuroLang`) sıfırdan **biyolojik sinaptik plastisite ve gerçek LIF (Leaky Integrate-and-Fire) spiking nöron dinamikleri** üzerine kurulu bir araştırma motorudur. Aşağıdaki kurallar **kesin ve ihlal edilemezdir**:

## 1. Sahte Telemetri ve Kozmetik Simülasyon YASAKTIR
- Hiçbir tick, spike sayısı, katman aktivitesi veya EEG/LFP sinyali `rand()`, `sin(phase)` ya da yapay sabitlerle üretilemez.
- Her `tick()` / `autonomous_tick()` çağrısı gerçek LIF nöronlarının zar potansiyeli (`v_mem`), eşik (`v_th`), refrakter periyot, aksonal gecikme halkası (`delay_ring`) ve sinaptik akım entegrasyonunu çalıştırmak **zorundadır**.
- Raporlanan spike sayısı yalnızca gerçek `vm >= v_th[i]` eşik geçişlerinin sayımı olmalıdır.
- EEG / LFP dalgası yalnızca gerçek korteks zar potansiyellerinin ortalamasından (`mean(v_mem) - V_REST`) hesaplanmalıdır.

## 2. Veritabanı / KNN / Copy-Paste Bypass YASAKTIR
- Hipokampus (SWR) yalnızca çevrimdışı uyku/tekrar sırasında plastisiteyi eğitmek için kullanılır; uyanık üretim (`respond()`) sırasında eşleşen bir kaydın ham cevap kelimelerini Broca çıkışına doğrudan enjekte etmek (KNN / copy-paste bypass) **kesinlikle yasaktır**.
- Çıktı üretimi **yalnızca** gerçek spiking nöronların (`L4 -> L2/3 -> L5/6 Broca`) sinaptik ağırlıkları ve WTA ateşleme rekabetiyle gerçekleşir.

## 3. El Yazması NLP Kuralları ve Non-Spiking Markov Kestirmeleri YASAKTIR
- Soru kelimesi listeleri (`kim`, `ne`, `nasıl`...), olumsuzlama kelime listeleri (`hayır`, `yanlış`...), ek/sonek kuralları (`dir/tir/dur...`) ve elle doldurulmuş sıfat/topraklama sözlükleri (`sıcak`, `soğuk`, `güzel`...) çekirdeğe **eklenemez**.
- Non-spiking bigram/Markov rastgele yürüyüşleri (`w_lat_seq` / `w_syl_trans` üzerinde `pow(w)` ile örnekleme vb.) "spiking beyin düşüncesi" veya "Broca üretimi" olarak sunulamaz.
- Topraklama (*grounding*) yalnızca gerçek fiziksel/bedenlenmiş duyusal sinyallerden (örn. 2D Animat sensörleri: enerji, çarpma, hedef, ışık) gelebilir.

## 4. Dürüst Bilimsel Ölçüm ve Benchmark Zorunluluğu
- **Train = Test YASAKTIR:** Her doğruluk/genelleme ölçümünde eğitimde hiç görülmemiş katı bir **Held-Out Test Seti** (örn. %80 Train / %20 Test) ayrılmak zorundadır.
- Eğitim içi hatırlama (*Train Recall*) ile görülmemiş genelleme (*Held-Out Generalization*) her zaman **ayrı ayrı ve açıkça** raporlanır.
- Metrik adları gerçek matematiksel tanımlarına uymalıdır (gerçek Precision/Recall tabanlı Token F1, Next-Token Top-1 / Top-5 Accuracy, Plasticity ON vs Frozen, Sıfır Girdili SWR Uyku Kazancı, Sinaps Doyum Kontrolü).
- Gerçek plastisite performansı düşük çıksa bile sayı olduğu gibi dürüstçe raporlanır; asla skor yükseltmek için kestirme hile eklenmez.
