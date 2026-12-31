# plastic-lang

Biologically inspired, **zero-backprop**, **zero-LLM** language experiments in C++17 using real Leaky Integrate-and-Fire (LIF) spiking neurons, local synaptic plasticity (3-factor R-STDP & predictive coding), and survival-driven Speaker–Listener evolution.

> **Core rule:** No Transformers, no PyTorch, no autograd, no backprop, no hardcoded NLP stopword/grammar rules, no fake spike telemetry, and strict zero-overlap Train / Held-Out evaluation. See [`SCIENTIFIC_INTEGRITY.md`](SCIENTIFIC_INTEGRITY.md).

---

## Verified Progression

All numbers below come directly from real runs and the plaintext audit logs in [`results/`](results/).

| Stage | Architecture | Scale | Zero-Drive Audit (50 ticks) | Key Held-Out Metrics | Main Finding |
|---|---|---|---|---|---|
| **DendriticLang v7** | Episodic minicolumn LIF (`K=128`) | `434.8M` cells (`23.5M` active), `34.8M` synapses | `0 spikes [PASS]` | `Word F1 = 12.5%` | Clean Turkish replies, but `550k` apical trees behaved like a search shelf → pivoted away. |
| **PC-Cortex v4** | Fixed-size distributed predictive coding (zero Q→A lookup) | `V=49,152`, `N_SEM=512`, `N_DG=4,096` (`k=96`), `1.66M` sents | `0 spikes [PASS]` | `SemCos = 0.217`, `Word F1 = 5.5%`, `Novelty = 99.6%`, `15/16 OOV=0` | Real concept routing without lookup (`sen kimsin → nöro`), but passive text reading lacked any reason for word order. |
| **SurvivalLang v1** | Local 3-slot Speaker–Listener R-STDP | `48` worlds (`36`/`12`), `192` Turkish words | `0 spikes [PASS]` | Surv: `8.3% → 91.7%`, `3/3: 33.3%` (rev: `16.7%`) | Order sensitivity emerged immediately; `2/3` positive reward caused a lazy shortcut plateau. |
| **SurvivalLang v2** | Kaggle 16-agent evolving tribe, 4-slot | `16,512` LIF, `1,536` worlds (`1,152`/`384`), `1,024` words, `3.04M` ep (`59.6s`) | `0 spikes [PASS]` | `4/4 = 20.8%` (rev: `0.0%`), `>=3/4 = 66.7%`, `Slot = 69.9%` | Zero overfitting (Train == Held-Out), but positive `3/4` reward (`+0.45`) plateaued at `20.8%`. |
| **SurvivalLang v3** | Kaggle 32-agent tribe, strict `4/4` adult phase + NE arousal + `cos >= 0.62` | `33,024` LIF, `1,536` worlds (`1,152`/`384`), `1,024` words, `14.08M` ep (`272.0s`) | `0 spikes [PASS]` | `4/4 = 39.1%` (rev: `0.0%`), `>=3/4 = 85.9%`, `Slot = 81.2%`, `Cl = 0.87` | Nearly doubled `4/4` on `384` unseen combinations; discovered exact Turkish `fırtına kuzey acil gel` (`cl=1.00`). |

---

## Highlighted Verbatim Outputs (`SurvivalLang v3`)

From [`results/survivallang_v3_audit.log`](results/survivallang_v3_audit.log) — **zero labels, zero Q→A pairs, zero backprop, 384 unseen compositional situations**:

```text
[Audit 1] Zero-Drive 50 ticks (33024 LIF neurons): 0 spikes [PASS]
[Order Sensitivity Held-Out(384)] Normal 4/4=39.1% vs Reversed(w3 w2 w1 w0) 4/4=0.0%
[Exact Turkish Word Match on Held-Out(384)] s0=25.0% s1=50.0% s2=50.0% s3=50.0% | Exact 4/4 Turkish=3.1%

fırtına kuzey acil gel    -> fırtına kuzey acil gel       -> fırtına kuzey acil gel   (4/4, cl=1.00)
fırtına batı büyük gel    -> fırtına batı yüksek gel      -> fırtına batı büyük gel   (4/4, cl=0.96)
yaralı güney sessiz kaç   -> yaralı güney sessiz böyle    -> yaralı güney sessiz kaç  (4/4, cl=0.95)
ateş ileri sessiz gel     -> olmuş ileri sessiz gel       -> ateş ileri sessiz gel    (4/4, cl=0.93)
sürü kuzey büyük bekle    -> dizi kuzey yüksek bekle      -> sürü kuzey büyük bekle   (4/4, cl=0.89)
yemek sol yakın kaç       -> yeşil güney yakın böyle      -> su güney yakın kaç       (2/4, cl=0.86)
```

---

## Honest Limitations

- This is **not** a general-purpose chatbot or LLM competitor.
- In `PC-Cortex v4`, concepts activate meaningfully without lookup, but outputs are short (`Avg Len = 4.6`) and ungrammatical because single-layer predictive coding lacks multi-layer syntactic recurrence and conversational pressure.
- In `SurvivalLang v3`, exact `4/4` plateaus at `39.1%` after generation 60 because a single shared scalar RPE updates all 4 emitted word slots together, locking synonym clusters into local optima (`yemek/tehlike/sığınak`, `sağ/geri`).
- Large trained checkpoints (`pccortex_v4.pcx4` at `166.2 MB`, `dendritic_v7.dlx7` at `444.0 MB`) exceed GitHub's 100 MB limit and are **not** committed to git. Reproduce them using the scripts in [`kaggle/`](kaggle/).

---

## Repository Layout

```text
plastic-lang/
├── ARCHITECTURE.md            # Technical summary of all three architectures
├── SCIENTIFIC_INTEGRITY.md    # Strict anti-fake-metric / zero-backprop rules
├── Makefile                   # Build targets for macOS / Linux
├── src/
│   ├── dendritic/             # DendriticLang v7 episodic baseline
│   ├── pccortex/              # PC-Cortex v4 distributed predictive coding
│   └── survivallang/          # SurvivalLang v1 (local) & v3 (OpenMP tribe)
├── kaggle/
│   ├── pccortex_v4/           # Reproducible Kaggle CPU script for PCX4
│   └── survivallang_v3/       # Reproducible Kaggle CPU script for SLX3
└── results/
    ├── pccortex_v4_audit.log
    ├── survivallang_v2_audit.log
    ├── survivallang_v3_audit.log
    └── survivallang_v3.slx3   # Best SurvivalLang v3 Speaker checkpoint (431 KB)
```

---

## Quick Start

### Build locally (C++17, zero external dependencies)

```bash
make all
```

On Linux with OpenMP (`g++`), you can also build the 32-agent Kaggle trainer:

```bash
make survivallang_v3
```

### Run (requires a `.pcx4` checkpoint from `kaggle/pccortex_v4/`)

```bash
./build/pccortex path/to/pccortex_v4.pcx4
./build/survival_lang path/to/pccortex_v4.pcx4 --interactive
./build/dendritic path/to/dendritic_v7.dlx7
```

---

## License

MIT License — see [`LICENSE`](LICENSE).
