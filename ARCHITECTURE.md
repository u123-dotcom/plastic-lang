# Architecture Overview

`plastic-lang` documents three consecutive C++17 architectures built without backpropagation, Transformers, PyTorch, autograd, hardcoded NLP stopword lists, or fake spike telemetry. Each architecture was kept only as far as its empirical audits held up, and each transition was triggered by an honest failure analysis.

## 1. DendriticLang v7 (`src/dendritic/`) — Episodic Scaling Baseline

- **Neuron model:** Event-driven cortical minicolumns (`K=128` cells/column) with real Leaky Integrate-and-Fire (LIF) dynamics (`v_mem`, leak, threshold, refractory period, lateral inhibition).
- **Scale achieved:** `3,396,996` columns, `434,815,488` cortical cells (`23,470,705` active recruited), `34,801,638` synapses, `550,149` apical trees (`444.02 MB` `.dlx7`, excluded from git).
- **Training:** 1-pass Hebbian/NMDA coincidence construction (0 epochs, 0 backprop).
- **Verified metric:** `Word F1 = 12.5%`, `0.000066%` active cells per query.
- **Why we moved on:** Despite producing the cleanest Turkish replies in the repository, the `550k` per-example apical trees effectively behaved like a sparse episodic search engine rather than a compositional language system.

## 2. PC-Cortex v4 (`src/pccortex/`) — Zero Q→A Distributed Predictive Coding

- **Core constraint:** Eliminated all Q→A lookup shelves. Fixed-size synaptic matrices only.
- **Pipeline:**
  - `W_in` (`49,152 × 512`): Distributed L2/3 Turkish concept space learned via 1st-order random indexing, global mean centering, and 2nd-order Hebbian refinement over `1,655,071` sentences (`15,260,590` tokens).
  - `W_sub` (`16,384 × 512`): `log1p(freq)`-weighted mean 3-gram + 4-gram subword vectors for OOV generalization.
  - Dentate Gyrus (`512 → 4,096`, `k-WTA = 96`, `2.34%` active) → `W_trans` (`4,096 × 512`) trained with 4-core OpenMP local predictive coding and 15% OOV subword dropout.
  - `W_goal` (`49,152 × 512`): Unit-norm Broca top-down readout trained on full normalized `dg_forward` vectors (no destructive `k-WTA` wipe).
  - `W_syn` (`49,152 × 512`): Unit-norm 2-step syntactic readout over `[e_{t-1}, rot17(e_{t-2})]`, plus contrastive `NEURON_EOS` and empirical `p_eos`.
  - `w_bi`: Top-24 smoothed PPMI transitions (`cnt >= 5`).
  - Motor output: Real 5-tick LIF competition over top-32 candidates (`V_REST=-70`, `V_RESET=-75`, `V_TH0=-60`, `TAU_INV=0.28`, lateral inhibition `0.85`).
- **Verified audits (`results/pccortex_v4_audit.log`):**
  - `Zero-Drive 50 ticks: 0 spikes [PASS]`
  - Held-Out (`500` unseen): `SemCos = 0.217`, `Word F1 = 5.5%`, `Verbatim Novelty = 99.6%`, `Avg Len = 4.6`, `15/16` prompts `OOV = 0`.
- **Why we moved on:** Concept routing worked without lookup (e.g., `sen kimsin → nöro`, `ankara neresi → başkenti bulunan yer alan bir şehirdir`), but passive corpus reading provides no *reason*, listener, or survival cost to enforce word order.

## 3. SurvivalLang v1–v3 (`src/survivallang/`) — Survival-Driven Speaker–Listener Loop

- **Hypothesis:** Grammar and word order emerge when language acts on a listener under survival, energy, and selection pressure rather than passive text prediction.
- **World:** `8 × 8 × 6 × 4 = 1,536` compositional 4-slot Turkish situations:
  - Slot 0 (Entity, 8): `yemek`, `su`, `tehlike`, `sürü`, `ateş`, `fırtına`, `yaralı`, `sığınak`
  - Slot 1 (Direction, 8): `sol`, `sağ`, `ileri`, `geri`, `kuzey`, `güney`, `doğu`, `batı`
  - Slot 2 (State, 6): `yakın`, `uzak`, `acil`, `büyük`, `küçük`, `sessiz`
  - Slot 3 (Action, 4): `kaç`, `gel`, `bekle`, `yardım`
  - Strict split: `(s0 + s1 + s2 + s3) % 4 == 0` → `1,152` Train / `384` zero-overlap Held-Out.
- **Lexicon:** `1,024` real Turkish words from `PC-Cortex v4` (`26` targets + `998` distractors, randomly shuffled — zero positional hint).
- **Neural dynamics:** `32` evolving agents (`32 × 1,032 = 33,024` real LIF neurons), 5-tick lateral-inhibition competition, 3-factor scalar R-STDP (`trace × scalar RPE`), norepinephrine (NE) arousal-modulated exploration (`1 - exact4_ema`), and Darwinian selection (bottom 8 replaced by mutated offspring of top 8 each generation).
- **Clarity-gated Turkish ears (Experiment 2):** Listener uses `PC-Cortex v4`'s real 512-D `w_in` cosine similarity with `cos >= 0.62` clarity gate (no string equality shortcuts).
- **Childhood-to-adult strict `4/4` reward:** First 15% of generations allow soft shaping; adult phase rewards **only `4/4` exact understanding** (`+2.50 + 1.00 * avg_clarity`), while `3/4` and below receive negative RPE (`-0.15` to `-1.00`).
- **Verified limits:** Shared scalar RPE across all 4 slots still locks into local synonym optima around `39.1%` exact `4/4` (`81.2%` per-slot). Breaking past this requires sharper credit assignment and variable-length open-ended utterances.
