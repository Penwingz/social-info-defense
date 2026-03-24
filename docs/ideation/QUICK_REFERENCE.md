# Quick Reference: Dataset & Project Summary

## ✅ RECOMMENDED SOLUTION

**Primary Dataset:** `wiki-talk-temporal`  
**Secondary Dataset:** `ogbn-mag` (heterogeneous)

### Why This Pairing?

| Aspect | wiki-talk-temporal | ogbn-mag |
|--------|-------------------|----------|
| **Temporal Quality** | 15 years, granular timestamps | Publication year ordering |
| **Authenticity** | Real revert wars, edit wars | Citation/collaboration evolution |
| **Attack Scenarios** | Vandalism suppression, platform manipulation | Author influence hiding, citation hiding |
| **Community** | Natural discussion groups | Research fields & subfields |
| **Validation** | Primary detection testing | Cross-dataset transfer testing |

---

## 🎯 THREE RESEARCH QUESTIONS (+ Bonus)

| # | Question | Key Finding | Success Metric |
|----|----------|-------------|---|
| **RQ1** | Can temporal coordination be detected? | Attacks show >3-window correlation vs <1 for natural | Temporal F1 > 0.75 |
| **RQ2** | Do heterogeneous attacks differ? | Cross-type attacks show >20% asymmetry in metrics | Type-aware F1 > 0.70 |
| **RQ3** | How brittle are rule signatures? | >30% evasion possible; ensemble more robust | Quantify robustness gap |
| **RQ4** | Can we infer causality? | Granger causality pilot (future scope) | Framework prototype |

---

## 📦 WHAT YOU'LL BUILD

### MVP (6 weeks, 2000 LOC)
**Goal:** Temporal coordination detection on real data

| Component | Size | Purpose |
|-----------|------|---------|
| `data_processor_temporal.py` | 500 LOC | Load wiki-talk, monthly windows, extract features |
| `detector_temporal_ensemble.py` | 800 LOC | Extend current detector with temporal methods |
| `benchmark_protocol.py` | 600 LOC | Synthesize 100 attacks, evaluate metrics |
| `temporal_state_manager.py` | 300 LOC | Track feature history for correlation analysis |

**Outputs:**
- Baseline performance report (rule vs temporal vs learned)
- Jupyter demo with visualizations
- 8 deliverables (code + analysis + docs)

**Success:** F1 > 0.75, FPR < 5%, Latency < 100ms

---

### FULL VERSION (16 weeks, 5000+ LOC)
**Goal:** Production-ready detector with heterogeneous & adversarial capabilities

**Additional modules:**
- `heterogeneous_attack_detector.py` - Type-aware signatures
- `adversarial_robustness_tester.py` - Evasion synthesis
- `causal_attribution_framework.py` - Granger causality
- `learned_detector_gru.py` - Neural anomaly detector
- `transfer_learning_pipeline.py` - Cross-dataset validation

**Outputs:**
- 15k-word research paper
- Detector package (pip-installable)
- Streamlit web dashboard
- Docker reproducibility container

**Success:** F1 > 0.85, FPR < 3%, Transfer >70%

---

## 🏗️ SYSTEM ARCHITECTURE (5 MODULES)

```
Data Layer → Feature Extraction → 4-Method Ensemble → Evaluation
     ↓              ↓                        ↓                ↓
wiki-talk    [Temporal State]    [Rule+Temporal+Learned]   Metrics
ogbn-mag     [Type Decomp]       [Heterogeneous+Evasion]   Results
```

**5 Detection Methods in Ensemble:**
1. **Rule-Based** (extends current ROAM, DICE, etc.) - 0.3 weight
2. **Temporal Coordination** - 0.3 weight (RQ1)
3. **Heterogeneous Attack** - 0.2 weight (RQ2)
4. **Adversarial Evasion** - 0.2 weight (RQ3)
5. **GRU Learned Detector** - (Full version only)

---

## 📊 BENCHMARK PROTOCOL

**5-Phase Evaluation:**

1. **Data Prep:** Wiki-talk → 180 monthly snapshots; ogbn-mag → 3 heterogeneity levels
2. **Attack Synthesis:** 
   - 30% coordinated multi-window attacks
   - 30% type-exploiting attacks  
   - 20% evasion-aware attacks
   - 20% baseline natural dynamics
3. **Method Comparison:** Rule vs Temporal vs Learned
4. **Temporal Metrics:** Autocorrelation, pattern consistency, inter-window change
5. **Cross-Dataset Transfer:** wiki-talk trained → ogbn-mag tested

---

## 📈 SUCCESS METRICS

| Metric | MVP | Full |
|--------|-----|------|
| Temporal Coordination F1 | > 0.75 | > 0.85 |
| False Positive Rate | < 5% | < 3% |
| Detection Latency | < 100ms | < 50ms |
| Cross-Dataset Transfer | N/A | > 70% homogeneous, > 60% heterogeneous |

---

## 🗺️ TIMELINE

```
Week 1-2  →  Data Processor (wiki-talk temporal windowing)
Week 3-4  →  Temporal Detector (correlation analysis, pattern recognition)
Week 5-6  →  Benchmark Suite (synthetic attacks, evaluation)
[MVP COMPLETE - 2000 LOC, 8 deliverables]

Week 7-10  →  Heterogeneous Extension (ogbn-mag type analysis)
Week 11-14 →  Adversarial + Causal (evasion detection, GRU learner)
Week 15-16 →  Package + Dashboard (Docker, pip, Streamlit)
[FULL VERSION COMPLETE - 5000+ LOC, 17 deliverables]
```

---

## ⚠️ KEY RISKS & MITIGATIONS

| Risk | Mitigation |
|------|-----------|
| wiki-talk data too sparse | Adjust window size; fallback to email-Eu-core |
| GRU overfitting | Strong L2 regularization + validation on real dynamics |
| Type patterns unclear | Use citation-collaboration proxy attacks in ogbn-mag |
| Realistic evasion synthesis | Adversarial policy gradient attack generation |

---

## 📚 PROBLEM STATEMENT (Formal)

**Given:** Temporal heterogeneous network with time-indexed snapshots $G^{(t)}$

**Detect:** Multi-step coordinated attacks $A$ that:
- Operate across multiple time windows (temporal coordination)
- Target specific node/edge type combinations (heterogeneous targeting)  
- Evade established detection rules (adaptive obfuscation)
- Maintain plausibility vs. natural dynamics (< 5% false positive)

**Constrain:** Response latency < 100ms CPU (deployable)

---

## 🔗 RELATED FILES

- Full blueprint: [DATASET_SELECTION_AND_PROJECT_BLUEPRINT.md](DATASET_SELECTION_AND_PROJECT_BLUEPRINT.md)
- Current implementation: `hiding_techniques.py`, `hiding_pattern_detector.py`
- Existing featurizer: `feature_extraction.py`

---

**Status:** ✅ Planning Complete | ⏳ Implementation Ready  
**Created:** March 25, 2026  
**For:** Extended Network Hiding Detection Project

