# Temporal & Heterogeneous Network Hiding Attack Detection - Project Blueprint

**Project Status:** ✅ Planning Complete | ⏳ Ready for Implementation  
**Date:** March 25, 2026  
**Duration:** 6 weeks (MVP) + 10 weeks (Full) = 16 weeks total  
**Estimated LOC:** 2000 (MVP) + 3000 (Full) = 5000+ total  

---

## 📋 DOCUMENTATION NAVIGATION

Start here based on your role:

### For Decision Makers (5 min read)
1. **[QUICK_REFERENCE.md](QUICK_REFERENCE.md)** ← START HERE
   - Executive summary
   - Dataset pair rationale
   - Success metrics
   - Timeline overview

### For Architects (30 min read)
1. [QUICK_REFERENCE.md](QUICK_REFERENCE.md) - Overview
2. [DATASET_SELECTION_AND_PROJECT_BLUEPRINT.md](DATASET_SELECTION_AND_PROJECT_BLUEPRINT.md) - Sections 1-6
   - Dataset comparison matrix
   - Problem statement (formal)
   - Research questions
   - System architecture
   - Module design

### For Developers (60 min read + setup)
1. [QUICK_REFERENCE.md](QUICK_REFERENCE.md) - Overview
2. [DATASET_DOWNLOAD_GUIDE.md](DATASET_DOWNLOAD_GUIDE.md) - Download & preprocess data
3. [IMPLEMENTATION_CHECKLIST.md](IMPLEMENTATION_CHECKLIST.md) - Phase-by-phase tasks
4. [DATASET_SELECTION_AND_PROJECT_BLUEPRINT.md](DATASET_SELECTION_AND_PROJECT_BLUEPRINT.md) - All sections (reference)

### For Researchers (90 min read)
1. [DATASET_SELECTION_AND_PROJECT_BLUEPRINT.md](DATASET_SELECTION_AND_PROJECT_BLUEPRINT.md) - Full document
   - Sections 1-5: Dataset, Problem, RQs, Benchmark
   - All research hypotheses and experimental design

---

## 🎯 WHAT YOU'RE BUILDING

### Brief Description
Extending rule-based network hiding detection from static analysis to robust **temporal coordination** and **heterogeneous attack** detection using ensemble methods + learned detectors.

### The Problem
Current detectors identify hiding techniques post-hoc on static snapshots. This project detects:
1. **Temporal Coordination**: Multi-window coordinated attacks (not just single-window)
2. **Heterogeneous Targeting**: Attacks exploiting different node/edge type semantics
3. **Adversarial Evasion**: Attacks deliberately avoiding known detection rules
4. **Causal Attribution**: Whether observed changes are attacks vs natural dynamics (future)

### The Solution
**Primary Dataset:** `wiki-talk-temporal` (15 years, 2.4M users, 63M interactions)  
**Secondary Dataset:** `ogbn-mag` (heterogeneous paper-author-venue graph)

**System:** 4-Method Ensemble Detector
- Rule-based (current extension)
- Temporal coordination (new - RQ1)
- Heterogeneous attack (new - RQ2)
- Adversarial evasion (new - RQ3)

---

## 📁 PROJECT STRUCTURE

```
example_SocialInfoNetwork/
├── README.md (this file)
├── QUICK_REFERENCE.md                      ← Start here (5 min)
├── DATASET_SELECTION_AND_PROJECT_BLUEPRINT.md (comprehensive, 20 pages)
├── DATASET_DOWNLOAD_GUIDE.md               (with code examples)
├── IMPLEMENTATION_CHECKLIST.md             (phase breakdown, success criteria)
│
├── data/
│   ├── raw/                  (download wiki-talk & ogbn-mag here)
│   │   ├── wiki-Talk.txt     (1.4GB)
│   │   ├── ogbn-mag/         (3GB)
│   │
│   └── processed/            (preprocessed for MVP)
│       ├── wiki_talk_temporal_snapshots.pkl
│       └── ogbn_mag_citations.pkl
│
├── [Current Modules - do NOT modify for Phase 1]
│   ├── hiding_techniques.py           (ROAM, DICE, GUARDIAN, etc.)
│   ├── hiding_pattern_detector.py     (8-rule detector)
│   ├── feature_extraction.py
│   ├── pipeline_implementation.py
│   └── main_analysis.py
│
├── [MVP Deliverables - write these]
│   ├── data_processor_temporal.py     (500 LOC, Week 1-2)
│   ├── detector_temporal_ensemble.py  (800 LOC, Week 3-4)
│   ├── temporal_state_manager.py      (300 LOC, Week 3-4)
│   ├── benchmark_protocol.py          (600 LOC, Week 5-6)
│   ├── run_benchmark_mvp.py           (200 LOC, Week 5-6)
│   │
│   ├── temporal_analysis_demo.ipynb   (analysis + visualizations, Week 6)
│   ├── MVP_RESULTS_REPORT.md          (10 pages, Week 6)
│   └── BENCHMARK_RESULTS.json         (metrics output, Week 6)
│
├── [Full Version Deliverables - Week 7-16]
│   ├── heterogeneous_attack_detector.py
│   ├── adversarial_robustness_tester.py
│   ├── causal_attribution_framework.py
│   ├── learned_detector_gru.py
│   └── transfer_learning_pipeline.py
│
└── .git/                     (version control)
```

---

## ⚡ QUICK START (5 minutes)

### 1. Understand the Recommendation
```bash
cat QUICK_REFERENCE.md  # 2 min
```
**Key Takeaway:** wiki-talk (primary) + ogbn-mag (secondary) for detecting temporal + heterogeneous hiding attacks

### 2. Understand the Full Plan
```bash
head -200 DATASET_SELECTION_AND_PROJECT_BLUEPRINT.md  # 3 min
```
**Key Takeaway:** 5 system modules, 4 RQs, 2-tier MVP/Full design

### 3. Download Data
```bash
bash DATASET_DOWNLOAD_GUIDE.md  # Follow instructions (30 min download time)
```

### 4. Ready to Code
```bash
cat IMPLEMENTATION_CHECKLIST.md  # Start Phase 1 Week 1 tasks
```

---

## 📊 RESEARCH QUESTIONS AT A GLANCE

| # | Question | Primary Test | Expected Finding | RQ Type |
|----|----------|--------------|------------------|---------|
| **1** | Can temporal coordination attacks be detected? | Autocorrelation analysis on feature time-series | Attacks show >3-window correlation vs <1 for natural | Core |
| **2** | Do heterogeneous attacks have distinct signatures? | Type-specific metric decomposition (ogbn-mag) | Cross-type attacks >20% asymmetry in metrics | Core |
| **3** | How robust are rule-based detectors to evasion? | Threshold-aware attack synthesis | >30% evasion possible; ensemble more robust | Core |
| **4** | Can we infer causality of attacks? | Granger causality on temporal features | Pilot framework for causal direction | Future |

---

## 🏗️ SYSTEM ARCHITECTURE (5-Module Ensemble)

```mermaid
Data Layer (wiki-talk + ogbn-mag)
    ↓
Temporal Graph Processor (monthly windowing, type decomposition)
    ↓
Temporal State Manager (feature history, autocorrelation)
    ↓
    ├─→ Rule-Based Detector (extend current 8 techniques)
    ├─→ Temporal Coordinator (RQ1: multi-window patterns)
    ├─→ Heterogeneous Analyzer (RQ2: type-aware attacks)
    └─→ Evasion Detector (RQ3: threshold avoidance)
    ↓
Ensemble Aggregator (weighted combination)
    ↓
Output: Attack Likelihood + Confidence + Target Nodes
    ↓
Benchmark Evaluator (F1, AUC, latency, transfer metrics)
```

**Weights:** Rule (30%) + Temporal (30%) + Heterogeneous (20%) + Evasion (20%)

---

## 📈 SUCCESS METRICS

### MVP (6 weeks)
| Metric | Target |
|--------|--------|
| Temporal coordination F1 | > 0.75 |
| False positive rate | < 5% |
| Detection latency | < 100ms/window |
| Code quality | 2000 LOC, documented |
| Reproducibility | Notebook + git |

### Full Version (16 weeks)
| Metric | Target |
|--------|--------|
| Temporal coordination F1 | > 0.85 |
| Heterogeneous attack F1 | > 0.70 |
| Adversarial evasion analysis | Quantified |
| False positive rate | < 3% |
| Cross-dataset transfer | > 70% (homogeneous), > 60% (heterogeneous) |
| Production deployability | Docker + pip package |

---

## 🗺️ IMPLEMENTATION TIMELINE

### MVP Phase (Weeks 1-6)
**Week 1-2:** Data processor + temporal windowing  
**Week 3-4:** Temporal pattern detector + state manager  
**Week 5-6:** Benchmark suite + evaluation metrics  
**Deliverables:** 2000 LOC, 8 outputs (code + analysis + docs)

### Full Phase (Weeks 7-16)
**Week 7-10:** Heterogeneous extension (ogbn-mag validation)  
**Week 11-14:** Adversarial + causal + GRU learner  
**Week 15-16:** Docker, pip package, Streamlit dashboard  
**Deliverables:** 5000+ LOC, 17 outputs (research paper + package + tools)

---

## 📚 DOCUMENT PURPOSES

| Document | Size | Audience | Key Info |
|----------|------|----------|----------|
| [QUICK_REFERENCE.md](QUICK_REFERENCE.md) | 5 min | Everyone | 1-page summary + success metrics |
| [DATASET_SELECTION_AND_PROJECT_BLUEPRINT.md](DATASET_SELECTION_AND_PROJECT_BLUEPRINT.md) | 20 pages | Architects/Researchers | Full design: datasets, RQs, architecture, deliverables |
| [DATASET_DOWNLOAD_GUIDE.md](DATASET_DOWNLOAD_GUIDE.md) | 10 pages | Developers | How to get & preprocess data with code |
| [IMPLEMENTATION_CHECKLIST.md](IMPLEMENTATION_CHECKLIST.md) | 15 pages | Developers | Phase-by-phase tasks with LOC targets |
| [SYSTEM_ARCHITECTURE.md](SYSTEM_ARCHITECTURE.md) | 10 pages | Architects | Module interfaces, data flows, APIs |
| [QUICK_REFERENCE.md](QUICK_REFERENCE.md) (this repo) | 2 pages | Decision makers | Timeline, budget, risks |

---

## ⚠️ KEY RISKS & MITIGATION

| Risk | Impact | Mitigation |
|------|--------|-----------|
| wiki-talk too sparse for temporal patterns | HIGH | Adjust window size; fallback to email-Eu-core |
| GRU overfitting on synthetic attacks | MEDIUM | Strong L2 regularization + real dynamics validation |
| Type patterns unclear in ogbn-mag | MEDIUM | Use citation-collaboration proxy attacks |
| Realistic evasion attack generation | MEDIUM | Adversarial policy gradient optimization |
| Memory constraints with large graphs | MEDIUM | Process in epochs; subgraph sampling |

---

## 🚀 HOW TO GET STARTED

### Step 1: Read (5 min)
```bash
cat QUICK_REFERENCE.md
```

### Step 2: Understand Context (30 min)
```bash
# Read sections 1-6 of comprehensive blueprint
cat DATASET_SELECTION_AND_PROJECT_BLUEPRINT.md | head -n 1500
```

### Step 3: Download Data (30-60 min)
```bash
bash DATASET_DOWNLOAD_GUIDE.md
python preprocess_temporal_data.py
```

### Step 4: Plan Implementation (30 min)
```bash
cat IMPLEMENTATION_CHECKLIST.md
# Review Week 1-2 tasks for Phase 1
```

### Step 5: Start Coding (Phase 1, Week 1)
```bash
# Implement data_processor_temporal.py
# See IMPLEMENTATION_CHECKLIST.md Phase 1 section for tasks
```

---

## 📞 SUPPORT & ESCALATION

**Questions about:**
- **Datasets?** See DATASET_DOWNLOAD_GUIDE.md sections 1-2
- **Architecture?** See SYSTEM_ARCHITECTURE.md or DATASET_SELECTION_AND_PROJECT_BLUEPRINT.md section 6
- **Implementation steps?** See IMPLEMENTATION_CHECKLIST.md
- **Research design?** See DATASET_SELECTION_AND_PROJECT_BLUEPRINT.md sections 3-5

**Blocking issues:**
1. Data loading problems → Debug with DATASET_DOWNLOAD_GUIDE.md verification checklist
2. Performance issues → Check IMPLEMENTATION_CHECKLIST.md troubleshooting
3. Design questions → Refer to DATASET_SELECTION_AND_PROJECT_BLUEPRINT.md problem statement

---

## 🎓 LEARNING RESOURCES

### Recommended Background Reading
- Waniek et al. 2018: "Network Hiding Detection" (ROAM, DICE, etc.)
- Waniek et al. 2021: "Temporal Network Hiding" (T-ROAM, TAME, FADE)
- Dey & Medya 2019: "Structural Hiding" (GUARDIAN, SELADON, SHRINK)
- OGB Paper: Open Graph Benchmark (ogbn-mag characteristics)

### Temporal Analysis
- Pandas time-series operations
- Statsmodels ACF/PACF computation
- NetworkX centrality measures

### Heterogeneous Graphs
- PyTorch Geometric (HeteroData, subgraph extraction)
- Multi-relational graph decomposition

---

## 📝 VERSION HISTORY

- **v1.0** (Mar 25, 2026): Initial project blueprint
  - Dataset selection complete
  - Problem statement formalized
  - 4 research questions defined
  - System architecture designed
  - MVP & Full version roadmap
  - 5 comprehensive documents created

---

## 🎯 Next Milestone Checklist

- [ ] **All stakeholders** read QUICK_REFERENCE.md
- [ ] **Architects** review DATASET_SELECTION_AND_PROJECT_BLUEPRINT.md
- [ ] **Developers** download and preprocess datasets (DATASET_DOWNLOAD_GUIDE.md)
- [ ] **Project lead** schedule kickoff: Phase 1 Week 1 start
- [ ] **Team** commit to MVP timeline (6 weeks)

---

## 📄 Document Metadata

| Attribute | Value |
|-----------|-------|
| **Project Name** | Temporal & Heterogeneous Network Hiding Detection |
| **Status** | ✅ Planning Complete, ⏳ Implementation Ready |
| **Start Date** | [To be scheduled] |
| **MVP Completion** | 6 weeks from start |
| **Full Completion** | 16 weeks from start |
| **Repository** | /Users/Aadit/Documents/Projects/Social_information_network/example_SocialInfoNetwork |
| **Primary Dataset** | wiki-talk-temporal (SNAP) |
| **Secondary Dataset** | ogbn-mag (OGB) |
| **Team Size** | 1-2 developers (estimated) |
| **Total Effort** | ~400-500 dev hours |

---

## 🔗 Quick Links

- **Read first:** [QUICK_REFERENCE.md](QUICK_REFERENCE.md)
- **Full plan:** [DATASET_SELECTION_AND_PROJECT_BLUEPRINT.md](DATASET_SELECTION_AND_PROJECT_BLUEPRINT.md)
- **Get data:** [DATASET_DOWNLOAD_GUIDE.md](DATASET_DOWNLOAD_GUIDE.md)
- **Start coding:** [IMPLEMENTATION_CHECKLIST.md](IMPLEMENTATION_CHECKLIST.md)

---

**Last Updated:** March 25, 2026  
**Prepared by:** Analysis & Planning Phase  
**Status:** Ready for Implementation  

