# Implementation Checklist & Next Steps

## PRE-IMPLEMENTATION SETUP (Do First!)

- [ ] **Review** QUICK_REFERENCE.md (2 min overview)
- [ ] **Read** DATASET_SELECTION_AND_PROJECT_BLUEPRINT.md sections 1-3 (problem understanding)
- [ ] **Download** wiki-talk-temporal and ogbn-mag datasets (follow DATASET_DOWNLOAD_GUIDE.md)
- [ ] **Verify** both datasets load correctly into Python
- [ ] **Create** `data/raw/` and `data/processed/` directories
- [ ] **Run** preprocess scripts to create temporal snapshots
- [ ] **Verify** snapshots/subgraphs saved to `data/processed/`

---

## MVP IMPLEMENTATION PHASES

### PHASE 1: Foundation (Week 1-2)

#### Module 1.1: Data Processor
**File:** `data_processor_temporal.py` (500 LOC target)

**Tasks:**
- [ ] Create `TemporalGraphProcessor` class
- [ ] Implement `ingest_temporal_data()` for wiki-talk monthly windows
- [ ] Implement `extract_features_temporal()` for basic metrics
  - [ ] Betweenness centrality (time-series)
  - [ ] Clustering coefficient (time-series)
  - [ ] Modularity (time-series)
  - [ ] Degree distribution (time-series)
  - [ ] Average shortest path (time-series)
- [ ] Implement `extract_heterogeneous_features()` stub (for future)
- [ ] **Test:** Load 12 months of wiki-talk, verify feature extraction
- [ ] **Commit:** `git add data_processor_temporal.py && git commit -m "Add temporal graph processor - data loading and feature extraction"`

**Key Tests:**
```python
processor = TemporalGraphProcessor()
snapshots = processor.ingest_temporal_data(wiki_data, window_size='1M')
assert len(snapshots) == 180  # 15 years of months
features = processor.extract_features_temporal(snapshots)
assert features.shape == (180, num_features)  # time × features
```

---

#### Module 1.2: Update Current Detector
**File:** Extend `hiding_pattern_detector.py` to `detector_temporal_ensemble.py` (100 LOC additions)

**Tasks:**
- [ ] Copy `hiding_pattern_detector.py` → `detector_temporal_ensemble.py`
- [ ] Add `TemporalPatternAnalyzer` class
- [ ] Implement `detect_temporal_coordination()` method stub
- [ ] Add `TemporalState` class (simplified version)
- [ ] **Test:** Ensure current 8 rules still work
- [ ] **Commit:** `git add detector_temporal_ensemble.py && git commit -m "Extend detector with temporal pattern analyzer skeleton"`

---

### PHASE 2: Temporal Detection (Week 3-4)

#### Module 2.1: Temporal State Manager
**File:** `temporal_state_manager.py` (300 LOC)

**Tasks:**
- [ ] Create `TemporalState` class with sliding window buffer
- [ ] Implement `update()` to append new window features
- [ ] Implement `get_feature_history()` to retrieve time-series
- [ ] Implement `get_temporal_derivative()` for 1st-order differences
- [ ] Implement `compute_autocorrelation()` using statsmodels
- [ ] Implement `update_baseline_dynamics()` for seasonality model
- [ ] **Test:** 
  - [ ] Load 12 snapshots, verify feature history
  - [ ] Compute ACF, verify reasonable values
  - [ ] Test derivative computation
- [ ] **Commit:** `git add temporal_state_manager.py && git commit -m "Add temporal state manager with autocorrelation analysis"`

---

#### Module 2.2: Temporal Pattern Analyzer
**File:** Implement in `detector_temporal_ensemble.py` (200 LOC addition)

**Tasks:**
- [ ] Implement `TemporalPatternAnalyzer.detect_change_pattern()`
  - [ ] Classify as: 'monotonic_decrease', 'plateau', 'recovery', 'random', 'cyclic'
  - [ ] Use change-point detection (e.g., PELT algorithm)
- [ ] Implement `detect_temporal_coordination()` full method
  - [ ] Compute ACF on each feature
  - [ ] Score based on autocorrelation strength
  - [ ] Classify change patterns
  - [ ] Return coordination_score array (T,)
- [ ] Implement `_score_coordination()` helper
- [ ] **Test:**
  - [ ] Test on synthetic coordinated attacks (monotonic decrease followed by plateau)
  - [ ] Test on baseline natural dynamics (random fluctuation)
  - [ ] Verify coordination score correlates with attack presence
- [ ] **Commit:** `git add detector_temporal_ensemble.py && git commit -m "Implement temporal coordination detection - RQ1 foundation"`

---

### PHASE 3: Benchmark & Evaluation (Week 5-6)

#### Module 3.1: Attack Synthesis
**File:** `benchmark_protocol.py` part 1 (400 LOC)

**Tasks:**
- [ ] Create `AttackGenerator` class
- [ ] Implement `generate_coordinated_roam_attacks()` (30% of 100)
  - [ ] Multi-window ROAM sequences
  - [ ] Controlled delta values
- [ ] Implement `generate_type_aware_attacks()` (30% of 100)
  - [ ] Require type information (stub for now)
- [ ] Implement `generate_evasion_attacks()` (20% of 100)
  - [ ] Keep features above detection thresholds
  - [ ] Use constraint-aware edge removal
- [ ] Implement `generate_baseline_attacks()` (20% of 100)
  - [ ] Pure natural dynamics (no attack)
- [ ] **Test:** Generate 10 attacks, verify signatures
- [ ] **Commit:** `git add benchmark_protocol.py && git commit -m "Add synthetic attack generator for benchmark protocol"`

---

#### Module 3.2: Evaluation Metrics
**File:** `benchmark_protocol.py` part 2 (200 LOC)

**Tasks:**
- [ ] Create `BenchmarkEvaluator` class
- [ ] Implement precision, recall, F1 computation
- [ ] Implement AUC-ROC computation
- [ ] Implement detection latency measurement
- [ ] Implement "temporal lag" (windows until detection)
- [ ] **Test:** Evaluate dummy predictions vs labels
- [ ] **Commit:** `git add benchmark_protocol.py && git commit -m "Add evaluation metrics - precision, recall, F1, AUC"`

---

#### Module 3.3: Main Benchmark Script
**File:** `run_benchmark_mvp.py` (200 LOC)

**Tasks:**
- [ ] Load preprocessed wiki-talk snapshots
- [ ] Instantiate all components (processor, detector, evaluator)
- [ ] Generate 100 synthetic attacks
- [ ] Apply attacks to random nodes
- [ ] Create ground truth labels (70:20:10 train:val:test split)
- [ ] Run detector on each snapshot
- [ ] Compute evaluation metrics
- [ ] Generate results report (JSON)
- [ ] **Test:** End-to-end pipeline works
- [ ] **Verify:**
  - [ ] F1 > 0.75 on test set
  - [ ] FPR < 5%
  - [ ] Latency < 100ms per window
- [ ] **Commit:** `git add run_benchmark_mvp.py && git commit -m "Add MVP benchmark script - end-to-end pipeline"`

---

### PHASE 4: Analysis & Reporting (Week 5-6, parallel)

#### Deliverable 4.1: Jupyter Notebook
**File:** `temporal_analysis_demo.ipynb`

**Cells:**
1. [ ] Setup & load data (wiki-talk, ogbn-mag)
2. [ ] Visualize feature time-series (3-4 plots)
3. [ ] Show coordinated attack example (before/after comparison)
4. [ ] Show detection scores over time (heatmap)
5. [ ] Compare baseline vs attack dynamics (statistical summary)
6. [ ] Display benchmark results (metrics table, plots)
7. [ ] Interpretation & findings

**Test:** Run all cells end-to-end without errors
**Commit:** `git add temporal_analysis_demo.ipynb && git commit -m "Add temporal analysis demo notebook with visualizations"`

---

#### Deliverable 4.2: Results Report
**File:** `MVP_RESULTS_REPORT.md` (10 pages)

**Content:**
- [ ] Executive summary (1 page)
- [ ] Method descriptions (2 pages):
  - [ ] Rule-based detector (current)
  - [ ] Temporal coordination detector (new)
  - [ ] Ensemble aggregation
- [ ] Experimental setup (1 page)
- [ ] Results & findings (4 pages):
  - [ ] Precision/Recall curves
  - [ ] F1 scores per method
  - [ ] Temporal lag analysis
  - [ ] Detection latency profile
  - [ ] False positive rate on natural dynamics
- [ ] RQ1 findings (1 page)
- [ ] Recommendations (1 page)

**Commit:** `git add MVP_RESULTS_REPORT.md && git commit -m "Add MVP results report - baseline method comparison"`

---

#### Deliverable 4.3: Documentation
**File:** Refine `SYSTEM_ARCHITECTURE.md`

**Tasks:**
- [ ] Verify matches actual implementation
- [ ] Add code snippets from actual modules
- [ ] Update data flow diagrams
- [ ] Add API reference for all classes
- [ ] Commit:** `git add SYSTEM_ARCHITECTURE.md && git commit -m "Update system architecture documentation with implementation details"`

---

## MVP SUCCESS CRITERIA ✅

- [ ] **Code Quality**
  - [ ] 2000 LOC total (data_processor + detector + benchmark + state_mgr)
  - [ ] All functions documented (docstrings)
  - [ ] No syntax errors (tested end-to-end)
  - [ ] 4 modules: `data_processor_temporal.py`, `detector_temporal_ensemble.py`, `temporal_state_manager.py`, `benchmark_protocol.py`

- [ ] **Performance**
  - [ ] F1 score > 0.75 on test set
  - [ ] False positive rate < 5%
  - [ ] Detection latency < 100ms/window on CPU

- [ ] **Deliverables** (8 total)
  - [ ] ✅ `data_processor_temporal.py` (500 LOC)
  - [ ] ✅ `detector_temporal_ensemble.py` (800 LOC)
  - [ ] ✅ `benchmark_protocol.py` (600 LOC)
  - [ ] ✅ `temporal_state_manager.py` (300 LOC)
  - [ ] ✅ `temporal_analysis_demo.ipynb`
  - [ ] ✅ `MVP_RESULTS_REPORT.md`
  - [ ] ✅ `SYSTEM_ARCHITECTURE.md` (updated)
  - [ ] ✅ `BENCHMARK_RESULTS.json`

- [ ] **Reproducibility**
  - [ ] All code committed to git
  - [ ] Notebook runs without manual intervention
  - [ ] Results can be regenerated from config

---

## FULL VERSION IMPLEMENTATION (Weeks 7-16)

### Phase 5: Heterogeneous Extension (Week 7-10)

**Modules to add:**
- [ ] `heterogeneous_attack_detector.py` (800 LOC)
  - Type-aware feature extraction
  - Type-pair imbalance scoring
  - Cross-type bridge analysis
- [ ] Load ogbn-mag and create 3 subgraph levels
- [ ] Test RQ2: Type-aware attacks show >20% metric asymmetry
- [ ] Commit: "Add heterogeneous attack detector - RQ2 implementation"

---

### Phase 6: Adversarial & Causal (Week 11-14)

**Modules to add:**
- [ ] `adversarial_robustness_tester.py` (600 LOC)
  - Threshold-aware attack synthesis
  - Evasion detection
- [ ] `learned_detector_gru.py` (500 LOC)
  - GRU-based anomaly detector
  - Training pipeline
- [ ] `causal_attribution_framework.py` (700 LOC)
  - Granger causality analysis
  - Intervention detection (pilot)
- [ ] `transfer_learning_pipeline.py` (400 LOC)
  - Domain adaptation from wiki-talk → ogbn-mag
  - Progressive heterogeneity testing
- [ ] Commit: "Add adversarial, learned, and causal detection modules"

---

### Phase 7: Integration & Package (Week 15-16)

- [ ] Full test suite
- [ ] Docker container
- [ ] Pip-installable package
- [ ] Streamlit web dashboard
- [ ] Complete documentation

---

## GIT WORKFLOW

**Each phase completion:**
```bash
git add <files>
git commit -m "Clear message describing phase completion"
git log --oneline  # Verify commits
```

**Progress tracking:** After each major module, commit to create checkpoint.

---

## QUICK COMMAND REFERENCE

```bash
# Main analysis directory
cd /Users/Aadit/Documents/Projects/Social_information_network/example_SocialInfoNetwork

# Check git status
git status
git log --oneline | head -20

# Run preprocessing (if needed)
python preprocess_temporal_data.py

# Run MVP benchmark (once ready)
python run_benchmark_mvp.py

# Open Jupyter
jupyter notebook temporal_analysis_demo.ipynb

# Push to remote
git push origin main
```

---

## BLOCKERS & ESCALATION

If you encounter issues:

1. **Data loading:** Check DATASET_DOWNLOAD_GUIDE.md
2. **Speed issues:** Profile with `cProfile`; consider subsampling
3. **Memory issues:** Process data in chunks; reduce window size
4. **Performance below targets:** Check detection thresholds; revisit feature engineering
5. **Conceptual:** Refer back to DATASET_SELECTION_AND_PROJECT_BLUEPRINT.md sections 3-4

---

## LONG-TERM GOALS

**After MVP (6 weeks):**
- Validate temporal coordination detection in real scenarios
- Prepare for heterogeneous extension

**After Full Version (16 weeks):**
- Publish research findings
- Deploy production detector
- Establish benchmark for network hiding research

---

**Status:** Ready to Start  
**Timeline:** 6 weeks MVP, 16 weeks full  
**Estimated Effort:** ~400-500 development hours  

