# Network Hiding Detection Extension: Dataset Selection & Project Blueprint

## Executive Summary
Recommended **primary dataset: wiki-talk-temporal** + **secondary validation: ogbn-mag (heterogeneous)**

This pairing enables temporal attack detection on authentic interaction networks while validating across heterogeneous entity types and relationship semantics.

---

## 1. FINAL RECOMMENDED DATASET PAIR

### Primary Dataset: **wiki-talk-temporal**
**Why:** Authentic temporal interaction network with natural dynamics

| Feature | Specification |
|---------|---|
| **Nodes** | ~2.4M Wikipedia users |
| **Edges** | ~63M talk page interactions (directed, weighted by volume) |
| **Time Span** | 15+ years (2001-2019) granular timestamps |
| **Dynamics** | Natural user activity patterns, seasonal variations, temporal dependencies |
| **Advantages** | Real hiding scenarios (vandalism suppression, platform manipulation), temporal causality preservation, dense timestamps enable precise attack window analysis |
| **Community Structure** | Emergent (discussion groups, revert wars, edit wars) |
| **Heterogeneity** | User types naturally vary (bots, admins, vandals, legitimate editors) |

### Secondary Validation Dataset: **ogbn-mag (heterogeneous)**
**Why:** Validates generalization across different entity types and relationship semantics

| Feature | Specification |
|---------|---|
| **Nodes** | ~228K papers, ~1.6M authors, ~35K venues (3 types) |
| **Edge Types** | Multiple: paper-author, author-collaboration, paper-venue, citation chains |
| **Structure** | Directed DAG with temporal ordering (publication dates) |
| **Dynamics** | Citation evolution reflects research communities & influence hiding |
| **Advantages** | Rich type information, multiple relationship semantics, natural temporal progression (publications ordered by date), enables testing attack detection on diverse entity relationships |
| **Community Structure** | Research fields/subfields with explicit temporal evolution |

### Alternative Secondary (if heterogeneity not primary concern): **soc-sign-bitcoin-otc**
- If you want transaction-specific temporal dynamics with explicit trust/distrust semantics
- 6k nodes, 35k signed edges with time information
- Better for adversarial attack scenarios (explicit distrust)

---

## 2. DATASET COMPARISON MATRIX

```
Criterion                    | wiki-talk  | ogbn-mag   | ogbl-collab| soc-Reddit | email-Eu
Temporal Granularity         | EXCELLENT  | GOOD       | POOR       | MODERATE   | GOOD
Real-world Authenticity      | EXCELLENT  | EXCELLENT  | GOOD       | EXCELLENT  | GOOD
Heterogeneity Support        | NATURAL    | DESIGNED   | LIMITED    | LIMITED    | NONE
Time-Series Length           | EXCELLENT  | GOOD       | POOR       | MODERATE   | POOR
Attack Detectability         | EXCELLENT  | GOOD       | MODERATE   | GOOD       | MODERATE
Community Structure Clarity  | NATURAL    | EXPLICIT   | EXPLICIT   | EMERGENT   | EMERGENT
Temporal Dependencies        | STRONG     | STRONG     | WEAK       | STRONG     | MODERATE
Attribution/Attribution Bias | LOW        | MODERATE   | LOW        | MODERATE   | HIGH
Scale Appropriateness        | LARGE      | LARGE      | MEDIUM     | LARGE      | MEDIUM
Node Type Diversity          | IMPLICIT   | EXPLICIT   | NONE       | IMPLICIT   | NONE
```

### Why NOT the others for primary:
- **ogbl-citation2**: Static snapshot, minimal temporal information, not suitable for temporal attack detection
- **ogbl-collab**: Limited temporal metadata (only years), insufficient for precise attack window analysis
- **soc-RedditHyperlinks**: Excellent temporal data but limited community diversity; better as tertiary validation
- **act-mooc**: Bounded time window, specific to educational context, less general
- **com-DBLP**: Historical data without precise timestamps for temporal attacks
- **email-Eu-core**: Organizational network, limited diversity in attack patterns; potential attribution bias

---

## 3. PRECISE PROBLEM STATEMENT

### Context
Current rule-based network hiding detectors (ROAM, DICE, GUARDIAN, SELADON, SHRINK, T-ROAM, TAME, FADE) identify hiding **post-hoc** through signature matching on static snapshots or simple temporal windowing.

### Problem Gap
1. **Temporal Vulnerability**: Attacks spanning multiple time windows with coordinated hiding (e.g., distributed removal across time) are not detected
2. **Heterogeneity Blindness**: Attacks exploiting different node/edge type semantics (e.g., hiding influence through diverse relationship paths) are missed
3. **Adversarial Adaptivity**: No framework to detect evolved hiding techniques that deliberately avoid known detection rule signatures
4. **Causality Uncertainty**: Cannot distinguish legitimate temporal dynamics from deliberate manipulation without causal inference

### Formal Problem Statement

**Given:**
- Temporal heterogeneous network $G = (V, E, T, \tau_{type}, \theta_{attr})$
  - $V$: heterogeneous nodes with type $\tau_{type}(v) \in \{\text{user, author, venue, ...}\}$
  - $E$: heterogeneous edges with semantics $\theta_{attr}(e) \in \{\text{collaborates, cites, discusses, ...}\}$
  - $T = \{t_1, ..., t_n\}$: temporal sequence
  - Time-indexed snapshots $G^{(t)}$

**Detect:**
- Multi-step coordinated attacks $A = \{\alpha_1, \alpha_2, ..., \alpha_k\}$ where $\alpha_i \in \{\text{remove}, \text{add}, \text{redirect}, \text{retime}\}$ that:
  1. Operate across multiple time windows (temporal coordination)
  2. Target specific node/edge type combinations (heterogeneous targeting)
  3. Evade established detection rules through adaptive obfuscation
  4. Maintain plausible deniability (appear as noise in legitimate dynamics)

**Constrain:**
- False positive rate $< 5\%$ on real network dynamics (no over-detection)
- Response latency $< 100ms$ for detection on modern CPU (deployable)
- Graceful degradation when heterogeneity unavailable (backward compatible)

---

## 4. RESEARCH QUESTIONS & HYPOTHESES

### Primary RQ1: Temporal Coordination Detection
**Question:** Can temporal patterns of coordinated multi-window attacks be distinguished from bursty legitimate activity?

**Hypothesis 1a (H1a):**
> Coordinated hiding attacks exhibit characteristic inter-window correlation patterns (e.g., sequential reductions followed by normalization) that differ statistically from Poisson-like legitimate activity.

**Test Design:** Compare autocorrelation functions and spectral analysis of feature time-series (betweenness, clustering coefficient, modularity) between:
- Natural temporal variations in wiki-talk (baseline)
- Synthesized coordinated attacks (ROAM sequences, T-ROAM+TAME combinations)
- Single-window attacks (null hypothesis)

**Expected Outcome:** Correlation length > 3 windows for attacks vs. < 1 window for legitimate activity

---

### Secondary RQ2: Heterogeneous Attack Semantics  
**Question:** Do attacks targeting specific node/edge type combinations have detectable signatures distinct from same-type attacks?

**Hypothesis 2a (H2a):**
> Cross-type attacks (e.g., hiding author influence in author→paper→venue paths in ogbn-mag) create unbalanced metric changes compared to same-type attacks.

**Test Design:** Decompose network metrics by type:
- Type-specific centrality: $C^{(t)}(v) = \sum_{u: \tau(u)=t} C(u,v)$
- Type-pair edge ratios: $E_{ratio}(t_1, t_2) = |E(t_1, t_2)| / |E(t_1) \cup E(t_2)|$
- Cross-type reachability: $R^{cross}(t_1 \to t_2)$

Compare signatures on og4n-mag with manual type-aware attacks vs. type-blind attacks

**Expected Outcome:** Type-aware attacks show $> 20\%$ asymmetry in metric changes across type-pairs

---

### Tertiary RQ3: Adversarial Robustness
**Question:** How brittle are rule-based detection signatures to adversarially designed attacks?

**Hypothesis 3a (H3a):**
> Rule-based detectors have $> 30\%$ evasion rate when attackers know detection thresholds; probabilistic ensemble methods achieve $< 10\%$ evasion.

**Test Design:** 
1. Train on wiki-talk with known rules
2. Synthesize attacks targeting signature constraints (e.g., keep $\Delta BC < -0.10$)
3. Measure detection rate across methods

**Expected Outcome:** Quantify rule brittleness; motivate shift to ensemble/learned detectors

---

### Exploratory RQ4: Causal Attribution  
**Question:** Can we infer whether observed temporal changes are due to attacks vs. natural dynamics?

**Hypothesis 4a (H4a):**
> Causal inference on temporal intervention points (e.g., Granger causality, synthetic interventions) identifies attack windows with $> 80\%$ precision.

**Test Design:** Apply Granger causality on feature time-series; compare causal peaks to known attacks

**Expected Outcome:** Pilot framework for causal attack attribution (scope for future work)

---

## 5. MINIMAL VIABLE BENCHMARK PROTOCOL

### Benchmark Design

```
Workflow:
1. Data Preparation (wiki-talk primary)
2. Synthetic Attack Generation 
3. Baseline Method Evaluation
4. Temporal Coordination Metrics
5. Cross-Dataset Validation (ogbn-mag secondary)
```

### Phase 1: Data Preparation

**wiki-talk-temporal:**
```
- Temporal Windows: Month-based aggregation (15 years = 180 snapshots)
- Subgraph Sampling: Focus on discussions with >100 participants/month (reduce noise)
- Filtering: Remove isolated components, keep largest connected component
- Ground Truth: Identify "revert wars" as known coordinated hiding (edit wars = attacks)
```

**ogbn-mag:**
```
- Temporal Ordering: Group by publication year (40 years)
- Decomposition: Extract 3 heterogeneous subgraphs
  - Homogeneous: Paper-citation network only
  - Heterogeneous: Full paper-author-venue graph
  - Mixed: Paper-author (remove venue to test partial heterogeneity)
```

### Phase 2: Synthetic Attack Generation

**For wiki-talk (primary benchmark):**
```python
def generate_benchmark_attacks(G_temporal, num_attacks=100):
    attacks = []
    
    # Temporal Coordination Attacks
    for _ in range(30):  # 30% temporal coordinated
        window_sequence = random_window_pairs(G_temporal)
        attack = {
            'type': 'coordinated_roam',
            'windows': window_sequence,
            'target_nodes': sample(G.nodes(), k=5),
            'technique_sequence': ['ROAM', 'ROAM', 'TAME'],
            'parameters': {...}
        }
        attacks.append(attack)
    
    # Heterogeneous Type-Aware Attacks
    for _ in range(30):  # 30% type-exploiting
        attack = {
            'type': 'multi_type_roam',
            'source_types': ['vandal', 'admin'],  # exploit type differences
            'target_types': ['legitimate_user'],
            'technique': 'ROAM',
        }
        attacks.append(attack)
    
    # Adversarial Evasion Attacks  
    for _ in range(20):  # 20% evasion-aware
        attack = {
            'type': 'threshold_aware_roam',
            'constraints': {
                'keep_delta_bc_above': -0.08,  # under known threshold
                'maintain_clustering': True,
            },
            'technique': 'SHRINK'
        }
        attacks.append(attack)
    
    # Baseline Natural Dynamics
    for _ in range(20):  # 20% baseline (no attack)
        attacks.append({'type': 'baseline_natural_dynamics'})
    
    return attacks
```

**Application:**
```
- Apply attacks to 100 random target nodes
- Create ground truth labels
- Inject attacks at random time windows
- Maintain 70:20:10 train:validation:test split temporal
```

### Phase 3: Baseline Method Evaluation

**Three-tier baseline:**

| Tier | Method | Reference | Complexity |
|------|--------|-----------|------------|
| **Tier 1 (Rule)** | Current detector (8 techniques) | Current work | O(n³) per window |
| **Tier 2 (Temporal)** | Augmented: Rule-based + temporal correlation features | Extension | O(n³ × T) |
| **Tier 3 (Learned)** | GRU-based anomaly detection on feature sequences | SOTA | O(n² × T × hidden) |

**Evaluation Metrics:**
```
- Precision / Recall / F1-score (attack vs. baseline)
- AUC-ROC (ranking attacks by confidence)
- Detection Latency (ms per snapshot)
- Temporal Lag: windows until detection after attack start
- Cross-dataset Transferability (wiki-talk → ogbn-mag) 
- False Positive Rate on natural dynamics
```

### Phase 4: Temporal Coordination Metrics

**Definition:** Metrics to quantify how attack signatures evolve across time windows

```python
# Metric 1: Feature Correlation Persistence
FeatureCorrelationPersistence = mean([
    abs(corr(feature[t], feature[t+k]))
    for t in range(T-k) for k in [1,2,3]
])  
# Higher for coordinated attacks

# Metric 2: Signature Consistency Across Windows  
SignatureConsistency = detection_rule_match_rate
# Coordinated attacks maintain consistent rule matches across windows

# Metric 3: Inter-window Feature Change  
InterWindowChange = mean(abs(feature[t+1] - feature[t]))
# Attacks show structured changes (monotonic decrease, then plateau)
# vs. random fluctuation in natural dynamics

# Metric 4: Temporal Attack Signature (TAS) Score
TAS = weighted_sum([
    detection_rule_match,
    feature_autocorrelation,
    inter_window_consistency,
    deviation_from_baseline_dynamics
])
```

### Phase 5: Cross-Dataset Validation Protocol

**Transfer Learning:**
```
1. Train on wiki-talk-temporal (primary)
2. Validate on ogbn-mag subgraphs:
   a. Homogeneous (citation-only): Direct transfer
   b. Mixed (paper-author): Partial heterogeneity
   c. Full (paper-author-venue): Full heterogeneity
3. Measure performance degradation → heterogeneity impact
```

**Metric Comparison:**
```
Transfer Performance = F1_wiki_train / F1_ogbn_mag_test

Expected:
- Homogeneous subgraph: >90% relative performance
- Mixed heterogeneity: 70-85% relative performance  
- Full heterogeneity: 50-70% relative performance (indicates needed adaptation)
```

---

## 6. SYSTEM ARCHITECTURE MODULES

### Architecture Overview

```
┌─────────────────────────────────────────────────────────────────────┐
│                     Network Hiding Attack Detector MVP               │
└─────────────────────────────────────────────────────────────────────┘
                                    │
        ┌───────────────────────────┼───────────────────────────┐
        │                           │                           │
    ┌──────────────┐           ┌────────────┐            ┌──────────────┐
    │ Data Layer   │           │ Detection  │            │ Validation & │
    │              │           │ Pipeline   │            │ Reporting    │
    └──────────────┘           └────────────┘            └──────────────┘
         │                           │                          │
         └───────────────────────────┼──────────────────────────┘
                                     │
                           ┌─────────────────────┐
                           │   Temporal State    │
                           │   Management        │
                           └─────────────────────┘
```

### Module 1: Data Processing Layer
**Responsibility:** Temporal graph ingestion, feature extraction, heterogeneity handling

**Components:**

```python
class TemporalGraphProcessor:
    """Pipeline for heterogeneous temporal graphs"""
    
    def __init__(self):
        self.temporal_snapshots = {}
        self.node_type_map = {}
        self.edge_type_map = {}
        self.feature_history = defaultdict(list)
    
    def ingest_temporal_data(
        self, 
        edge_stream,           # [(t, u, v, edge_type), ...]
        node_types,            # {node: type}
        window_size='1M'       # temporal window
    ) -> Dict[int, nx.Graph]:
        """Creates temporal snapshots with type information"""
        pass
    
    def extract_features_temporal(
        self,
        snapshots: Dict[int, nx.Graph],
        feature_list: List[str] = None
    ) -> pd.DataFrame:
        """
        Extract features for each snapshot:
        - Static: betweenness, clustering, modularity
        - Temporal Derived: Δfeature, autocorr, trend
        - Type-aware: type-specific centrality, cross-type ratios
        
        Returns: (T, num_features) DataFrame
        """
        pass
    
    def extract_heterogeneous_features(
        self,
        snapshots: Dict,
        node_type_map,
        edge_type_map
    ) -> Dict[str, np.ndarray]:
        """
        Type-aware decomposition:
        - Per-type subgraph metrics
        - Cross-type bridge metrics
        - Type-specific centrality rankings
        
        Returns: {feature_name: (T, num_nodes_of_type)}
        """
        pass

class TemporalWindow:
    """Single time window representation"""
    
    def __init__(self, window_id, timestamp_range, graph):
        self.id = window_id
        self.timestamp_range = timestamp_range  # (start, end)
        self.graph = graph
        self.features = {}
        self.metrics = {}
        self.anomaly_score = None
    
    def compute_statistics(self):
        """Compute window-level statistics for seasonality/baseline"""
        pass
```

---

### Module 2: Detection Pipeline
**Responsibility:** Rule-based + temporal ensemble detection

**Components:**

```python
class TemporalHidingDetector:
    """Multi-method ensemble for temporal+heterogeneous attack detection"""
    
    def __init__(self, detection_rules_config):
        # Rule-based detector components
        self.rule_detector = RuleBasedDetector(detection_rules_config)
        
        # Temporal pattern analyzer
        self.temporal_analyzer = TemporalPatternAnalyzer()
        
        # Heterogeneous attack analyzer
        self.heterogeneous_analyzer = HeterogeneousAttackAnalyzer()
        
        # Learned detector (GRU on feature sequences)
        self.learned_detector = LearnedAnomalyDetector()
        
        # Ensemble combiner
        self.ensemble_combiner = EnsembleAggregator(
            weights={'rule': 0.3, 'temporal': 0.3, 'heterogeneous': 0.2, 'learned': 0.2}
        )
    
    def detect_temporal_coordination(
        self,
        features_history: pd.DataFrame,  # T x feature_dim
        window_size: int = 3             # detect attacks over k windows
    ) -> np.ndarray:
        """
        RQ1: Detect if features show coordinated multi-window patterns
        
        Returns:
        - coordination_score[t]: 0-1 score for window t being part of coordinated attack
        - temporal_signature: characteristic pattern detected
        """
        # Compute autocorrelation
        acf = compute_acf(features_history, nlags=window_size)
        
        # Detect structured vs. random changes
        change_patterns = self.temporal_analyzer.classify_change_pattern(
            features_history,
            patterns=['monotonic_decrease', 'plateau', 'recovery', 'random', 'cyclic']
        )
        
        # Score coordination
        coordination_score = self._score_coordination(acf, change_patterns)
        
        return coordination_score, change_patterns
    
    def detect_heterogeneous_attacks(
        self,
        snapshots: Dict[int, nx.Graph],
        node_type_map,
        edge_type_map,
        type_features: Dict[str, np.ndarray]
    ) -> Dict:
        """
        RQ2: Detect attacks exploiting heterogeneous type semantics
        
        Returns:
        - type_specific_scores: per-type and cross-type attack likelihood
        - targeted_types: (source_type, target_type) pairs showing anomalies
        """
        imbalances = {}
        
        for edge_type, features in type_features.items():
            # Type-specific metric changes
            delta_metrics = np.diff(features, axis=0)
            
            # Detect asymmetric changes (characteristic of type-aware attacks)
            imbalance = self.heterogeneous_analyzer.compute_type_imbalance(
                delta_metrics,
                baseline_variance=self._compute_baseline_variance(edge_type)
            )
            imbalances[edge_type] = imbalance
        
        type_scores = self.heterogeneous_analyzer.score_heterogeneous_attack(imbalances)
        
        return {
            'per_type_scores': type_scores,
            'anomalous_type_pairs': self._identify_anomalous_type_pairs(type_scores),
            'type_imbalances': imbalances
        }
    
    def detect_adversarial_evasion(
        self,
        rule_match_history: np.ndarray,  # T x num_rules
        features_history: pd.DataFrame
    ) -> np.ndarray:
        """
        RQ3: Detect attacks deliberately avoiding known detection rules
        
        Strategy: Perfect evasion would score 0 on ALL rules, which is itself anomalous
        
        Returns:
        - evasion_score[t]: 0-1 likelihood of deliberate evasion
        """
        # Compute "too good to be true" metric
        rule_match_min = np.min(rule_match_history, axis=1)  # Most suspicious rule
        
        # Statistical anomaly: sudden drop in all rule matches = evasion signal
        evasion_score = self._detect_simultaneous_rule_evasion(rule_match_history)
        
        return evasion_score
    
    def detect(
        self,
        snapshots: Dict[int, nx.Graph],
        node_type_map=None,
        edge_type_map=None,
        return_components: bool = False
    ) -> Dict:
        """
        Main detection method: ensemble all sub-detectors
        
        Returns:
        {
            'ensemble_score': [0-1 per window],
            'detection_confidence': confidence value,
            'likely_targets': [node_ids],
            'attack_type_hypothesis': str,
            'temporal_stage': str,  # 'early', 'active', 'cover_tracks'
        }
        """
        # Extract features
        features_history = self._extract_features(snapshots)
        
        # Rule-based detection
        rule_scores = self.rule_detector.detect(snapshots)
        
        # Temporal coordination detection
        temporal_scores, temporal_sig = self.detect_temporal_coordination(
            features_history, window_size=3
        )
        
        # Heterogeneous attack detection (if type info available)
        hetero_scores = None
        if node_type_map and edge_type_map:
            hetero_results = self.detect_heterogeneous_attacks(
                snapshots, node_type_map, edge_type_map, 
                self._extract_type_features(snapshots, node_type_map, edge_type_map)
            )
            hetero_scores = hetero_results['per_type_scores']
        
        # Adversarial evasion detection
        evasion_scores = self.detect_adversarial_evasion(
            self._rule_match_history(rule_scores),
            features_history
        )
        
        # Ensemble combination
        ensemble_score = self.ensemble_combiner.combine({
            'rule': rule_scores,
            'temporal': temporal_scores,
            'heterogeneous': hetero_scores,
            'evasion': evasion_scores
        })
        
        return {
            'ensemble_score': ensemble_score,
            'rule_scores': rule_scores,
            'temporal_scores': temporal_scores if return_components else None,
            'heterogeneous_scores': hetero_scores if return_components else None,
            'evasion_scores': evasion_scores if return_components else None,
            'temporal_signature': temporal_sig,
            'likely_targets': self._identify_targets(ensemble_score, features_history),
        }
```

---

### Module 3: Temporal State Management
**Responsibility:** Track and manage feature/metric history across windows

```python
class TemporalState:
    """Maintains sliding window feature history for correlation analysis"""
    
    def __init__(self, window_capacity: int = 12):
        self.window_capacity = window_capacity
        self.feature_buffer = deque(maxlen=window_capacity)
        self.metric_buffer = deque(maxlen=window_capacity)
        self.activity_baseline = None
        self.seasonality_model = None
    
    def update(self, new_window: TemporalWindow):
        """Add new snapshot to history"""
        self.feature_buffer.append(new_window.features)
        self.metric_buffer.append(new_window.metrics)
    
    def get_feature_history(self, feature_name: str) -> np.ndarray:
        """Return entire window history for a single feature"""
        pass
    
    def get_temporal_derivative(self, feature_name: str, lag: int = 1) -> np.ndarray:
        """Return Δfeature across windows (1st-order differences)"""
        pass
    
    def compute_autocorrelation(self, feature_name: str, max_lag: int = 5):
        """Autocorrelation for detecting coordinated patterns"""
        pass
    
    def update_baseline_dynamics(self):
        """
        Learn baseline seasonal patterns from legitimate windows
        Used to detect anomalies as deviations from expected dynamics
        """
        pass
```

---

### Module 4: Validation & Reporting
**Responsibility:** Benchmark metrics, result aggregation, report generation

```python
class BenchmarkEvaluator:
    """Evaluate detection performance against ground truth"""
    
    def evaluate(
        self,
        predictions: np.ndarray,  # (num_samples, num_timesteps)
        ground_truth: np.ndarray,  # (num_samples, num_timesteps) binary
        thresholds: List[float] = None
    ) -> Dict:
        """
        Compute precision, recall, F1, AUC-ROC, detection latency
        
        Returns:
        {
            'precision': float,
            'recall': float,
            'f1': float,
            'auc_roc': float,
            'confusion_matrix': NDArray,
            'detection_latency_windows': int,  # how many windows until detected
        }
        """
        pass
    
    def cross_dataset_transfer(
        self,
        wiki_trained_model,
        ogbn_mag_test_data,
        target_graph_type: str = 'homogeneous'
    ) -> Dict:
        """Test generalization to different graph types"""
        pass

class DetectionReporter:
    """Generate human-readable detection reports"""
    
    def generate_alert_report(
        self,
        detection_result: Dict,
        snapshots: Dict[int, nx.Graph],
        output_format: str = 'json'
    ) -> str:
        """
        Create structured alert with:
        - Confidence level & reasoning
        - Likely attack window(s)
        - High-risk nodes
        - Recommended actions
        """
        pass
```

---

### Module 5: Heterogeneous Attack Analyzer (New)
**Responsibility:** Type-aware attack detection

```python
class HeterogeneousAttackAnalyzer:
    """Analyze attacks exploiting heterogeneous node/edge type semantics"""
    
    def compute_type_imbalance(self, delta_metrics, baseline_variance):
        """Measure asymmetric metric changes across types"""
        pass
    
    def score_heterogeneous_attack(self, imbalances_dict):
        """Rate likelihood of type-exploiting attack"""
        pass
    
    def identify_type_pair_attacks(self, snapshots, node_type_map, edge_type_map):
        """Pinpoint which (src_type → tgt_type) edges show hiding signatures"""
        pass
```

---

## 7. CLEAR DELIVERABLES

### MVP Deliverables (Phase 1: 4-6 weeks)

#### Code Deliverables
1. **data_processor_temporal.py**
   - `TemporalGraphProcessor`: Ingest wiki-talk-temporal in monthly windows
   - Feature extraction for T=180 snapshots  
   - Subgraph sampling & filtering
   - ~500 LOC

2. **detector_temporal_ensemble.py**
   - `TemporalHidingDetector`: Extend current 8-rule detector with temporal features
   - Three detection methods: rule-based, temporal correlation, basic learned
   - Ensemble aggregation
   - ~800 LOC

3. **benchmark_protocol.py**
   - Attack synthesis module (coordinated, evasion, baseline)
   - 100 synthetic attack generation & injection
   - Evaluation metrics (precision, recall, F1, latency, transferability)
   - ~600 LOC

4. **temporal_state_manager.py**
   - Feature history buffer (sliding window)
   - Autocorrelation computation
   - Baseline seasonality model
   - ~300 LOC

#### Analysis Deliverables
5. **MVP_Results_Report.md**
   - Baseline method comparison (rule vs. temporal vs. learned)
   - Primary performance metrics on wiki-talk
   - Initial temporal coordination patterns (RQ1 findings)
   - ~10 pages

6. **Jupyter Notebook: temporal_analysis_demo.ipynb**
   - Interactive exploration of feature time-series
   - Visualization: coordinated attacks vs. baseline dynamics
   - Example detection walkthrough
   - All plots + narrative explanation

#### Documentation Deliverables
7. **SYSTEM_ARCHITECTURE.md**
   - Module descriptions & interfaces (this section)
   - Data flow diagrams
   - API reference

8. **BENCHMARK_RESULTS.json**
   - Structured results: {method: {metric: value}}
   - Each method × 5 train/val/test splits
   - Per-window predictions + ground truth

**MVP Success Criteria:**
- ✅ Temporal coordination detection F1 > 0.75 on wiki-talk
- ✅ Detection latency < 100ms per window on CPU
- ✅ False positive rate < 5% on natural baseline dynamics
- ✅ All 2000 LOC code written & tested
- ✅ Results reproducible from published notebook

---

### FULL VERSION Deliverables (Phase 2: 8-12 weeks post-MVP)

#### Extended Code Modules
1. **heterogeneous_attack_detector.py** (~800 LOC)
   - Type-aware feature extraction (multi-type centrality decomposition)
   - Type-pair imbalance scoring
   - Cross-type bridge edge analysis

2. **adversarial_robustness_tester.py** (~600 LOC)
   - Threshold-aware attack synthesis (RQ3)
   - Rule evasion detection
   - Adversarial robustness metrics

3. **causal_attribution_framework.py** (~700 LOC)
   - Granger causality on temporal features (RQ4 pilot)
   - Synthetic intervention detection
   - Temporal intervention point identification

4. **learned_detector_gru.py** (~500 LOC)
   - GRU-based anomaly detector on feature sequences
   - Training pipeline with validation
   - Attention visualization for interpretation

5. **transfer_learning_pipeline.py** (~400 LOC)
   - Domain adaptation from wiki-talk → ogbn-mag subgraphs
   - Homogeneous → Mixed → Full heterogeneity progressively testing
   - Transfer performance degradation analysis

#### Dataset & Benchmark Expansion
6. **Benchmark Suite v2**
   - Primary: 500 synthetic attacks on wiki-talk (expanded from 100)
   - Secondary validation: ogbn-mag subgraph attacks (3 heterogeneity levels)
   - Tertiary: soc-RedditHyperlinks temporal attacks (validation set)
   - Real-world ground truth: wiki revert wars (if obtainable)

7. **Extended Attack Synthesis**
   - Coordinated multi-technique sequences (e.g., ROAM→TAME→GUARDIAN)
   - Adversarially optimized attacks (minimize detection rule matches)
   - Type-exploiting attacks (ogbn-mag only)

#### Analysis & Research Outputs
8. **Full Research Paper** (~15,000 words)
   - RQ1-3 findings with statistical validation
   - Comparison: rule-based vs. temporal vs. learned vs. ensemble
   - Cross-dataset transfer analysis
   - Ablation studies

9. **Method Comparison Report**
   - Precision-recall curves across all methods
   - AUC-ROC comparison
   - Detection latency profiles (CPU/GPU)
   - False positive rate on 10 real networks (different domains)

10. **Heterogeneous Attack Catalog** (technical note)
    - Documented taxonom of type-exploiting attacks
    - Signatures for each type-pair combination
    - Practical examples from ogbn-mag domain

11. **Causal Attribution Feasibility Study** (limited scope)
    - Granger causality pilot on wiki-talk
    - Temporal intervention detection accuracy
    - Recommendations for future causal direction

#### Production-Ready Outputs
12. **Detector Package** (pip-installable)
    - `temporal_network_hiding_detector`
    - Command-line tool for detection
    - Python API documentation
    - Example scripts for wiki-talk and ogbn-mag

13. **Web Dashboard** (Streamlit)
    - Upload temporal network + select method
    - Real-time detection visualization
    - Temporal heatmaps of anomaly scores
    - Node-level risk ranking

14. **Reproducibility Kit**
    - Docker container with all dependencies
    - Training/evaluation scripts for all experiments
    - Synthetic attack generation reproducible config
    - Combined git repo with all code + notebooks

#### Documentation (Full Version)
15. **Algorithm Documentation**
    - Mathematical formulation of each detection method
    - Temporal feature engineering details
    - Heterogeneous network decomposition procedure
    - GRU architecture & training details

16. **User Guide**
    - How to apply detector to new networks
    - Hyperparameter tuning guide
    - Interpretation of detection outputs
    - Common failure modes & solutions

17. **Benchmarking Guide**
    - How to generate custom attacks
    - How to benchmark detector on arbitrary networks
    - Performance profiling methodology
    - Cost-benefit analysis (accuracy vs. latency)

---

## 8. IMPLEMENTATION ROADMAP

### Week 1-2: Foundation (MVP)
- [ ] Set up dataloader for wiki-talk-temporal
- [ ] Implement TemporalGraphProcessor (monthly windowing)
- [ ] Adapt current HidingPatternDetector → TemporalHidingDetector

### Week 3-4: Temporal Detection (MVP)
- [ ] Implement temporal correlation features (ACF, trend decomposition)
- [ ] Build TemporalPatternAnalyzer (RQ1)
- [ ] Implement TemporalState for history management

### Week 5-6: Synthesis & Evaluation (MVP)
- [ ] Build synthetic attack generator (coordinated, baseline, evasion)
- [ ] Implement BenchmarkEvaluator
- [ ] Run baseline evaluation; collect MVP results

### Week 7-10: Heterogeneous Extension (Full)
- [ ] Data loader for ogbn-mag with type information
- [ ] HeterogeneousAttackAnalyzer (RQ2)
- [ ] Cross-dataset transfer experiments

### Week 11-14: Adversarial & Causal (Full)
- [ ] Adversarial attack synthesis (RQ3)
- [ ] GRU-based learned detector
- [ ] Causal attribution pilot (RQ4)

### Week 15-16: Integration & Packaging (Full)
- [ ] Full test suite
- [ ] Docker container
- [ ] Streamlit dashboard
- [ ] Documentation complete

---

## 9. RISK MITIGATION & CONTINGENCIES

| Risk | Impact | Mitigation |
|------|--------|-----------|
| wiki-talk too sparse for temporal patterns | High | Fall back to email-Eu-core; adjust window size |
| GRU overfitting on synthetic attacks | Medium | Use strong L2 regularization; validate on real dynamics |
| Heterogeneous attack patterns unclear in ogbn-mag | Medium | Focus on citation-collaboration proxy attacks |
| Rule evasion hard to synthesize realistically | Medium | Use adversarial policy gradient for attack synthesis |

---

## 10. SUCCESS METRICS SUMMARY

| Metric | MVP Target | Full Version Target |
|--------|-----------|-------------------|
| Temporal Coordination F1 | > 0.75 | > 0.85 |
| False Positive Rate | < 5% | < 3% |
| Detection Latency | < 100ms | < 50ms |
| Cross-Dataset Transferability | N/A | > 70% homogeneous, > 60% heterogeneous |
| Adversarial Evasion Success | N/A | Quantify brittleness metric |

---

**Start Date:** [Date]  
**MVP Completion:** 6 weeks  
**Full Version:** 16 weeks  

