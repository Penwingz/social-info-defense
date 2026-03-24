# Project Goal and Scope

## Project Name
Temporal-Heterogeneous Social Information Network Defense

## Core Goal
Design and implement a robust detection framework that identifies coordinated and stealthy graph manipulation attacks in evolving social information networks.

## Problem Statement
Given a temporal graph stream and optional heterogeneous entity types, detect manipulation campaigns that:
1. Operate across multiple time windows.
2. Target network structure while appearing behaviorally plausible.
3. Adapt to evade static rule-based signatures.

## Why This Matters
Existing rule-threshold approaches are useful as baselines but often brittle under unseen attacks, distribution shift, and temporal coordination strategies.

## Success Criteria
1. Reliable attack detection on seen and unseen attack families.
2. Stable false positive rate under natural graph drift.
3. Confidence-calibrated outputs suitable for analyst triage.
4. Reproducible benchmarks across two datasets (temporal and heterogeneous).

## In Scope
- Temporal graph feature and state modeling.
- Hybrid detection (rule + learned components).
- Budget-aware adversarial evaluation protocol.
- Benchmark dashboards and experiment tracking.

## Out of Scope (Initial Phases)
- Fully real-time distributed serving at web scale.
- End-user visualization platform beyond research dashboards.
- Manual incident response workflow automation.
