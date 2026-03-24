"""Detectors module: rule-based, temporal coordination, and ensemble detectors.

Public API
----------
DetectionResult              -- Typed output returned by all detector implementations.
RuleCondition                -- Single threshold condition for a rule signature.
TechniqueSignature           -- Named set of RuleConditions defining one hiding technique.
RuleBasedDetector            -- Evaluates all 8 ROAM/DICE/GUARDIAN/SELADON/SHRINK/T-ROAM/TAME/FADE
                                signatures against FeatureBundle sequences.
TemporalCoordinationDetector -- Detects multi-window coordinated attacks via autocorrelation.
EnsembleDetector             -- Weighted combination of sub-detectors.
WeightedDetector             -- Pairs a detector with its ensemble weight.
"""

from .ensemble import EnsembleDetector, WeightedDetector
from .rule_detector import RuleBasedDetector, RuleCondition, TechniqueSignature
from .schema import DetectionResult
from .temporal_detector import TemporalCoordinationDetector

__all__ = [
    "DetectionResult",
    "RuleCondition",
    "TechniqueSignature",
    "RuleBasedDetector",
    "TemporalCoordinationDetector",
    "EnsembleDetector",
    "WeightedDetector",
]
