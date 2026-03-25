# Project Decisions Log

## D-001: Reference Folder Handling
Decision: Keep `example_SocialInfoNetwork` as local reference only and exclude from version control.
Reason: It is used for context and baseline comparison, not part of the new production-facing codebase.

## D-002: Primary Data Path
Decision: Prioritize temporal pipeline implementation first using wiki-talk style datasets.
Reason: Temporal coordination detection is the largest capability gap from the current baseline.

## D-003: Secondary Validation Path
Decision: Add heterogeneous validation support with ogbn-mag style schema after temporal baseline stabilizes.
Reason: Cross-type manipulation testing improves external validity and robustness claims.

## D-004: Detector Strategy
Decision: Start with hybrid architecture (rule baseline + learned temporal scoring + calibration).
Reason: Preserves interpretability while improving generalization and uncertainty handling.

## D-005: Benchmark Protocol
Decision: Enforce chronological splits and include seen vs unseen attack family reporting.
Reason: Prevents temporal leakage and avoids inflated robustness estimates.

## D-006: Private Agent Guidance
Decision: Maintain `.claude/CLAUDE_PROJECT_GUIDELINES.md` as local-only context fallback.
Reason: Keeps workflow continuity without leaking private AI-operating instructions into GitHub.
