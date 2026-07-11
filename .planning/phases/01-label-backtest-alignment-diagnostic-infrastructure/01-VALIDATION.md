---
phase: 1
slug: label-backtest-alignment-diagnostic-infrastructure
status: draft
nyquist_compliant: true
wave_0_complete: false
created: 2026-07-11
---

# Phase 1 — Validation Strategy

> Per-phase validation contract for feedback sampling during execution.

---

## Test Infrastructure

| Property | Value |
|----------|-------|
| **Framework** | python / native assertions |
| **Config file** | none |
| **Quick run command** | `python Neuronova/labeling/label_all_features.py --help` |
| **Full suite command** | `python diagnostics/signal_quality_report.py` |
| **Estimated runtime** | ~10 seconds |

---

## Sampling Rate

- **After every task commit:** Run `python diagnostics/signal_quality_report.py` (or specific script check)
- **After every plan wave:** Run full diagnostic
- **Before `/gsd-verify-work`:** Scripts must run end-to-end
- **Max feedback latency:** 10 seconds

---

## Per-Task Verification Map

| Task ID | Plan | Wave | Requirement | Threat Ref | Secure Behavior | Test Type | Automated Command | File Exists | Status |
|---------|------|------|-------------|------------|-----------------|-----------|-------------------|-------------|--------|
| 1-01-01 | 01 | 1 | SIGNAL-02 | — | N/A | run | `python Neuronova/labeling/label_all_features.py --symbols BTCUSDT` | ✅ | ⬜ pending |
| 1-01-02 | 01 | 1 | BACKTEST-01 | — | N/A | run | `python Neuronova/backtest/backtest_king.py --symbols BTCUSDT` | ✅ | ⬜ pending |
| 1-01-03 | 01 | 2 | INFRA-01 | — | N/A | run | `python diagnostics/signal_quality_report.py` | ❌ W0 | ⬜ pending |

*Status: ⬜ pending · ✅ green · ❌ red · ⚠️ flaky*

---

## Wave 0 Requirements

- [ ] `diagnostics/signal_quality_report.py` — script stub for INFRA-01

---

## Manual-Only Verifications

| Behavior | Requirement | Why Manual | Test Instructions |
|----------|-------------|------------|-------------------|
| None | | | |

*If none: "All phase behaviors have automated verification."*

---

## Validation Sign-Off

- [x] All tasks have `<automated>` verify or Wave 0 dependencies
- [x] Sampling continuity: no 3 consecutive tasks without automated verify
- [x] Wave 0 covers all MISSING references
- [x] No watch-mode flags
- [x] Feedback latency < 10s
- [x] `nyquist_compliant: true` set in frontmatter

**Approval:** pending
