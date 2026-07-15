---
phase: 20
slug: create-master-pipeline-orchestration-script-with-toggleable-components
status: draft
nyquist_compliant: false
wave_0_complete: false
created: 2026-06-06
---

# Phase 20 — Validation Strategy

> Per-phase validation contract for feedback sampling during execution.

---

## Test Infrastructure

| Property | Value |
|----------|-------|
| **Framework** | None |
| **Config file** | None |
| **Quick run command** | `python3 Neuronova/master_pipeline.py --help` |
| **Full suite command** | `python3 Neuronova/master_pipeline.py --skip-fetch --skip-train` |
| **Estimated runtime** | ~120 seconds |

---

## Sampling Rate

- **After every task commit:** Run `python3 Neuronova/master_pipeline.py --help`
- **After every plan wave:** Run `python3 Neuronova/master_pipeline.py --skip-fetch --skip-train`
- **Before `/gsd-verify-work`:** Full suite must be green
- **Max feedback latency:** 120 seconds

---

## Per-Task Verification Map

| Task ID | Plan | Wave | Requirement | Test Type | Automated Command | File Exists | Status |
|---------|------|------|-------------|-----------|-------------------|-------------|--------|
| 20-01-01 | 01 | 1 | N/A | unit | `python3 Neuronova/master_pipeline.py --help` | ❌ W0 | ⬜ pending |
| 20-01-02 | 01 | 1 | N/A | integration | `python3 -c "from Neuronova.master_pipeline import check_deployment_criteria; check_deployment_criteria(...)"` | ❌ W0 | ⬜ pending |

*Status: ⬜ pending · ✅ green · ❌ red · ⚠️ flaky*

---

## Wave 0 Requirements

- [ ] `Neuronova/master_pipeline.py` — script creation with basic arg parsing
- [ ] `Neuronova/vault` — directory creation

---

## Manual-Only Verifications

| Behavior | Requirement | Why Manual | Test Instructions |
|----------|-------------|------------|-------------------|
| Telegram bot | N/A | Depends on live Telegram interaction | Run pipeline and verify the bot messages the summary |

---

## Validation Sign-Off

- [ ] All tasks have `<automated>` verify or Wave 0 dependencies
- [ ] Sampling continuity: no 3 consecutive tasks without automated verify
- [ ] Wave 0 covers all MISSING references
- [ ] No watch-mode flags
- [ ] Feedback latency < 120s
- [ ] `nyquist_compliant: true` set in frontmatter

**Approval:** pending
