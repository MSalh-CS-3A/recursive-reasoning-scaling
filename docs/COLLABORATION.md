# Collaboration proposal — pending agreement

Discuss in [issue #14](https://github.com/MSalh-CS-3A/recursive-reasoning-scaling/issues/14). Both students should design, implement, train and evaluate neural models and be able to defend the whole project. No permanent data-only role.

| Workstream | Issues | Proposed lead |
|---|---|---|
| Foundation | #1, #2, #3, #4, #13 | Both; temporary split |
| Research A — Architecture and iterative computation | #5, #11 (optional) | Salh |
| Research B — Learning and generalization | #6, #7 | Chebli |
| Joint research | #8, #9, #10, #12, #14 | Both |

## Common foundations (Nov 29–Dec 4)
Chebli: generator, BFS, difficulty and metrics; Salh: baseline and training harness. Agree interfaces first, develop with mock tensors if necessary, cross-review PRs and integrate. Both benchmark actual compute.

## Research A
Implement recurrent shared block, compare M0/M1 at comparable parameter and compute budgets (joint #8), analyze weight sharing and state design. Optional input reinjection or two-state architecture only after P0. Provide shared forward API to B early.

## Research B
Implement final-only vs intermediate supervision on identical recurrent architecture, train M1/M2, own ID/OOD inference sweep and overthinking analysis. Optional training iteration or gradient policy sensitivity only after P0. Coordinate checkpoint/config interfaces with A.

## Shared scientific protocol
One training harness, one data contract, frozen topology-disjoint splits, common metrics. Proposed dataset sample: (x, y, metadata), x [3,H,W], y [1,H,W]; model accepts [B,3,H,W], outputs logits [B,1,H,W], with optional per-step logits for recurrent models. Proposed API in [MODEL_INTERFACE.md](MODEL_INTERFACE.md), to finalize in #13; no test tuning. Record compute hardware, seed, config, dataset hash and commit for every run. Compare timings on same hardware. Both analyze failures and report limitations.

## Workflow
One short-lived branch per issue, reciprocal PR review, no permanent develop branch. Keep decisions in DECISIONS.md and share artifacts outside Git. Suggested two short meetings weekly. Suggested reading: both read TRM and relevant maze work; A focuses HRM/TRM/STRM, B focuses recurrent algorithm extrapolation and overthinking; verify references and explain findings to each other. Main results target Dec 15, exam Dec 18, report Dec 31.

## Agreement
Proposed owners are not assignments. Swap or adjust as desired, comment in #14, then record agreed allocation and assign issues. Existing scientific P0 scope unchanged.
