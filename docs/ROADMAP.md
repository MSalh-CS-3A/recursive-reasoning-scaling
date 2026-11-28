# Roadmap — 28 Nov to 31 Dec 2026

Dates are proposed internal targets except exam and final submission.

| Target | Milestone | Exit criteria |
|---|---|---|
| Nov 29–Dec 1 | Data + environment | GPU access verified or CPU fallback; generator/BFS/validator tests; pilot splits visualized |
| Dec 2–4 | Baseline | CNN overfits 32 samples and first validation metrics logged |
| Dec 5–9 | Recurrence | M1/M2 run on identical splits; checkpoints and costs logged |
| Dec 10–15 | Main experiments | ID/OOD inference sweep, paired results, main seed repeats if feasible, plots |
| Dec 16–18 | Exam buffer | Avoid new ambitious experiments; exam Dec 18 |
| Dec 19–24 | Optional extensions | Only if core complete; larger grids / two-state recurrence |
| Dec 25–30 | Report and reproducibility | 6–8 pages, verified citations, commands and data links, clean repo |
| Dec 31 | Final submission | PDF + code/data links |

Temporary foundation split only: proposed Salh handles baseline/training while Chebli handles data/BFS/metrics; both cross-review and integrate. Then Research A (architecture/recurrence) and Research B (learning/generalization) proceed on shared infrastructure. See [COLLABORATION.md](COLLABORATION.md) and discussion #14. No assignees committed until team agrees.

GitHub issues are the task backlog. Suggested Projects board fields: Status (Todo/In progress/Review/Done), Priority (P0/P1/P2), Start date, Target date, Owner, Workstream. Use a board and roadmap view. Core critical path: data/validator → smoke baseline → recurrence → scaling/OOD → repeated runs → report. Start report notes from day one. Do not delay core work for optional experiments.

Native board bootstrap: see [PROJECT_BOARD.md](PROJECT_BOARD.md). GitHub Issues remain the source of tasks until the board has actually been created.
