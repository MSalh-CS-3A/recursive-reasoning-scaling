# Decision log

2026-11-28 — Project initialization. Declared scope retained. Proposed, not yet validated: 15x15 perfect mazes; topology-disjoint splits; CNN backbone; 8 training iterations; final-only vs mean intermediate BCE; 1–64 inference steps; pilot first. GPU access, exact difficulty bands and hyperparameters pending. Repository docs in English to support collaboration and Codex. No implementation or measured results yet.

For each future decision record date, status, alternatives, rationale, evidence and consequences.

2026-11-28 — Compute clarification from team: CPU or Google Colab T4 if available; no GPU guarantee. Add CPU smoke/pilot profile, benchmark before committing to full runs. Download papers locally rather than committing unverified-license PDFs. Board creation requires an authenticated GitHub CLI session with project permissions; not yet executed.

2026-11-28 — Collaboration proposal: replace permanent data/model split with temporary common foundations and two scientific axes. Salh proposed lead A (architecture/recurrence), Chebli proposed lead B (learning/generalization); pending teammate agreement in #14. Existing core experiments and deadlines unchanged. No issue assignees set.

2026-12-21 — Difficulty study (Salh proposal, pending joint review of results). Define maze difficulty by `(L, E)` where `L` is the BFS shortest-path length in raster edges, `W` is the number of cells at distance strictly below `L` from the start and `E = W - L`. Compare randomized DFS, frontier-edge Prim and Wilson to measure sensitivity to generator choice before selecting a training grid or bands. The 18,000-instance CPU study, exact BFS labels, independent Dijkstra checks, reproducible manifests and measured distributions are documented in [MAZE_DIFFICULTY.md](MAZE_DIFFICULTY.md) and [the results](../reports/maze_difficulty/README.md). The results motivate conditioning on both difficulty axes and keeping generator identity. Dataset sizes/bands and the reference training distribution await the team's discussion.
