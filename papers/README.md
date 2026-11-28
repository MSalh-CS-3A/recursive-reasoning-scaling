# Reading list

Use official author/publisher links rather than redistributing PDFs without checking individual licenses. Download locally if needed. Entries below are a reading queue; verify metadata and reported claims against the actual papers before citing in the final report.

| Work | Link | Relevance |
|---|---|---|
| Can You Learn an Algorithm? Generalizing from Easy to Hard Problems with Recurrent Networks (2021) | [arXiv](https://arxiv.org/abs/2106.04537) · [PDF](https://arxiv.org/pdf/2106.04537) | Recurrent algorithm learning, directly relevant maze generalization |
| Extrapolation without Overthinking (2022) | [NeurIPS](https://proceedings.neurips.cc/paper_files/paper/2022/hash/7f70331dbe58ad59d83941dfa7d975aa-Abstract-Conference.html) · [arXiv](https://arxiv.org/abs/2202.05826) · [PDF](https://arxiv.org/pdf/2202.05826) | Iteration extrapolation and overthinking; check publisher metadata |
| Hierarchical Reasoning Model (2025) | [arXiv](https://arxiv.org/abs/2506.21734) · [PDF](https://arxiv.org/pdf/2506.21734) · [code](https://github.com/sapientinc/HRM) | Hierarchical recurrent computation |
| Less is More: Recursive Reasoning with Tiny Networks (2025) | [arXiv](https://arxiv.org/abs/2510.04871) · [PDF](https://arxiv.org/pdf/2510.04871) · [code](https://github.com/SamsungSAILMontreal/TinyRecursiveModels) | Small recursive reasoning networks; deep supervision |
| When Recursive Models Finish Computing (2026, proposed reference) | [arXiv](https://arxiv.org/abs/2609.26487) · [PDF](https://arxiv.org/pdf/2609.26487) | Behavior beyond training compute; verify metadata |
| What Limits Recursive Reasoning Models (2026, proposed reference) | [arXiv](https://arxiv.org/abs/2609.39967) · [PDF](https://arxiv.org/pdf/2609.39967) | Optimization, architecture and test-time scaling; verify metadata |
| Simpler Tiny Recursive Models (2026, candidate reference) | [arXiv](https://arxiv.org/abs/2611.23677) · [PDF](https://arxiv.org/pdf/2611.23677) | Candidate simplification; verify metadata |

For every paper record authors, venue/version, architecture, training and inference iteration schedules, gradient policy, data splits, metrics, compute, reported limitations and which experiment it motivates. Prioritize first two and TRM. Do not equate paper-specific supervision with our simplified multi-step loss.

## Download PDFs locally
From the repository root run `python scripts/download_papers.py`. The script downloads the seven linked arXiv PDFs, checks for a PDF header, skips existing valid PDFs and reports failed downloads. Files live in `papers/` and are ignored by Git. Check the paper version and license before redistribution; recent 2026 references are corroborated by secondary indexes, but direct arXiv pages were unavailable during setup. These files have not yet been downloaded or read by the agent.
