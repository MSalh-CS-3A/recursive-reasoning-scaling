# Reading list

Use official publisher/author links and download PDFs locally rather than committing third-party PDFs without checking their licenses. The evidence, protocol comparisons, limitations and implications for our experiments are in [the literature synthesis](../docs/LITERATURE_REVIEW_B.md). Use [references.bib](references.bib) for report citations; cite the reviewed version or proceedings record consistently.

## Priority references

| Work | Source | Why read it |
|---|---|---|
| Schwarzschild et al. (2021), Can You Learn an Algorithm? Generalizing from Easy to Hard Problems with Recurrent Networks | [NeurIPS](https://proceedings.neurips.cc/paper_files/paper/2021/hash/3501672ebc68a5524629080e3ef60aef-Abstract.html) · [arXiv v2](https://arxiv.org/abs/2106.04537v2) · [PDF](https://arxiv.org/pdf/2106.04537v2) | Direct precursor: weight sharing, maze extrapolation |
| Bansal et al. (2022), End-to-end Algorithm Synthesis with Recurrent Networks: Extrapolation without Overthinking | [NeurIPS](https://proceedings.neurips.cc/paper_files/paper/2022/hash/7f70331dbe58ad59d83941dfa7d975aa-Abstract-Conference.html) · [arXiv v3](https://arxiv.org/abs/2202.05826v3) · [PDF](https://arxiv.org/pdf/2202.05826v3) | Recall and detached random-horizon progressive loss |
| Knutson et al. (2026), On Logical Extrapolation for Mazes with Recurrent and Implicit Networks | [AAAI DOI](https://doi.org/10.1609/aaai.v40i27.39424) · [arXiv v2](https://arxiv.org/abs/2410.03020v2) (2024 preprint; 2025 revision) · [PDF](https://arxiv.org/pdf/2410.03020v2) | OOD shifts beyond grid size, minimum-length validity, latent dynamics |
| Lee et al. (2015), Deeply-Supervised Nets | [AISTATS/PMLR](https://proceedings.mlr.press/v38/lee15a.html) · [PDF](https://proceedings.mlr.press/v38/lee15a.pdf) | Historical foundation for intermediate supervision |
| Kaya et al. (2019), Shallow-Deep Networks: Understanding and Mitigating Network Overthinking | [ICML/PMLR](https://proceedings.mlr.press/v97/kaya19a.html) · [PDF](https://proceedings.mlr.press/v97/kaya19a/kaya19a.pdf) | Earlier formulation of destructive overthinking and early exits |
| Anil et al. (2022), Path Independent Equilibrium Models Can Better Exploit Test-Time Computation | [NeurIPS](https://proceedings.neurips.cc/paper_files/paper/2022/hash/331c41353b053683e17f7c88a797701d-Abstract.html) · [arXiv v1](https://arxiv.org/abs/2211.09961v1) · [PDF](https://arxiv.org/pdf/2211.09961v1) | Equilibrium models, attractors and extrapolation |
| Jolicoeur-Martineau (2025), Less is More: Recursive Reasoning with Tiny Networks | [arXiv v1](https://arxiv.org/abs/2510.04871v1) · [PDF](https://arxiv.org/pdf/2510.04871v1) · [code](https://github.com/SamsungSAILMontreal/TinyRecursiveModels) | Nested refinement, detached supervision rounds; not the M2 objective |
| Krishna et al. (2026), When Recursive Models Finish Computing (preprint) | [arXiv v1](https://arxiv.org/abs/2609.26487v1) · [PDF](https://arxiv.org/pdf/2609.26487v1) | First success, extended recursion and latent stability; Appendix K directly studies mazes |

## Broader architecture and optimization context

| Work | Source | Why read it |
|---|---|---|
| Wang et al. (2025), Hierarchical Reasoning Model | [arXiv v4](https://arxiv.org/abs/2506.21734v4) (2026 revision) · [PDF](https://arxiv.org/pdf/2506.21734v4) · [code](https://github.com/sapientinc/HRM) | Hierarchical recurrent computation and approximate gradients |
| Shakhvalieva et al. (2026), What Limits Recursive Reasoning Models: Optimization, Architecture and Test-Time Scaling (preprint) | [arXiv v1](https://arxiv.org/abs/2609.39967v1) · [PDF](https://arxiv.org/pdf/2609.39967v1) | Controlled ablations, differentiated horizon, stabilization and scaling limits |
| Glass et al. (2026), Simpler Tiny Recursive Models (candidate preprint) | [arXiv](https://arxiv.org/abs/2611.23677) · [PDF](https://arxiv.org/pdf/2611.23677) | Single state with multiscale updates; abstract/index corroborated only; direct full-text access and version verification pending |
| Gao et al. (2025), Universal Reasoning Model (optional) | [arXiv v3](https://arxiv.org/abs/2512.14693v3) · [PDF](https://arxiv.org/pdf/2512.14693v3) | Local convolution and truncated backpropagation; abstract-level context in this review |

For each priority paper record the specific protocol, gradient and optimizer-update policy, data splits, metrics, compute (if reported), limits, and which experiment it motivates. Published proceedings and arXiv records can have different titles/years (notably Bansal and Knutson). Do not equate published supervision objectives with our simplified time-averaged loss. Distinguish the presence of a preprint from evidence of peer review.

## Download PDFs locally

From the repository root run `python scripts/download_papers.py` to download the original seven arXiv papers supported by that script. The expanded references above can also be downloaded individually using their source links; the existing helper is intentionally unchanged in this documentation PR. The script checks the PDF header, skips valid local files and reports failed downloads; it is not a guarantee of network access or bibliographic verification. No PDFs are committed. The literature synthesis records which full-text sections or abstracts were consulted, including access limitations for STRM.
