"""Multi-seed aggregation and publication-ready report figures (issues #8, #9)."""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from src.evaluation.metrics import evaluate_sample, prob_to_logit

SPLIT_TITLES: dict[str, str] = {
    "test_id": "ID (15x15)",
    "test_ood_l": "OOD-L (15x15)",
    "test_ood_e": "OOD-E (15x15)",
    "test_ood_le": "OOD-LE (15x15)",
    "test_size_21": "Size 21x21",
    "test_size_31": "Size 31x31",
}

MODEL_STYLES: dict[str, dict] = {
    "m0_params": {"label": "M0-Params (75k)", "color": "#7f8c8d", "linestyle": "--", "marker": "s"},
    "m0_compute": {"label": "M0-Compute (607k)", "color": "#2c3e50", "linestyle": "-.", "marker": "D"},
    "m1": {"label": "M1 Final (77k)", "color": "#e67e22", "linestyle": "-", "marker": "o"},
    "m2": {"label": "M2 Intermediate (77k)", "color": "#2980b9", "linestyle": "-", "marker": "^"},
}


def _mean_std(values: Sequence[float]) -> dict[str, float | int | None]:
    clean = [float(v) for v in values if v is not None]
    if not clean:
        return {"n": 0, "mean": None, "std": None, "min": None, "max": None}
    arr = np.array(clean, dtype=np.float64)
    return {
        "n": len(clean),
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=1)) if len(clean) > 1 else 0.0,
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def aggregate_multi_seed_sweeps(
    sweep_paths: Sequence[Path | str],
    use_selected_threshold: bool = True,
) -> dict:
    """Aggregate one or more `sweep_summary.json` files by model across seeds."""
    by_model: dict[str, list[dict]] = defaultdict(list)
    for path in sweep_paths:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        by_model[str(data["model_name"])].append(data)

    aggregated: dict[str, dict] = {}
    for model_name, runs in sorted(by_model.items()):
        is_iterative = bool(runs[0]["is_iterative"])
        params = int(runs[0]["params"])
        seeds = sorted(int(r["seed"]) for r in runs if r.get("seed") is not None)
        split_names = sorted({
            sp
            for r in runs
            for sp in r["results_by_threshold"][
                f"{r['selected_threshold']:.1f}" if use_selected_threshold else "0.5"
            ]["splits"]
        })

        splits_agg: dict[str, dict] = {}
        for split_name in split_names:
            if not is_iterative:
                strict_vals, iou_vals = [], []
                for r in runs:
                    tkey = f"{r['selected_threshold']:.1f}" if use_selected_threshold else "0.5"
                    sp = r["results_by_threshold"][tkey]["splits"].get(split_name)
                    if sp:
                        strict_vals.append(sp["summary"]["strict_solve_rate"])
                        iou_vals.append(sp["summary"]["mean_iou"])
                splits_agg[split_name] = {
                    "strict_solve_rate": _mean_std(strict_vals),
                    "mean_iou": _mean_std(iou_vals),
                }
            else:
                budgets = sorted({
                    int(s["iteration"])
                    for r in runs
                    for s in r["results_by_threshold"][
                        f"{r['selected_threshold']:.1f}" if use_selected_threshold else "0.5"
                    ]["splits"]
                    .get(split_name, {})
                    .get("per_step", [])
                })
                by_budget = {}
                for b in budgets:
                    strict_vals, iou_vals = [], []
                    for r in runs:
                        tkey = f"{r['selected_threshold']:.1f}" if use_selected_threshold else "0.5"
                        sp = r["results_by_threshold"][tkey]["splits"].get(split_name)
                        if not sp:
                            continue
                        step_entry = next((s for s in sp["per_step"] if int(s["iteration"]) == b), None)
                        if step_entry:
                            strict_vals.append(step_entry["strict_solve_rate"])
                            iou_vals.append(step_entry["mean_iou"])
                    by_budget[str(b)] = {
                        "strict_solve_rate": _mean_std(strict_vals),
                        "mean_iou": _mean_std(iou_vals),
                    }

                overthinking_by_to: dict[str, list[float]] = defaultdict(list)
                for r in runs:
                    tkey = f"{r['selected_threshold']:.1f}" if use_selected_threshold else "0.5"
                    sp = r["results_by_threshold"][tkey]["splits"].get(split_name)
                    if sp and sp.get("overthinking_from_train"):
                        for item in sp["overthinking_from_train"]:
                            if item["regression_rate"] is not None:
                                overthinking_by_to[str(item["to_iteration"])].append(item["regression_rate"])

                splits_agg[split_name] = {
                    "budgets": budgets,
                    "by_budget": by_budget,
                    "overthinking_from_train": {
                        k: _mean_std(v) for k, v in sorted(overthinking_by_to.items(), key=lambda kv: int(kv[0]))
                    },
                }

        # Aggregate latency benchmarks on 15x15 by budget.
        lat_by_budget: dict[str, list[float]] = defaultdict(list)
        macs_by_budget: dict[str, list[float]] = defaultdict(list)
        for r in runs:
            for rec in r.get("latency_benchmarks", []):
                if int(rec["grid_size"]) == 15:
                    b_key = "single" if rec["budget"] is None else str(rec["budget"])
                    lat_by_budget[b_key].append(float(rec["ms_per_sample"]))
                    macs_by_budget[b_key].append(float(rec["estimated_conv_macs_per_sample"]))

        aggregated[model_name] = {
            "model_name": model_name,
            "is_iterative": is_iterative,
            "params": params,
            "seeds": seeds,
            "num_runs": len(runs),
            "splits": splits_agg,
            "latency_15x15_ms_per_sample": {k: _mean_std(v) for k, v in lat_by_budget.items()},
            "macs_15x15": {k: _mean_std(v) for k, v in macs_by_budget.items()},
        }
    return aggregated


def format_summary_markdown(aggregated: dict, target_budget: int = 8) -> str:
    """Render a concise multi-seed Markdown comparison table across splits."""
    splits = [s for s in SPLIT_TITLES if any(s in m["splits"] for m in aggregated.values())]
    header = ["Model", "Params", "Seeds", *(SPLIT_TITLES[s] for s in splits)]
    lines = ["| " + " | ".join(header) + " |", "|---" * len(header) + "|"]
    for name, info in aggregated.items():
        cells = [f"`{name}`", f"{info['params']:,}", str(info["num_runs"])]
        for sp in splits:
            sp_data = info["splits"].get(sp)
            if not sp_data:
                cells.append("—")
                continue
            if not info["is_iterative"]:
                stat = sp_data["strict_solve_rate"]
            else:
                b_key = str(target_budget)
                if b_key not in sp_data["by_budget"]:
                    b_key = str(sp_data["budgets"][-1])
                stat = sp_data["by_budget"][b_key]["strict_solve_rate"]
            if stat["mean"] is None:
                cells.append("—")
            elif stat["n"] > 1:
                cells.append(f"{stat['mean'] * 100:.1f} ± {stat['std'] * 100:.1f}%")
            else:
                cells.append(f"{stat['mean'] * 100:.1f}%")
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def plot_scaling_curves(aggregated: dict, output_path: Path | str, train_iterations: int = 8) -> Path:
    """Plot strict solve rate vs inference iterations across all evaluated splits."""
    splits = [s for s in SPLIT_TITLES if any(s in m["splits"] for m in aggregated.values())]
    ncols = min(3, max(1, len(splits)))
    nrows = int(np.ceil(len(splits) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.5 * ncols, 3.8 * nrows), squeeze=False, sharey=True)

    for idx, split_name in enumerate(splits):
        ax = axes[idx // ncols][idx % ncols]
        ax.axvline(train_iterations, color="#95a5a6", linestyle=":", linewidth=1.2, label=f"T_train={train_iterations}")
        for model_name, info in aggregated.items():
            sp = info["splits"].get(split_name)
            if not sp:
                continue
            style = MODEL_STYLES.get(model_name, {"label": model_name, "color": None, "linestyle": "-", "marker": "o"})
            if not info["is_iterative"]:
                mean_val = sp["strict_solve_rate"]["mean"]
                if mean_val is not None:
                    ax.axhline(
                        mean_val * 100.0,
                        color=style["color"],
                        linestyle=style["linestyle"],
                        linewidth=1.8,
                        label=style["label"],
                    )
            else:
                xs = sp["budgets"]
                means = [sp["by_budget"][str(b)]["strict_solve_rate"]["mean"] * 100.0 for b in xs]
                stds = [sp["by_budget"][str(b)]["strict_solve_rate"]["std"] * 100.0 for b in xs]
                ax.plot(
                    xs,
                    means,
                    label=style["label"],
                    color=style["color"],
                    linestyle=style["linestyle"],
                    marker=style["marker"],
                    linewidth=2.0,
                    markersize=5,
                )
                if any(s > 0 for s in stds):
                    low = np.clip(np.array(means) - np.array(stds), 0.0, 100.0)
                    high = np.clip(np.array(means) + np.array(stds), 0.0, 100.0)
                    ax.fill_between(xs, low, high, color=style["color"], alpha=0.18)

        ax.set_xscale("log", base=2)
        ax.set_title(SPLIT_TITLES.get(split_name, split_name), fontweight="bold")
        ax.set_xlabel("Inference iterations (T)")
        if idx % ncols == 0:
            ax.set_ylabel("Strict solve rate (%)")
        ax.set_ylim(-2.0, 105.0)
        ax.grid(True, alpha=0.25)

    for extra_idx in range(len(splits), nrows * ncols):
        axes[extra_idx // ncols][extra_idx % ncols].axis("off")

    handles, labels = axes[0][0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="upper center", ncol=min(5, len(labels)), frameon=False, bbox_to_anchor=(0.5, 1.03))
    fig.tight_layout()
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_compute_frontier(aggregated: dict, output_path: Path | str, split_name: str = "test_id") -> Path:
    """Plot strict solve rate vs estimated 15x15 Conv2d MACs per sample."""
    fig, ax = plt.subplots(figsize=(6.8, 4.4))
    for model_name, info in aggregated.items():
        sp = info["splits"].get(split_name)
        if not sp:
            continue
        style = MODEL_STYLES.get(model_name, {"label": model_name, "color": None, "linestyle": "-", "marker": "o"})
        if not info["is_iterative"]:
            macs = info["macs_15x15"].get("single", {}).get("mean")
            rate = sp["strict_solve_rate"]["mean"]
            if macs is not None and rate is not None:
                ax.scatter([macs / 1e6], [rate * 100.0], label=style["label"], color=style["color"], marker=style["marker"], s=80, zorder=4)
        else:
            xs, ys = [], []
            for b in sp["budgets"]:
                macs = info["macs_15x15"].get(str(b), {}).get("mean")
                rate = sp["by_budget"][str(b)]["strict_solve_rate"]["mean"]
                if macs is not None and rate is not None:
                    xs.append(macs / 1e6)
                    ys.append(rate * 100.0)
            if xs:
                ax.plot(xs, ys, label=style["label"], color=style["color"], marker=style["marker"], linewidth=2.0)

    ax.set_xscale("log")
    ax.set_xlabel("Estimated Conv2d MACs per sample (millions, 15x15)")
    ax.set_ylabel("Strict solve rate (%)")
    ax.set_title(f"Compute / accuracy frontier — {SPLIT_TITLES.get(split_name, split_name)}", fontweight="bold")
    ax.set_ylim(-2.0, 105.0)
    ax.grid(True, alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out


@torch.no_grad()
def plot_qualitative_trajectory(
    model: torch.nn.Module,
    x_sample: torch.Tensor,
    y_sample: torch.Tensor,
    budgets: Sequence[int],
    prob_threshold: float,
    output_path: Path | str,
    title: str = "Iterative refinement trajectory",
) -> Path:
    """Render ground-truth maze and probability heatmaps across inference budgets."""
    device = next(model.parameters()).device
    model.eval()
    x_in = x_sample.unsqueeze(0).to(device)
    max_b = max(budgets)
    seq = model(x_in, steps=max_b, return_all=True).cpu()[0]
    walls = x_sample[0].cpu().numpy() > 0.5
    gt = y_sample[0].cpu().numpy() > 0.5
    logit_tau = prob_to_logit(prob_threshold)

    ncols = len(budgets) + 1
    fig, axes = plt.subplots(1, ncols, figsize=(2.6 * ncols, 3.0), constrained_layout=True)

    # Panel 0: maze + ground-truth path
    gt_img = np.where(walls, 0.15, 0.95)
    gt_img = np.where(gt, 0.55, gt_img)
    axes[0].imshow(gt_img, cmap="viridis", vmin=0.0, vmax=1.0)
    axes[0].set_title("Ground truth", fontsize=10, fontweight="bold")
    axes[0].axis("off")

    for idx, b in enumerate(budgets, start=1):
        step_logits = seq[b - 1]
        probs = torch.sigmoid(step_logits[0]).numpy()
        rec = evaluate_sample(x_sample, y_sample, step_logits, logit_threshold=logit_tau)
        verdict = "SOLVED" if rec["strict_valid"] else (rec["failure_reason"] or "fail")
        axes[idx].imshow(probs, cmap="magma", vmin=0.0, vmax=1.0)
        axes[idx].contour(walls.astype(float), levels=[0.5], colors="cyan", linewidths=0.5, alpha=0.5)
        axes[idx].set_title(f"T={b}\n{verdict} (IoU {rec['iou']:.2f})", fontsize=9)
        axes[idx].axis("off")

    fig.suptitle(title, fontsize=12, fontweight="bold")
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_overthinking_comparison(
    aggregated: dict,
    output_path: Path | str,
    train_iterations: int = 8,
    target_budget: int = 16,
) -> Path:
    """Compare M1 vs M2 overthinking regression rate (T_train -> target_budget) across splits."""
    splits = [s for s in SPLIT_TITLES if any(s in m["splits"] for m in aggregated.values())]
    iter_models = [name for name, info in aggregated.items() if info["is_iterative"]]
    x = np.arange(len(splits))
    width = 0.36 if len(iter_models) == 2 else 0.7 / max(1, len(iter_models))

    fig, ax = plt.subplots(figsize=(8.6, 4.2))
    for m_idx, model_name in enumerate(iter_models):
        info = aggregated[model_name]
        style = MODEL_STYLES.get(model_name, {"label": model_name, "color": None})
        means, stds = [], []
        for sp in splits:
            ot = info["splits"].get(sp, {}).get("overthinking_from_train", {}).get(str(target_budget), {})
            means.append((ot.get("mean") or 0.0) * 100.0)
            stds.append((ot.get("std") or 0.0) * 100.0)
        offset = (m_idx - (len(iter_models) - 1) / 2.0) * width
        bars = ax.bar(
            x + offset,
            means,
            width=width,
            yerr=stds if any(s > 0 for s in stds) else None,
            capsize=3,
            label=style["label"],
            color=style["color"],
            alpha=0.9,
        )
        for bar, val, err in zip(bars, means, stds, strict=True):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                val + err + 2.0,
                f"{val:.1f}%",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
            )

    ax.set_xticks(x, [SPLIT_TITLES.get(s, s) for s in splits], rotation=12, ha="right")
    ax.set_ylabel("Overthinking regression rate (%)")
    ax.set_ylim(0.0, 116.0)
    ax.set_title(
        f"Overthinking from T_train={train_iterations} to T={target_budget} (lower is more stable)",
        fontweight="bold",
        pad=26,
    )
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False, loc="upper center", ncol=max(1, len(iter_models)), bbox_to_anchor=(0.5, 1.11))
    fig.tight_layout()
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out


def generate_all_report_artifacts(
    sweeps_dir: Path | str,
    output_dir: Path | str,
    train_iterations: int = 8,
) -> dict:
    """Discover all `sweep_summary.json` files under `sweeps_dir` and build tables & figures."""
    sweep_files = sorted(Path(sweeps_dir).rglob("sweep_summary.json"))
    if not sweep_files:
        raise FileNotFoundError(f"No sweep_summary.json files found under {sweeps_dir}")

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    aggregated = aggregate_multi_seed_sweeps(sweep_files, use_selected_threshold=True)

    (out / "multi_seed_summary.json").write_text(json.dumps(aggregated, indent=2) + "\n", encoding="utf-8")
    table_t8 = format_summary_markdown(aggregated, target_budget=train_iterations)
    table_t64 = format_summary_markdown(aggregated, target_budget=64)
    (out / "summary_tables.md").write_text(
        f"# Multi-seed experiment summary\n\n## Strict solve rate at T={train_iterations}\n\n"
        f"{table_t8}\n\n## Strict solve rate at T=64 (M0 single pass)\n\n{table_t64}\n",
        encoding="utf-8",
    )
    plot_scaling_curves(aggregated, out / "scaling_curves.png", train_iterations=train_iterations)
    if any(m["is_iterative"] for m in aggregated.values()):
        plot_overthinking_comparison(
            aggregated,
            out / "overthinking_comparison.png",
            train_iterations=train_iterations,
            target_budget=train_iterations * 2,
        )
    for split_name in ("test_id", "test_ood_le"):
        if any(split_name in m["splits"] for m in aggregated.values()):
            plot_compute_frontier(aggregated, out / f"compute_frontier_{split_name}.png", split_name=split_name)

    return aggregated
