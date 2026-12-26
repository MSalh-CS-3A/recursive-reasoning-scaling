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


def _select_policy_block(run: dict, use_selected_threshold: bool) -> dict:
    if "results_by_policy" in run:
        policy = "calibrated" if use_selected_threshold else "fixed_0.5"
        if policy in run["results_by_policy"]:
            return run["results_by_policy"][policy]
    tkey = f"{run['selected_threshold']:.1f}" if use_selected_threshold else "0.5"
    return run["results_by_threshold"][tkey]


def aggregate_multi_seed_sweeps(
    sweep_paths: Sequence[Path | str],
    use_selected_threshold: bool = True,
) -> dict:
    """Aggregate `sweep_summary.json` files keyed strictly by `(model_name, seed)`.

    Raises ValueError on duplicate `(model_name, seed)`, mismatched `dataset_id`,
    or inconsistent split sample counts across runs.
    """
    if not sweep_paths:
        raise ValueError("No sweep_summary.json files provided for aggregation")

    seen_keys: dict[tuple[str, int], Path] = {}
    dataset_ids: set[str] = set()
    split_counts: dict[str, int] = {}
    by_model: dict[str, list[dict]] = defaultdict(list)

    for raw_path in sweep_paths:
        path = Path(raw_path)
        data = json.loads(path.read_text(encoding="utf-8"))
        model_name = str(data["model_name"])
        if data.get("seed") is None:
            raise ValueError(f"Sweep {path} is missing a numeric seed")
        seed = int(data["seed"])
        pair = (model_name, seed)
        if pair in seen_keys:
            raise ValueError(
                f"Duplicate (model, seed)={pair} found in {seen_keys[pair]} and {path}; "
                "pass one phase or an explicit list of runs"
            )
        seen_keys[pair] = path

        if data.get("dataset_id") is not None:
            dataset_ids.add(str(data["dataset_id"]))
            if len(dataset_ids) > 1:
                raise ValueError(f"Mismatched dataset_id across sweeps: {sorted(dataset_ids)}")

        block = _select_policy_block(data, use_selected_threshold)
        for sp_name, sp_info in block["splits"].items():
            sp_n = int(sp_info["n"])
            if sp_name in split_counts and split_counts[sp_name] != sp_n:
                raise ValueError(
                    f"Split '{sp_name}' has inconsistent sample count ({sp_n} vs {split_counts[sp_name]}) in {path}"
                )
            split_counts[sp_name] = sp_n

        by_model[model_name].append(data)

    aggregated: dict[str, dict] = {}
    for model_name, runs in sorted(by_model.items()):
        is_iterative = bool(runs[0]["is_iterative"])
        params = int(runs[0]["params"])
        seeds = sorted(int(r["seed"]) for r in runs)
        split_names = sorted({
            sp for r in runs for sp in _select_policy_block(r, use_selected_threshold)["splits"]
        })

        splits_agg: dict[str, dict] = {}
        for split_name in split_names:
            if not is_iterative:
                strict_vals, iou_vals = [], []
                for r in runs:
                    sp = _select_policy_block(r, use_selected_threshold)["splits"].get(split_name)
                    if sp:
                        strict_vals.append(sp["summary"]["strict_solve_rate"])
                        iou_vals.append(sp["summary"]["mean_iou"])
                splits_agg[split_name] = {
                    "n": split_counts[split_name],
                    "strict_solve_rate": _mean_std(strict_vals),
                    "mean_iou": _mean_std(iou_vals),
                }
            else:
                budgets = sorted({
                    int(s["iteration"])
                    for r in runs
                    for s in _select_policy_block(r, use_selected_threshold)["splits"]
                    .get(split_name, {})
                    .get("per_step", [])
                })
                by_budget = {}
                for b in budgets:
                    strict_vals, iou_vals = [], []
                    for r in runs:
                        sp = _select_policy_block(r, use_selected_threshold)["splits"].get(split_name)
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
                gains_by_to: dict[str, list[float]] = defaultdict(list)
                regressions_by_to: dict[str, list[float]] = defaultdict(list)
                delta_by_to: dict[str, list[float]] = defaultdict(list)

                for r in runs:
                    sp = _select_policy_block(r, use_selected_threshold)["splits"].get(split_name)
                    if not (sp and sp.get("overthinking_from_train")):
                        continue
                    sp_n = int(sp["n"])
                    anchor = sp.get("train_iterations")
                    rate_by_t = {int(s["iteration"]): float(s["strict_solve_rate"]) for s in sp["per_step"]}
                    for item in sp["overthinking_from_train"]:
                        to_t = int(item["to_iteration"])
                        to_key = str(to_t)
                        gains = int(item["incorrect_to_correct"])
                        regs = int(item["correct_to_incorrect"])
                        gains_by_to[to_key].append(gains)
                        regressions_by_to[to_key].append(regs)
                        if anchor is not None and anchor in rate_by_t and to_t in rate_by_t:
                            delta_actual = rate_by_t[to_t] - rate_by_t[anchor]
                            delta_from_counts = (gains - regs) / sp_n
                            if abs(delta_actual - delta_from_counts) > 1e-9:
                                raise ValueError(
                                    f"Solve-rate delta mismatch on {model_name}/{split_name} T={to_t}: "
                                    f"{delta_actual} vs (gains-regressions)/N={delta_from_counts}"
                                )
                            delta_by_to[to_key].append(delta_actual)
                        if item["regression_rate"] is not None:
                            overthinking_by_to[to_key].append(item["regression_rate"])

                splits_agg[split_name] = {
                    "n": split_counts[split_name],
                    "budgets": budgets,
                    "by_budget": by_budget,
                    "overthinking_from_train": {
                        k: _mean_std(v) for k, v in sorted(overthinking_by_to.items(), key=lambda kv: int(kv[0]))
                    },
                    "gains_from_train": {
                        k: _mean_std(v) for k, v in sorted(gains_by_to.items(), key=lambda kv: int(kv[0]))
                    },
                    "regressions_from_train": {
                        k: _mean_std(v) for k, v in sorted(regressions_by_to.items(), key=lambda kv: int(kv[0]))
                    },
                    "delta_from_train": {
                        k: _mean_std(v) for k, v in sorted(delta_by_to.items(), key=lambda kv: int(kv[0]))
                    },
                }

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
            "dataset_id": next(iter(dataset_ids), None),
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
    """Render a multi-seed Markdown comparison table listing actual seeds per model."""
    splits = [s for s in SPLIT_TITLES if any(s in m["splits"] for m in aggregated.values())]
    header = ["Model", "Params", "Seeds", *(SPLIT_TITLES[s] for s in splits)]
    lines = ["| " + " | ".join(header) + " |", "|---" * len(header) + "|"]
    for name, info in aggregated.items():
        seed_list = ", ".join(str(s) for s in info["seeds"])
        cells = [f"`{name}`", f"{info['params']:,}", seed_list]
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


def format_gains_regressions_markdown(aggregated: dict, train_iterations: int = 8) -> str:
    """Render Gains vs T_train and Regressions vs T_train table (issue #20 §6)."""
    lines = [
        f"| Model | Split | N | Budget | S({train_iterations}) | S(T) | Delta (pp) | Gains vs {train_iterations} | Regressions vs {train_iterations} | Overthinking (%) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, info in aggregated.items():
        if not info["is_iterative"]:
            continue
        for sp_name in SPLIT_TITLES:
            sp = info["splits"].get(sp_name)
            if not sp or not sp.get("gains_from_train"):
                continue
            n_val = sp["n"]
            s_base = sp["by_budget"].get(str(train_iterations), {}).get("strict_solve_rate", {}).get("mean")
            if s_base is None:
                continue
            for to_key in sorted(sp["gains_from_train"], key=int):
                s_to = sp["by_budget"][to_key]["strict_solve_rate"]["mean"]
                gains = sp["gains_from_train"][to_key]["mean"]
                regs = sp["regressions_from_train"][to_key]["mean"]
                delta_pp = (s_to - s_base) * 100.0
                ot = sp["overthinking_from_train"].get(to_key, {}).get("mean")
                ot_str = "—" if ot is None else f"{ot * 100.0:.1f}%"
                lines.append(
                    f"| `{name}` | `{sp_name}` | {n_val} | {to_key} | "
                    f"{s_base * 100:.1f}% | {s_to * 100:.1f}% | {delta_pp:+.1f} | "
                    f"{gains:.1f} | {regs:.1f} | {ot_str} |"
                )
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
        fig.legend(
            handles,
            labels,
            loc="upper center",
            ncol=min(5, len(labels)),
            frameon=False,
            bbox_to_anchor=(0.5, 1.03),
        )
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
                ax.scatter(
                    [macs / 1e6],
                    [rate * 100.0],
                    label=style["label"],
                    color=style["color"],
                    marker=style["marker"],
                    s=80,
                    zorder=4,
                )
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


def plot_latency_frontier(aggregated: dict, output_path: Path | str, split_name: str = "test_id") -> Path:
    """Plot strict solve rate vs measured 15x15 latency (ms/sample) per issue #20 §5."""
    fig, ax = plt.subplots(figsize=(6.8, 4.4))
    for model_name, info in aggregated.items():
        sp = info["splits"].get(split_name)
        if not sp:
            continue
        style = MODEL_STYLES.get(model_name, {"label": model_name, "color": None, "linestyle": "-", "marker": "o"})
        if not info["is_iterative"]:
            lat = info["latency_15x15_ms_per_sample"].get("single", {}).get("mean")
            rate = sp["strict_solve_rate"]["mean"]
            if lat is not None and rate is not None:
                ax.scatter(
                    [lat],
                    [rate * 100.0],
                    label=style["label"],
                    color=style["color"],
                    marker=style["marker"],
                    s=80,
                    zorder=4,
                )
        else:
            xs, ys = [], []
            for b in sp["budgets"]:
                lat = info["latency_15x15_ms_per_sample"].get(str(b), {}).get("mean")
                rate = sp["by_budget"][str(b)]["strict_solve_rate"]["mean"]
                if lat is not None and rate is not None:
                    xs.append(lat)
                    ys.append(rate * 100.0)
            if xs:
                ax.plot(xs, ys, label=style["label"], color=style["color"], marker=style["marker"], linewidth=2.0)

    ax.set_xscale("log")
    ax.set_xlabel("Measured inference latency (ms / sample, 15x15)")
    ax.set_ylabel("Strict solve rate (%)")
    ax.set_title(f"Latency / accuracy frontier — {SPLIT_TITLES.get(split_name, split_name)}", fontweight="bold")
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
    sweeps_dir: Path | str | None = None,
    output_dir: Path | str = Path("reports/experiments"),
    train_iterations: int = 8,
    *,
    sweep_paths: Sequence[Path | str] | None = None,
    phase: str | None = None,
) -> dict:
    """Aggregate one phase (or explicit sweep list) and build tables & figures."""
    if sweep_paths is not None:
        files = [Path(p) for p in sweep_paths]
    elif sweeps_dir is not None:
        base = Path(sweeps_dir) / phase if phase else Path(sweeps_dir)
        files = sorted(base.rglob("sweep_summary.json"))
    else:
        raise ValueError("Provide either sweeps_dir or an explicit sweep_paths list")

    if not files:
        raise FileNotFoundError("No sweep_summary.json files found for the requested phase/paths")

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    aggregated = aggregate_multi_seed_sweeps(files, use_selected_threshold=True)

    (out / "multi_seed_summary.json").write_text(json.dumps(aggregated, indent=2) + "\n", encoding="utf-8")
    table_t8 = format_summary_markdown(aggregated, target_budget=train_iterations)
    table_t64 = format_summary_markdown(aggregated, target_budget=64)
    table_gains = format_gains_regressions_markdown(aggregated, train_iterations=train_iterations)
    (out / "summary_tables.md").write_text(
        f"# Multi-seed experiment summary\n\n## Strict solve rate at T={train_iterations}\n\n"
        f"{table_t8}\n\n## Strict solve rate at T=64 (M0 single pass)\n\n{table_t64}\n\n"
        f"## Scaling relative to T={train_iterations} (Gains vs {train_iterations} / Regressions vs {train_iterations})\n\n"
        f"{table_gains}\n",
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
            plot_latency_frontier(aggregated, out / f"latency_frontier_{split_name}.png", split_name=split_name)

    return aggregated
