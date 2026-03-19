# scripts/05_report.py
"""
Generate all tables and figures for the generalisation study.

Reads:  results/generalisation_results*.csv
Writes: results/figures/  (PNG plots)
        results/tables/   (CSV + formatted txt)

Backward-compatible: if the CSV has a 'coral_mode' column (old format)
it is renamed to 'method' on load so all plotting functions work uniformly.

New in this version
-------------------
* Supports method column with values: none, coral, tca, finetune
* plot_method_comparison() — side-by-side bAcc at each calib_frac per method
* plot_ablation_resample() — compare native-fs vs resampled Paderborn results
  (pass two CSVs with --results_csv path1 path2 and --compare_resample)
* save_stats_tests() now covers all methods vs no-adaptation baseline

Usage:
    python scripts/05_report.py
    python scripts/05_report.py --results_csv results/my_results.csv
    python scripts/05_report.py --compare_resample \\
        results/generalisation_results_pad_stratified.csv \\
        results/generalisation_results_pad_12k_stratified.csv
"""
from __future__ import annotations

from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from scipy import stats as sp_stats

# ---------------------------------------------------------------------------
# Output directories
# ---------------------------------------------------------------------------
RESULTS_DIR = Path("results")
FIG_DIR     = RESULTS_DIR / "figures"
TAB_DIR     = RESULTS_DIR / "tables"

FIG_DIR.mkdir(parents=True, exist_ok=True)
TAB_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Method display config
# ---------------------------------------------------------------------------
METHOD_LABELS: dict[str, str] = {
    "none":        "No adaptation",
    "coral":       "CORAL",
    "tca":         "TCA",
    "finetune":    "Fine-tune",
    # legacy coral_mode values — kept for backward compat
    "calib_only":  "CORAL (calib only)",
    "remain_pool": "CORAL (remain pool)",
}

METHOD_COLORS: dict[str, str] = {
    "none":        "#555555",
    "coral":       "#2196F3",
    "tca":         "#FF9800",
    "finetune":    "#9C27B0",
    "calib_only":  "#2196F3",
    "remain_pool": "#4CAF50",
}

METHOD_MARKERS: dict[str, str] = {
    "none":        "s",
    "coral":       "o",
    "tca":         "^",
    "finetune":    "D",
    "calib_only":  "o",
    "remain_pool": "^",
}


def _label(m: str) -> str:
    return METHOD_LABELS.get(m, m)

def _color(m: str) -> str:
    return METHOD_COLORS.get(m, "#888888")

def _marker(m: str) -> str:
    return METHOD_MARKERS.get(m, "x")


# ---------------------------------------------------------------------------
# Plotting style
# ---------------------------------------------------------------------------
plt.rcParams.update({
    "font.family":     "sans-serif",
    "font.size":       11,
    "axes.titlesize":  12,
    "axes.labelsize":  11,
    "legend.fontsize": 10,
    "figure.dpi":      150,
    "axes.spines.top":    False,
    "axes.spines.right":  False,
})


# ---------------------------------------------------------------------------
# Load & normalise CSV  (handles both old coral_mode and new method columns)
# ---------------------------------------------------------------------------

def load_results(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    # Backward compat: rename coral_mode → method
    if "coral_mode" in df.columns and "method" not in df.columns:
        df = df.rename(columns={"coral_mode": "method"})
    if "method" not in df.columns:
        raise ValueError(f"{csv_path} has neither 'method' nor 'coral_mode' column.")
    return df


# ---------------------------------------------------------------------------
# Helper: aggregate over seeds
# ---------------------------------------------------------------------------

def agg(df: pd.DataFrame, metric: str,
        fracs: list[float]) -> dict[str, list[tuple[float, float, float]]]:
    """Returns {method: [(frac, mean, std), ...]} aggregated over seeds."""
    methods = df["method"].unique().tolist()
    out: dict[str, list] = {}
    for method in methods:
        sub = df[df["method"] == method]
        pts = []
        for fr in fracs:
            vals = sub[sub["calib_frac"] == fr][metric].astype(float).values
            if len(vals) == 0:
                pts.append((fr, np.nan, np.nan))
            else:
                pts.append((
                    fr,
                    float(np.mean(vals)),
                    float(np.std(vals, ddof=1) if len(vals) > 1 else 0.0),
                ))
        out[method] = pts
    return out


# ---------------------------------------------------------------------------
# Figure: bAcc vs calib_frac  (one line per method)
# ---------------------------------------------------------------------------

def plot_bacc_vs_frac(df: pd.DataFrame, metric: str,
                      title: str, fname: str,
                      annotate_sig: bool = True) -> None:
    """
    Line plot of bAcc vs calibration fraction, one line per method.
    When annotate_sig=True, significance markers (* ** ***) from paired
    t-tests vs no-adaptation are drawn at each data point for non-baseline
    methods, coloured to match the line.
    """
    fracs = sorted(df["calib_frac"].unique().tolist())
    aggs  = agg(df, metric, fracs)

    fig, ax = plt.subplots(figsize=(7, 5))
    for method, pts in aggs.items():
        x = [p[0] for p in pts]
        y = [p[1] for p in pts]
        e = [p[2] for p in pts]
        ax.errorbar(x, y, yerr=e,
                    label=_label(method),
                    color=_color(method),
                    marker=_marker(method),
                    capsize=5, linewidth=1.8, markersize=7)

    # Annotate significance vs no-adaptation
    if annotate_sig and "none" in df["method"].unique():
        base_sub = df[df["method"] == "none"]
        non_base = [m for m in df["method"].unique() if m != "none"]
        for method in non_base:
            sub = df[df["method"] == method]
            for frac in fracs:
                base_vals = (base_sub[base_sub["calib_frac"] == frac]
                             .sort_values("seed")[metric].values)
                comp_vals = (sub[sub["calib_frac"] == frac]
                             .sort_values("seed")[metric].values)
                if len(base_vals) != len(comp_vals) or len(base_vals) < 2:
                    continue
                _, p = sp_stats.ttest_rel(comp_vals, base_vals)
                sig = _sig_label(p)
                if not sig:
                    continue
                mean_y = float(np.mean(comp_vals))
                std_y  = float(np.std(comp_vals, ddof=1))
                # place marker just above the error bar
                ax.text(frac, mean_y + std_y + 0.008, sig,
                        ha="center", va="bottom", fontsize=10,
                        fontweight="bold", color=_color(method))

    ax.set_xlabel("Calibration fraction of remaining target bearings")
    ax.set_ylabel("Balanced accuracy (mean ± std over seeds)")
    ax.set_title(title)
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.2f"))
    ax.set_ylim(bottom=max(0.0, ax.get_ylim()[0] - 0.02))

    # significance legend note
    if annotate_sig:
        ax.text(0.98, 0.02,
                "vs no-adaptation:\n* p<0.05  ** p<0.01  *** p<0.001",
                transform=ax.transAxes, ha="right", va="bottom",
                fontsize=8, color="#555555",
                bbox=dict(boxstyle="round,pad=0.3", fc="white", alpha=0.7))

    ax.legend(framealpha=0.9)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fpath = FIG_DIR / fname
    fig.savefig(fpath, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved figure → {fpath}")


# ---------------------------------------------------------------------------
# Figure: improvement bars  (ΔbAcc mixed − source per method × task)
# ---------------------------------------------------------------------------

def _sig_label(p: float) -> str:
    if p < 0.001: return "***"
    if p < 0.01:  return "**"
    if p < 0.05:  return "*"
    return ""


def plot_improvement_bars(df: pd.DataFrame,
                          fname: str = "improvement_bars.png") -> None:
    """
    Per-calibration-fraction improvement bars (ΔbAcc adapted − source-only).
    Non-none methods are shown; significance vs no-adaptation is annotated
    above each bar (* p<0.05, ** p<0.01, *** p<0.001).
    One subplot per task (3-class and Binary FD).
    """
    tasks = {
        "3-class (H/IR/OR)": ("bacc_3c_source", "bacc_3c_mixed"),
        "Binary FD":          ("bacc_fd_source", "bacc_fd_mixed"),
    }
    fracs   = sorted(df["calib_frac"].unique())
    methods = [m for m in df["method"].unique() if m != "none"]
    n_fracs = len(fracs)
    n_meth  = len(methods)
    width   = 0.8 / n_meth
    offsets = np.linspace(-(n_meth - 1) / 2 * width,
                           (n_meth - 1) / 2 * width, n_meth)
    x = np.arange(n_fracs)

    fig, axes = plt.subplots(1, len(tasks), figsize=(5 * len(tasks), 5), sharey=False)
    if len(tasks) == 1:
        axes = [axes]

    for ax, (task_label, (src_col, mix_col)) in zip(axes, tasks.items()):
        # baseline: no-adaptation delta per seed per frac
        base_sub = df[df["method"] == "none"]

        for i, method in enumerate(methods):
            sub = df[df["method"] == method]
            bar_means, bar_errs, sig_labels = [], [], []

            for frac in fracs:
                diff = (sub[sub["calib_frac"] == frac][mix_col].astype(float).values
                        - sub[sub["calib_frac"] == frac][src_col].astype(float).values)
                bar_means.append(float(np.mean(diff)))
                bar_errs.append(float(np.std(diff, ddof=1)) if len(diff) > 1 else 0.0)

                # paired t-test vs no-adaptation (match by seed)
                base_vals = (base_sub[base_sub["calib_frac"] == frac]
                             .sort_values("seed")[mix_col].values)
                comp_vals = (sub[sub["calib_frac"] == frac]
                             .sort_values("seed")[mix_col].values)
                if len(base_vals) == len(comp_vals) and len(base_vals) > 1:
                    _, p = sp_stats.ttest_rel(comp_vals, base_vals)
                    sig_labels.append(_sig_label(p))
                else:
                    sig_labels.append("")

            bars = ax.bar(x + offsets[i], bar_means, width,
                          yerr=bar_errs, capsize=4,
                          label=_label(method),
                          color=_color(method),
                          alpha=0.85, error_kw={"linewidth": 1.1})

            # annotate significance above each bar
            for bar, sig, mean, err in zip(bars, sig_labels, bar_means, bar_errs):
                if sig:
                    y_pos = mean + err + 0.005
                    ax.text(bar.get_x() + bar.get_width() / 2, y_pos,
                            sig, ha="center", va="bottom",
                            fontsize=9, fontweight="bold",
                            color=_color(method))

        ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
        ax.set_xticks(x)
        ax.set_xticklabels([f"{f:.2f}" for f in fracs])
        ax.set_xlabel("Calibration fraction")
        ax.set_ylabel("ΔbAcc (adapted − source-only)")
        ax.set_title(task_label)
        ax.legend(framealpha=0.9, fontsize=9)
        ax.grid(axis="y", alpha=0.3)

    fig.suptitle("Gain from domain adaptation by calibration fraction\n"
                 "(significance vs no-adaptation: * p<0.05  ** p<0.01  *** p<0.001)",
                 fontsize=11)
    fig.tight_layout()
    fpath = FIG_DIR / fname
    fig.savefig(fpath, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved figure → {fpath}")


# ---------------------------------------------------------------------------
# Figure: heat-map  (seed × calib_frac for one method)
# ---------------------------------------------------------------------------

def plot_heatmap(df: pd.DataFrame, metric: str = "bacc_3c_mixed",
                 method: str = "coral",
                 fname: str = "heatmap_seeds_frac.png") -> None:
    sub   = df[df["method"] == method]
    if sub.empty:
        print(f"  [heatmap] no rows for method={method!r} — skipped")
        return
    fracs = sorted(sub["calib_frac"].unique().tolist())
    seeds = sorted(sub["seed"].unique().tolist())

    mat = np.full((len(seeds), len(fracs)), np.nan)
    for r, s in enumerate(seeds):
        for c, fr in enumerate(fracs):
            v = sub[(sub["seed"] == s) & (sub["calib_frac"] == fr)][metric].values
            if len(v):
                mat[r, c] = float(v[0])

    fig, ax = plt.subplots(
        figsize=(max(5, len(fracs) * 1.2), max(4, len(seeds) * 0.45))
    )
    im = ax.imshow(mat, aspect="auto", cmap="RdYlGn",
                   vmin=max(0.3, np.nanmin(mat) - 0.05),
                   vmax=min(1.0, np.nanmax(mat) + 0.02))
    plt.colorbar(im, ax=ax, label="bAcc")
    ax.set_xticks(range(len(fracs)))
    ax.set_xticklabels([f"{f:.2f}" for f in fracs])
    ax.set_yticks(range(len(seeds)))
    ax.set_yticklabels([str(s) for s in seeds])
    ax.set_xlabel("Calibration fraction")
    ax.set_ylabel("Seed")
    ax.set_title(
        f"bAcc [{metric}]  method={_label(method)}\n"
        "per seed × calibration fraction"
    )
    for r in range(len(seeds)):
        for c in range(len(fracs)):
            v = mat[r, c]
            if not np.isnan(v):
                ax.text(c, r, f"{v:.2f}", ha="center", va="center",
                        fontsize=8,
                        color="black" if 0.35 < v < 0.85 else "white")
    fig.tight_layout()
    fpath = FIG_DIR / fname
    fig.savefig(fpath, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved figure → {fpath}")


# ---------------------------------------------------------------------------
# Figure: resampling ablation  (native fs vs resampled Paderborn)
# ---------------------------------------------------------------------------

def plot_ablation_resample(df_native: pd.DataFrame,
                           df_resampled: pd.DataFrame,
                           fname: str = "ablation_resample.png") -> None:
    """
    Side-by-side: 3-class bAcc for native-rate vs resampled Paderborn,
    one panel per method (methods present in both DataFrames).
    Solid lines = native; dashed = resampled.

    This plot directly addresses the critique that spectral features at
    12 kHz and 64 kHz measure physically different things.
    """
    methods = [m for m in df_native["method"].unique()
               if m in df_native["method"].unique()]
    fracs   = sorted(set(df_native["calib_frac"].unique())
                     & set(df_resampled["calib_frac"].unique()))

    fig, ax = plt.subplots(figsize=(7, 5))

    for method in methods:
        for df, linestyle, tag in [
            (df_native,   "-",  "64 kHz (native)"),
            (df_resampled, "--", "12 kHz (resampled)"),
        ]:
            sub = df[df["method"] == method]
            pts = []
            for fr in fracs:
                vals = sub[sub["calib_frac"] == fr]["bacc_3c_mixed"].astype(float).values
                pts.append((fr, np.nanmean(vals), np.nanstd(vals)))
            x = [p[0] for p in pts]
            y = [p[1] for p in pts]
            e = [p[2] for p in pts]
            ax.errorbar(x, y, yerr=e,
                        label=f"{_label(method)} [{tag}]",
                        color=_color(method), linestyle=linestyle,
                        marker=_marker(method), capsize=4,
                        linewidth=1.6, markersize=6)

    ax.set_xlabel("Calibration fraction")
    ax.set_ylabel("3-class balanced accuracy (mean ± std)")
    ax.set_title("Sampling-rate ablation: native 64 kHz (—) vs resampled 12 kHz (--)")
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.2f"))
    ax.legend(framealpha=0.9, fontsize=9, ncol=2)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fpath = FIG_DIR / fname
    fig.savefig(fpath, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved figure → {fpath}")


# ---------------------------------------------------------------------------
# Table 1: summary stats per method × calib_frac
# ---------------------------------------------------------------------------

def build_summary_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for method in df["method"].unique():
        sub = df[df["method"] == method]
        for frac in sorted(sub["calib_frac"].unique()):
            s = sub[sub["calib_frac"] == frac]
            row = {
                "Method":        _label(method),
                "Calib frac":    f"{frac:.2f}",
                "N seeds":       len(s),
                "3c_src mean":   f"{s['bacc_3c_source'].mean():.4f}",
                "3c_src std":    f"{s['bacc_3c_source'].std(ddof=1):.4f}",
                "3c_mix mean":   f"{s['bacc_3c_mixed'].mean():.4f}",
                "3c_mix std":    f"{s['bacc_3c_mixed'].std(ddof=1):.4f}",
                "fd_src mean":   f"{s['bacc_fd_source'].mean():.4f}",
                "fd_src std":    f"{s['bacc_fd_source'].std(ddof=1):.4f}",
                "fd_mix mean":   f"{s['bacc_fd_mixed'].mean():.4f}",
                "fd_mix std":    f"{s['bacc_fd_mixed'].std(ddof=1):.4f}",
            }
            rows.append(row)
    return pd.DataFrame(rows)


def save_summary_table(df_results: pd.DataFrame) -> None:
    tbl = build_summary_table(df_results)
    csv_path = TAB_DIR / "summary_table.csv"
    txt_path = TAB_DIR / "summary_table.txt"
    tbl.to_csv(csv_path, index=False)
    with txt_path.open("w", encoding="utf-8") as f:
        f.write("GENERALISATION STUDY — SUMMARY TABLE\n")
        f.write("=" * 120 + "\n")
        f.write(tbl.to_string(index=False))
        f.write("\n")
    print(f"  Saved table  → {csv_path}")
    print(f"  Saved table  → {txt_path}")
    print("\n" + "=" * 120)
    print(tbl.to_string(index=False))
    print("=" * 120 + "\n")


# ---------------------------------------------------------------------------
# Table 2: best result per method
# ---------------------------------------------------------------------------

def save_best_per_method_table(df_results: pd.DataFrame) -> None:
    rows = []
    for method in df_results["method"].unique():
        sub = df_results[df_results["method"] == method]
        for task, src_col, mix_col in [
            ("3-class",   "bacc_3c_source", "bacc_3c_mixed"),
            ("Binary FD", "bacc_fd_source", "bacc_fd_mixed"),
        ]:
            grp = sub.groupby("calib_frac")[mix_col].mean()
            if grp.empty:
                continue
            best_frac = grp.idxmax()
            s = sub[sub["calib_frac"] == best_frac]
            rows.append({
                "Method":          _label(method),
                "Task":            task,
                "Best calib frac": f"{best_frac:.2f}",
                "Src mean":        f"{s[src_col].mean():.4f}",
                "Src std":         f"{s[src_col].std(ddof=1):.4f}",
                "Mix mean":        f"{s[mix_col].mean():.4f}",
                "Mix std":         f"{s[mix_col].std(ddof=1):.4f}",
                "Δ (mix−src)":     f"{(s[mix_col] - s[src_col]).mean():.4f}",
            })

    tbl = pd.DataFrame(rows)
    csv_path = TAB_DIR / "best_per_method.csv"
    txt_path = TAB_DIR / "best_per_method.txt"
    tbl.to_csv(csv_path, index=False)
    with txt_path.open("w", encoding="utf-8") as f:
        f.write("BEST RESULT PER METHOD\n")
        f.write("=" * 100 + "\n")
        f.write(tbl.to_string(index=False))
        f.write("\n")
    print(f"  Saved table  → {csv_path}")
    print(f"  Saved table  → {txt_path}")
    print("\n" + "=" * 100)
    print(tbl.to_string(index=False))
    print("=" * 100 + "\n")


# ---------------------------------------------------------------------------
# Table 3: paired t-tests  (each method vs no-adaptation, per task × frac)
# ---------------------------------------------------------------------------

def save_stats_tests(df_results: pd.DataFrame) -> None:
    tasks = [
        ("3-class",   "bacc_3c_mixed"),
        ("Binary FD", "bacc_fd_mixed"),
    ]
    fracs   = sorted(df_results["calib_frac"].unique())
    methods = [m for m in df_results["method"].unique() if m != "none"]

    rows = []
    for (task_label, metric), frac in product(tasks, fracs):
        base = (df_results[(df_results["method"] == "none") &
                           (df_results["calib_frac"] == frac)]
                .sort_values("seed")[metric].values)

        for method in methods:
            comp = (df_results[(df_results["method"] == method) &
                               (df_results["calib_frac"] == frac)]
                    .sort_values("seed")[metric].values)

            if len(base) != len(comp) or len(base) < 2:
                continue

            diff         = comp - base
            t_stat, p_val = sp_stats.ttest_rel(comp, base)
            sig = ("***" if p_val < 0.001 else
                   "**"  if p_val < 0.01  else
                   "*"   if p_val < 0.05  else "ns")

            rows.append({
                "Task":         task_label,
                "Calib frac":   f"{frac:.2f}",
                "Comparison":   f"{_label(method)} vs No adaptation",
                "Mean Δ":       f"{diff.mean():+.4f}",
                "Std Δ":        f"{diff.std(ddof=1):.4f}",
                "t-stat":       f"{t_stat:.3f}",
                "p-value":      f"{p_val:.4f}",
                "Significance": sig,
            })

    tbl = pd.DataFrame(rows)
    csv_path = TAB_DIR / "stats_tests.csv"
    txt_path = TAB_DIR / "stats_tests.txt"
    tbl.to_csv(csv_path, index=False)
    with txt_path.open("w", encoding="utf-8") as f:
        f.write("PAIRED T-TEST: each method vs No adaptation (matched by seed)\n")
        f.write("Significance: *** p<0.001  ** p<0.01  * p<0.05  ns = not significant\n")
        f.write("=" * 110 + "\n")
        f.write(tbl.to_string(index=False))
        f.write("\n")
    print(f"  Saved table  → {csv_path}")
    print(f"  Saved table  → {txt_path}")
    print("\n" + "=" * 110)
    print(tbl.to_string(index=False))
    print("=" * 110 + "\n")


# ---------------------------------------------------------------------------
# Artificial vs real damage comparison (unchanged from original)
# ---------------------------------------------------------------------------

def _plot_comparison(df_art: pd.DataFrame, df_real: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=False)
    datasets = [("artificial", df_art), ("real", df_real)]
    metrics  = [("bacc_3c_mixed", "3-class"), ("bacc_fd_mixed", "Binary FD")]

    for ax, (metric, metric_label) in zip(axes, metrics):
        for dtype, df in datasets:
            for method in df["method"].unique():
                sub   = df[df["method"] == method]
                grp   = sub.groupby("calib_frac")[metric]
                means = grp.mean()
                stds  = grp.std()
                label = f"{_label(method)} [{dtype}]"
                ls    = "-" if dtype == "real" else "--"
                ax.errorbar(means.index, means.values, yerr=stds.values,
                            marker=_marker(method), color=_color(method),
                            linestyle=ls, capsize=3, label=label, alpha=0.85)
        ax.set_xlabel("Calibration fraction")
        ax.set_ylabel("Balanced accuracy")
        ax.set_title(f"{metric_label}: artificial (--) vs real (—)")
        ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1, decimals=0))
        ax.legend(fontsize=8, ncol=2)

    fig.suptitle("CWRU → Paderborn: artificial vs real damage target", fontsize=13)
    fig.tight_layout()
    out = FIG_DIR / "comparison_artificial_vs_real.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved → {out}")


# ---------------------------------------------------------------------------
# *** CONFIGURE REPORT HERE ***
# ---------------------------------------------------------------------------

# CSVs to report on.  All generalisation_results*.csv files in results/ are
# picked up automatically — just leave this as None unless you want to
# report on a specific file only.
RESULTS_CSVS: list[Path] | None = None   # None = auto-detect

# To generate the sampling-rate ablation comparison figure, set both paths:
# RESULTS_CSVS = [
#     Path("results/generalisation_results_paderborn_stratified.csv"),   # native 64 kHz
#     Path("results/generalisation_results_paderborn_12k_stratified.csv"), # resampled 12 kHz
# ]
# ...and set this to True:
COMPARE_RESAMPLE = False

# Which method's results to show in the per-seed heatmap
BEST_METHOD = "coral"   # options: "none", "coral", "tca", "finetune"

# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    # ---- Determine input CSVs ----
    if RESULTS_CSVS is not None:
        csv_paths = RESULTS_CSVS
    else:
        csv_paths = sorted(RESULTS_DIR.glob("generalisation_results*.csv"))
        if not csv_paths:
            raise FileNotFoundError(
                "No results CSVs found in results/\n"
                "Run 04_experiment.py first."
            )

    # ---- Resampling ablation mode ----
    if COMPARE_RESAMPLE:
        if len(csv_paths) != 2:
            raise ValueError(
                "Set RESULTS_CSVS to exactly two paths when COMPARE_RESAMPLE=True:\n"
                "  [native_csv_path, resampled_csv_path]"
            )
        df_native    = load_results(csv_paths[0])
        df_resampled = load_results(csv_paths[1])
        print(f"Loaded native    : {csv_paths[0]}  ({len(df_native)} rows)")
        print(f"Loaded resampled : {csv_paths[1]}  ({len(df_resampled)} rows)")
        plot_ablation_resample(df_native, df_resampled)
        print("\nAblation figure written.")
        return

    # ---- Per-file reports ----
    dfs: dict[str, pd.DataFrame] = {}
    for csv_path in csv_paths:
        df = load_results(csv_path)

        if "target_damage_type" in df.columns:
            dtype = df["target_damage_type"].iloc[0]
        elif "artificial" in csv_path.stem:
            dtype = "artificial"
        elif "real" in csv_path.stem:
            dtype = "real"
        else:
            dtype = "all"
        dfs[dtype] = df
        print(f"Loaded {len(df)} rows from {csv_path}  [damage_type={dtype}]")

        sub     = dtype if dtype != "all" else ""
        fig_sub = FIG_DIR / sub if sub else FIG_DIR
        tab_sub = TAB_DIR / sub if sub else TAB_DIR
        fig_sub.mkdir(parents=True, exist_ok=True)
        tab_sub.mkdir(parents=True, exist_ok=True)

        _orig_fig, _orig_tab = FIG_DIR, TAB_DIR
        globals()["FIG_DIR"] = fig_sub
        globals()["TAB_DIR"] = tab_sub

        tag = f" [{dtype} damage]" if dtype != "all" else ""

        print(f"\n--- Generating figures{tag} ---")
        plot_bacc_vs_frac(
            df, "bacc_3c_mixed",
            title=f"3-class bAcc vs calibration fraction{tag}\n(CWRU → Paderborn, mixed/adapted training)",
            fname="bacc_3class_vs_calibfrac.png",
        )
        plot_bacc_vs_frac(
            df, "bacc_fd_mixed",
            title=f"Binary FD bAcc vs calibration fraction{tag}\n(CWRU → Paderborn, mixed/adapted training)",
            fname="bacc_fd_vs_calibfrac.png",
        )
        plot_bacc_vs_frac(
            df, "bacc_3c_source",
            title=f"3-class bAcc source-only (sanity: should be flat){tag}",
            fname="bacc_3class_source_only.png",
        )
        plot_improvement_bars(df)

        best = BEST_METHOD
        if best not in df["method"].unique():
            best = df["method"].iloc[0]
        plot_heatmap(df, metric="bacc_3c_mixed", method=best,
                     fname=f"heatmap_3c_{best}.png")
        plot_heatmap(df, metric="bacc_fd_mixed",  method=best,
                     fname=f"heatmap_fd_{best}.png")

        print(f"\n--- Generating tables{tag} ---")
        save_summary_table(df)
        save_best_per_method_table(df)
        save_stats_tests(df)

        globals()["FIG_DIR"] = _orig_fig
        globals()["TAB_DIR"] = _orig_tab

    if "artificial" in dfs and "real" in dfs:
        print("\n--- Generating artificial vs real comparison ---")
        _plot_comparison(dfs["artificial"], dfs["real"])

    print("\nAll outputs written to:")
    print(f"  Figures → {FIG_DIR}/")
    print(f"  Tables  → {TAB_DIR}/")


if __name__ == "__main__":
    main()