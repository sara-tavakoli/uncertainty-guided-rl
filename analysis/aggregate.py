"""Loads raw run outputs, aligns eval curves across seeds, and computes summary statistics
(AUC, final performance, Welch's t-test and Mann-Whitney U vs. BEDER) for each environment.
"""

import glob
import json
import os

import numpy as np
import pandas as pd
from scipy import stats

RESULTS_ROOT = os.path.join(os.path.dirname(__file__), "..", "results")
RAW_ROOT = os.path.join(RESULTS_ROOT, "raw")
SUMMARY_ROOT = os.path.join(RESULTS_ROOT, "summary")


def load_eval_curves(group: str, env_id: str, method: str) -> dict:
    """Returns {seed: (steps, mean_returns)} for every seed found."""
    pattern = os.path.join(RAW_ROOT, group, env_id, method, "seed_*", "eval.csv")
    curves = {}
    for path in sorted(glob.glob(pattern)):
        seed = int(path.split("seed_")[-1].split(os.sep)[0])
        df = pd.read_csv(path)
        curves[seed] = (df["step"].to_numpy(), df["mean_return"].to_numpy())
    return curves


def mean_and_ci(curves: dict):
    """Stacks aligned per-seed curves and returns (steps, mean, ci95_halfwidth)."""
    steps = None
    values = []
    for _, (s, v) in curves.items():
        if steps is None:
            steps = s
        values.append(v)
    values = np.stack(values, axis=0)  # (n_seeds, n_points)
    mean = values.mean(axis=0)
    n = values.shape[0]
    sem = values.std(axis=0, ddof=1) / np.sqrt(n) if n > 1 else np.zeros_like(mean)
    ci95 = sem * stats.t.ppf(0.975, df=max(n - 1, 1))
    return steps, mean, ci95, values


def auc_per_seed(curves: dict) -> dict:
    return {seed: float(np.trapezoid(v, s)) for seed, (s, v) in curves.items()}


def final_perf_per_seed(curves: dict, last_n: int = 3) -> dict:
    return {seed: float(np.mean(v[-last_n:])) for seed, (s, v) in curves.items()}


def compare_to_baseline(treatment: dict, baseline: dict):
    """treatment/baseline: seed -> scalar. Returns dict with means and test stats."""
    t_vals = np.array(list(treatment.values()))
    b_vals = np.array(list(baseline.values()))
    welch = stats.ttest_ind(t_vals, b_vals, equal_var=False)
    mwu = stats.mannwhitneyu(t_vals, b_vals, alternative="two-sided")
    return {
        "treatment_mean": float(t_vals.mean()),
        "treatment_std": float(t_vals.std(ddof=1)),
        "baseline_mean": float(b_vals.mean()),
        "baseline_std": float(b_vals.std(ddof=1)),
        "welch_t": float(welch.statistic),
        "welch_p": float(welch.pvalue),
        "mannwhitney_u": float(mwu.statistic),
        "mannwhitney_p": float(mwu.pvalue),
        "n_treatment": len(t_vals),
        "n_baseline": len(b_vals),
    }


def build_main_comparison_table(envs, methods, treatment="beder"):
    os.makedirs(SUMMARY_ROOT, exist_ok=True)
    rows = []
    stats_out = {}
    for env_id in envs:
        curves_by_method = {m: load_eval_curves("main", env_id, m) for m in methods}
        auc_by_method = {m: auc_per_seed(c) for m, c in curves_by_method.items()}
        final_by_method = {m: final_perf_per_seed(c) for m, c in curves_by_method.items()}

        for m in methods:
            auc_vals = np.array(list(auc_by_method[m].values()))
            final_vals = np.array(list(final_by_method[m].values()))
            rows.append(
                {
                    "env": env_id,
                    "method": m,
                    "n_seeds": len(auc_vals),
                    "auc_mean": auc_vals.mean(),
                    "auc_std": auc_vals.std(ddof=1),
                    "final_mean": final_vals.mean(),
                    "final_std": final_vals.std(ddof=1),
                }
            )

        env_stats = {}
        for m in methods:
            if m == treatment:
                continue
            env_stats[m] = {
                "auc": compare_to_baseline(auc_by_method[treatment], auc_by_method[m]),
                "final": compare_to_baseline(final_by_method[treatment], final_by_method[m]),
            }
        stats_out[env_id] = env_stats

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(SUMMARY_ROOT, "main_comparison.csv"), index=False)
    with open(os.path.join(SUMMARY_ROOT, "main_comparison_stats.json"), "w") as f:
        json.dump(stats_out, f, indent=2)
    return df, stats_out


def build_ablation_table(methods, baseline="beder"):
    os.makedirs(SUMMARY_ROOT, exist_ok=True)
    env_id = "MountainCar-v0"
    rows = []
    stats_out = {}
    curves_by_method = {m: load_eval_curves("ablation" if m != baseline else "main", env_id, m) for m in methods}
    auc_by_method = {m: auc_per_seed(c) for m, c in curves_by_method.items()}
    final_by_method = {m: final_perf_per_seed(c) for m, c in curves_by_method.items()}

    for m in methods:
        auc_vals = np.array(list(auc_by_method[m].values()))
        final_vals = np.array(list(final_by_method[m].values()))
        rows.append(
            {
                "method": m,
                "n_seeds": len(auc_vals),
                "auc_mean": auc_vals.mean(),
                "auc_std": auc_vals.std(ddof=1),
                "final_mean": final_vals.mean(),
                "final_std": final_vals.std(ddof=1),
            }
        )
        if m != baseline:
            stats_out[m] = {
                "auc": compare_to_baseline(auc_by_method[baseline], auc_by_method[m]),
                "final": compare_to_baseline(final_by_method[baseline], final_by_method[m]),
            }

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(SUMMARY_ROOT, "ablation_summary.csv"), index=False)
    with open(os.path.join(SUMMARY_ROOT, "ablation_stats.json"), "w") as f:
        json.dump(stats_out, f, indent=2)
    return df, stats_out
