"""
Reproduce the uncertainty analysis of the paper from the stored result files.

    python uncertainty_analysis.py

Reads  results_phase3_per_seed.csv, results_phase3_ablation.csv,
       results_phase3_why_auc_check_allseeds.csv, results_baseline_retrain_s42.csv,
       results_phase3_why_cka_summary.csv
"""
from itertools import permutations

import numpy as np
import pandas as pd
from scipy import integrate, stats

STUDENTS = ["ghostnet_100", "shufflenet_v2_x1_0", "mobilenetv3_small", "efficientnet_lite0"]
GRID_SEEDS = [42, 0, 7]
N_TB, N_NORMAL = 59, 61                 # one 120-image subset
N_TRAIN, N_TEST = 560, 120


def hanley_mcneil_se(auc, n_pos, n_neg):
    q1, q2 = auc / (2 - auc), 2 * auc**2 / (1 + auc)
    return np.sqrt((auc * (1 - auc) + (n_pos - 1) * (q1 - auc**2) + (n_neg - 1) * (q2 - auc**2))
                   / (n_pos * n_neg))


def detectable(auc, n_pos, n_neg, r, alpha=0.05, power=0.80):
    se_diff = hanley_mcneil_se(auc, n_pos, n_neg) * np.sqrt(2 * (1 - r))
    return se_diff, (stats.norm.ppf(1 - alpha / 2) + stats.norm.ppf(power)) * se_diff


def images_needed(auc, r, target):
    n = 20
    while detectable(auc, n / 2, n / 2, r)[1] > target:
        n += 2
    return n


def prob_at_least(k, share, m=16):
    """P(at least k of m distilled means beat the shared baseline) with no true effect."""
    def f(z):
        p = stats.norm.sf(z * np.sqrt(1 + share) / np.sqrt(1 - share))
        return stats.binom.sf(k - 1, m, p) * stats.norm.pdf(z)
    return integrate.quad(f, -8, 8, limit=400, points=[0])[0]


def spearman_exact(a, b):
    rho = stats.spearmanr(a, b)[0]
    null = [stats.spearmanr(a, p)[0] for p in permutations(b)]
    return rho, np.mean(np.abs(null) >= abs(rho) - 1e-9)


def main():
    per_seed = pd.read_csv("results_phase3_per_seed.csv")
    grid = pd.read_csv("results_phase3_ablation.csv")
    check = pd.read_csv("results_phase3_why_auc_check_allseeds.csv").set_index("tag")["auc"]
    seed42 = pd.read_csv("results_baseline_retrain_s42.csv").set_index("model")["auc"]
    cka = pd.read_csv("results_phase3_why_cka_summary.csv").set_index("model")["cka_teacher_no_kd_mean"]
    auc = per_seed.set_index(["model", "condition", "seed"])["auc"].sort_index()

    print("Precision of a paired AUC comparison at AUC 0.94")
    print(f"  SE of one AUC on {N_TB + N_NORMAL} images: {hanley_mcneil_se(0.94, N_TB, N_NORMAL):.3f}")
    for r in (0.5, 0.8, 0.9):
        se, mdd = detectable(0.94, N_TB, N_NORMAL, r)
        print(f"  r={r}: SE of difference {se:.3f}, detectable {mdd:.3f}, "
              f"images for 0.010: {images_needed(0.94, r, 0.010)}, for 0.017: {images_needed(0.94, r, 0.017)}")

    print("\nEight-seed comparison: change in AUC with distillation")
    for m in STUDENTS:
        d = (auc[m, "kd"] - auc[m, "no_kd"]).to_numpy()
        n, mean, sd = len(d), d.mean(), d.std(ddof=1)
        t = stats.t.ppf(0.975, n - 1)
        p = stats.ttest_1samp(d, 0).pvalue
        h, hc = t * sd * np.sqrt(1 / n), t * sd * np.sqrt(1 / n + N_TEST / N_TRAIN)
        print(f"  {m:20s} {mean:+.3f}, P={p:.3f}, 95% CI {mean - h:+.3f} to {mean + h:+.3f}, "
              f"corrected for overlap {mean - hc:+.3f} to {mean + hc:+.3f}")

    print("\n16-setting grid with the original and the repeated baselines")
    change = {"original": [], "repeated": []}
    for m in STUDENTS:
        g = grid[grid.model == m]
        base = {"original": {s: auc[m, "no_kd", s] for s in GRID_SEEDS},
                "repeated": {42: seed42[m], 0: check[f"{m}_plain_s0"], 7: check[f"{m}_plain_s7"]}}
        for label, b in base.items():
            d = (g.auc - g.seed.map(b)).groupby([g["T"], g["alpha"]]).mean()
            change[label].append(d.mean())
            print(f"  {m:20s} {label}: mean change {d.mean():+.3f}, improved {(d > 0).sum()} of {len(d)}")

    print("\nProbability of consistent improvement with no true effect")
    for share in (0, 0.5, 0.9, 0.95):
        print(f"  variance share {share}: 16 of 16 {prob_at_least(16, share):.3f}, "
              f"15 or more {prob_at_least(15, share):.3f}")

    print("\nInitial CKA against change in AUC (four students)")
    for label, d in change.items():
        rho, p = spearman_exact(cka[STUDENTS].to_numpy(), d)
        print(f"  {label} baselines: Spearman {rho:.2f}, exact P={p:.2f}")


if __name__ == "__main__":
    main()
