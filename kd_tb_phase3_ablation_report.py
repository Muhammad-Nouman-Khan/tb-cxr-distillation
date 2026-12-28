"""
Phase 3 — T/alpha ablation report: figures + consolidated Excel workbook.

Builds the paper-facing deliverable from the completed 192-cell grid (3 seeds) plus the
3-seed why/Grad-CAM analyses.

IMPORTANT METHODOLOGICAL NOTE, baked into every table/figure here:
Raw KD AUC is NOT compared against a pooled baseline. Each cell is compared against the
no-KD baseline FROM ITS OWN SEED, and those paired differences are then averaged across
seeds. This matters because the no-KD baseline itself swings by up to 0.064 AUC between
seeds -- larger than the KD effects (~0.005-0.02). Counting "cells that beat baseline"
on a single seed is therefore dominated by which baseline was drawn, and produced
contradictory answers across seeds (e.g. EfficientNet 0/16 on seed 42 but 14/16 on seed 0).
The paired-delta-averaged-over-seeds view is the defensible one.

Outputs:
    fig_ablation_delta_auc.png    -- 2x2 T x alpha heatmaps of mean delta AUC vs own-seed baseline
    fig_ablation_delta_ece.png    -- same for calibration (ECE); negative = better calibrated
    fig_ablation_sensitivity.png  -- per-seed AUC spread across the grid (the robust finding)
    results_phase3_ablation_report.xlsx -- multi-sheet workbook of every table

Usage:  python kd_tb_phase3_ablation_report.py
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

SEEDS = [42, 0, 7]
PANEL = ["ghostnet_100", "mobilenetv3_small", "shufflenet_v2_x1_0", "efficientnet_lite0"]
NICE = {"ghostnet_100": "GhostNet-100", "mobilenetv3_small": "MobileNetV3-Small",
        "shufflenet_v2_x1_0": "ShuffleNetV2-x1.0", "efficientnet_lite0": "EfficientNet-Lite0"}
GRID_T = [2.0, 4.0, 6.0, 8.0]
GRID_A = [0.3, 0.5, 0.7, 0.9]

abl = pd.read_csv("results_phase3_ablation.csv")
per = pd.read_csv("results_phase3_per_seed.csv")

# no-KD baseline per (model, seed) -- the correct reference for each cell
nk = per[(per.condition == "no_kd") & (per.seed.isin(SEEDS))].set_index(["model", "seed"])
teach = per[(per.condition == "teacher") & (per.seed.isin(SEEDS))].set_index("seed")

# ------------------------------------------------------------------ paired deltas
rows = []
for _, r in abl.iterrows():
    b = nk.loc[(r["model"], r["seed"])]
    rows.append(dict(seed=r["seed"], model=r["model"], T=r["T"], alpha=r["alpha"],
                     auc=r["auc"], ece=r["ece"], recall=r["recall"], f1=r["f1"],
                     d_auc=r["auc"] - b["auc"], d_ece=r["ece"] - b["ece"],
                     d_recall=r["recall"] - b["recall"], d_f1=r["f1"] - b["f1"]))
D = pd.DataFrame(rows)

def cell_mean(model, col):
    return D[D.model == model].groupby(["T", "alpha"])[col].mean().unstack().reindex(
        index=GRID_T, columns=GRID_A)

def cell_signconsistent(model, col):
    """count of the 3 seeds agreeing in sign, per cell"""
    g = D[D.model == model].groupby(["T", "alpha"])[col]
    return g.apply(lambda x: int((x > 0).all()) - int((x < 0).all())).unstack().reindex(
        index=GRID_T, columns=GRID_A)

# ------------------------------------------------------------------ FIGURE 1+2: delta heatmaps
def heatmap_fig(col, fname, title, cbar_label, invert_good=False):
    vals = np.concatenate([cell_mean(m, col).values.ravel() for m in PANEL])
    lim = np.nanmax(np.abs(vals))
    # green = good. For AUC/recall higher is better; for ECE lower is better.
    cmap = "RdYlGn_r" if invert_good else "RdYlGn"
    fig, axes = plt.subplots(2, 2, figsize=(11, 9.6))
    fig.subplots_adjust(hspace=0.42, wspace=0.18, top=0.88, bottom=0.10)
    for k, (ax, m) in enumerate(zip(axes.ravel(), PANEL)):
        M = cell_mean(m, col)
        S = cell_signconsistent(m, col)
        im = ax.imshow(M.values, cmap=cmap, norm=TwoSlopeNorm(vcenter=0, vmin=-lim, vmax=lim))
        for i in range(len(GRID_T)):
            for j in range(len(GRID_A)):
                v = M.values[i, j]
                # mark cells where all 3 seeds agree on the sign
                star = "*" if S.values[i, j] != 0 else ""
                ax.text(j, i, f"{v:+.3f}{star}", ha="center", va="center", fontsize=9,
                        fontweight="bold" if star else "normal")
        ax.set_xticks(range(len(GRID_A))); ax.set_xticklabels([f"{a:g}" for a in GRID_A])
        ax.set_yticks(range(len(GRID_T))); ax.set_yticklabels([f"{t:g}" for t in GRID_T])
        # x-label only on the bottom row, else it collides with the next row's title
        if k >= 2:
            ax.set_xlabel(r"$\alpha$  (soft-loss weight)")
        ax.set_ylabel("T  (temperature)")
        npos = int((M.values > 0).sum())
        ax.set_title(f"{NICE[m]}\nmean $\\Delta$={np.nanmean(M.values):+.4f}   "
                     f"cells>0: {npos}/16", fontsize=10)
    fig.suptitle(title, fontsize=13, fontweight="bold")
    fig.text(0.5, 0.028, "* = all 3 seeds agree on the sign.  "
             "Each cell = KD minus the no-KD baseline of its OWN seed, averaged over seeds 42/0/7.",
             ha="center", fontsize=8.5, style="italic")
    cb = fig.colorbar(im, ax=axes, fraction=0.035, pad=0.035)
    cb.set_label(cbar_label)
    fig.savefig(fname, dpi=160)
    plt.close(fig)
    print("wrote", fname)

heatmap_fig("d_auc", "fig_ablation_delta_auc.png",
            "Effect of knowledge distillation on AUC across the T-$\\alpha$ grid",
            "$\\Delta$ AUC vs no-KD baseline")
heatmap_fig("d_ece", "fig_ablation_delta_ece.png",
            "Effect of knowledge distillation on calibration (ECE) across the T-$\\alpha$ grid",
            "$\\Delta$ ECE vs no-KD baseline  (negative = better calibrated)", invert_good=True)

# ------------------------------------------------------------------ FIGURE 3: sensitivity
spread = (abl.groupby(["model", "seed"]).auc.agg(lambda x: x.max() - x.min())
          .unstack().reindex(PANEL))
fig, ax = plt.subplots(figsize=(8, 4.6))
x = np.arange(len(PANEL)); w = 0.25
for k, s in enumerate(SEEDS):
    ax.bar(x + (k - 1) * w, spread[s].values, w, label=f"seed {s}")
ax.set_xticks(x); ax.set_xticklabels([NICE[m] for m in PANEL], fontsize=9)
ax.set_ylabel("AUC spread across the 16 (T, $\\alpha$) settings")
ax.set_title("Hyperparameter sensitivity: the student KD harms is far more volatile",
             fontsize=11, fontweight="bold")
ax.legend(frameon=False)
ax.spines[["top", "right"]].set_visible(False)
for k, m in enumerate(PANEL):
    ax.text(k, spread.loc[m].max() + 0.004, f"mean {spread.loc[m].mean():.3f}",
            ha="center", fontsize=8.5, style="italic")
fig.tight_layout(); fig.savefig("fig_ablation_sensitivity.png", dpi=160)
plt.close(fig); print("wrote fig_ablation_sensitivity.png")

# ------------------------------------------------------------------ TABLES
t1 = []
for m in PANEL:
    d = D[D.model == m]
    md = d.groupby(["T", "alpha"]).d_auc.mean()
    best = md.idxmax()
    base = np.mean([nk.loc[(m, s), "auc"] for s in SEEDS])
    t1.append(dict(Model=NICE[m],
                   **{"no-KD AUC (mean of 3 seeds)": round(base, 4),
                      "Best cell": f"T={best[0]:g}, a={best[1]:g}",
                      "Best cell mean dAUC": round(md.max(), 4),
                      "Cells with mean dAUC>0": f"{int((md>0).sum())}/16",
                      "Grid mean dAUC": round(md.mean(), 4),
                      "AUC spread (mean over seeds)": round(spread.loc[m].mean(), 4)}))
T1 = pd.DataFrame(t1)

t2 = []
for m in PANEL:
    d = D[D.model == m]
    row = dict(Model=NICE[m])
    for s in SEEDS:
        ds = d[d.seed == s]
        row[f"seed {s}: cells>0"] = f"{int((ds.d_auc>0).sum())}/16"
        row[f"seed {s}: no-KD AUC"] = round(nk.loc[(m, s), "auc"], 3)
    t2.append(row)
T2 = pd.DataFrame(t2)

T3 = D.groupby(["model", "T", "alpha"])[["d_auc", "d_ece", "d_recall", "d_f1"]].mean().round(4).reset_index()
T3["model"] = T3["model"].map(NICE)

# why / gradcam tables (3-seed)
def safe(fn):
    try: return pd.read_csv(fn)
    except Exception: return pd.DataFrame()

W_cka = safe("results_phase3_why_cka_allseeds.csv")
W_fid = safe("results_phase3_why_fidelity_allseeds.csv")
W_thr = safe("results_phase3_why_threshold_allseeds.csv")
G_con = safe("results_phase3_gradcam_consistency_allseeds.csv")
G_lng = safe("results_phase3_gradcam_lung_allseeds.csv")

def agg(frame, cols):
    if frame.empty: return frame
    g = frame.groupby("model")[cols].agg(["mean", "std"]).round(3)
    g.columns = [f"{a}_{b}" for a, b in g.columns]
    return g.reset_index()

# ------------------------------------------------------------------ EXCEL
with pd.ExcelWriter("results_phase3_ablation_report.xlsx", engine="openpyxl") as xw:
    readme = pd.DataFrame({"Phase 3 — T/alpha ablation report": [
        "Grid: T in {2,4,6,8} x alpha in {0.3,0.5,0.7,0.9}, 4 students, seeds 42/0/7 = 192 KD trainings.",
        "Teacher: DeiT-Tiny. Students trained 25 epochs, identical recipe to the main Phase 3 runs.",
        "",
        "HOW TO READ THESE TABLES:",
        "Every 'delta' is KD minus the no-KD baseline OF THE SAME SEED, then averaged over the 3 seeds.",
        "This is deliberate. The no-KD baseline itself varies by up to 0.064 AUC across seeds, which is",
        "LARGER than the KD effects themselves (~0.005-0.02). Counting 'cells beating baseline' within a",
        "single seed therefore mostly measures which baseline was drawn, and gives contradictory answers",
        "(EfficientNet-Lite0: 0/16 on seed 42 but 14/16 on seed 0). Only the paired, seed-averaged view",
        "is reliable, and claims should be made about grid-wide averages, not individual (T, alpha) cells.",
        "",
        "SHEETS:",
        "summary            - headline per-student result",
        "per_seed_counts    - shows the seed instability described above",
        "all_cells          - mean delta for every (model, T, alpha)",
        "cka_3seed          - representation similarity to teacher (the mechanistic finding)",
        "fidelity_3seed     - student-teacher prediction agreement",
        "threshold_3seed    - recall at 0.5 vs at the ROC-optimal threshold",
        "gradcam_3seed      - Grad-CAM vs teacher attention (DID NOT REPLICATE - see note)",
        "lung_focus_3seed   - lung-focus enrichment (1.0 = as if random)",
    ]})
    readme.to_excel(xw, sheet_name="README", index=False)
    T1.to_excel(xw, sheet_name="summary", index=False)
    T2.to_excel(xw, sheet_name="per_seed_counts", index=False)
    T3.to_excel(xw, sheet_name="all_cells", index=False)
    if not W_cka.empty:
        agg(W_cka, ["cka_teacher_no_kd", "cka_teacher_kd", "d_cka_teacher"]).to_excel(
            xw, sheet_name="cka_3seed", index=False)
        W_cka.pivot(index="model", columns="seed", values="d_cka_teacher").reset_index().to_excel(
            xw, sheet_name="cka_3seed", index=False, startrow=8)
    if not W_fid.empty:
        agg(W_fid, ["agree_no_kd", "agree_kd", "d_agree", "d_corr"]).to_excel(
            xw, sheet_name="fidelity_3seed", index=False)
    if not W_thr.empty:
        agg(W_thr, ["recall05_no_kd", "recall05_kd", "recallopt_no_kd", "recallopt_kd",
                    "meanp_pos_no_kd", "meanp_pos_kd"]).to_excel(
            xw, sheet_name="threshold_3seed", index=False)
    if not G_con.empty:
        gc = agg(G_con, ["teacher_sim_no_kd", "teacher_sim_kd", "d_sim"])
        gc["NOTE"] = "seed-42 was an outlier; std > mean -> claim NOT supportable"
        gc.to_excel(xw, sheet_name="gradcam_3seed", index=False)
    if not G_lng.empty:
        gl = G_lng.groupby(["model", "condition"])[["lung_focus_frac", "lung_enrichment"]].agg(
            ["mean", "std"]).round(3)
        gl.columns = [f"{a}_{b}" for a, b in gl.columns]   # flatten: to_excel can't write a MultiIndex header with index=False
        gl.reset_index().to_excel(xw, sheet_name="lung_focus_3seed", index=False)
print("wrote results_phase3_ablation_report.xlsx")

# ------------------------------------------------------------------ console
print("\n" + "=" * 92)
print("HEADLINE TABLE")
print("=" * 92)
print(T1.to_string(index=False))
print("\n" + "=" * 92)
print("SEED INSTABILITY (why per-seed counts must not be reported)")
print("=" * 92)
print(T2.to_string(index=False))
print("\nteacher AUC per seed: " + ", ".join(f"s{s}={teach.loc[s,'auc']:.3f}" for s in SEEDS))
