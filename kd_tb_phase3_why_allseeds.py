"""
Phase 3 "WHY" analysis — ALL-SEED version (seeds 42, 0, 7).

The original kd_tb_phase3_why.ipynb ran on seed 42 only (the one seed Phase 3 saved
checkpoints for). The T/alpha ablation run has since saved teacher + plain + kd
checkpoints for seeds 0 and 7 as well, so the same analysis now runs across 3 seeds
with NO retraining -- it only does forward passes on saved weights.

This matters: the ablation showed that single-seed readings can be badly misleading
(seed-42's "EfficientNet 0/16" inverted on seed 0, because the no-KD baseline itself
swings by up to 0.064 AUC between seeds). The CKA/fidelity claims rest on that same
single seed, so they need the same 3-seed treatment before going in the paper.

Metric definitions (linear_cka, agreement/correlation, threshold shift) are copied
VERBATIM from the notebook. The only change is a loop over seeds + mean/std aggregation.

Outputs (per-seed + aggregated):
    results_phase3_why_cka_allseeds.csv        /  ..._cka_summary.csv
    results_phase3_why_fidelity_allseeds.csv   /  ..._fidelity_summary.csv
    results_phase3_why_threshold_allseeds.csv  /  ..._threshold_summary.csv

Usage:  python kd_tb_phase3_why_allseeds.py
"""

import os, glob, re
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchvision
import timm
import cv2
from torchvision import transforms
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, roc_curve, recall_score

DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
IMG_SIZE = 224
SHENZHEN_DIR, MONTGOMERY_DIR = "data/ChinaSet_AllFiles", "data/MontgomerySet"
CKPT = "checkpoints_p3"
SEEDS = [42, 0, 7]
TEACHER = "deit_tiny"
PANEL = ["mobilenetv3_small", "shufflenet_v2_x1_0", "efficientnet_lite0", "ghostnet_100"]

# ---------------------------------------------------------------- data (verbatim)
def label_from_filename(p):
    m = re.search(r"_(\d)\.png$", os.path.basename(p))
    return int(m.group(1)) if m else None

rec = []
for d, s in [(SHENZHEN_DIR, "shenzhen"), (MONTGOMERY_DIR, "montgomery")]:
    if os.path.isdir(d):
        rec += [dict(image_path=p, label=label_from_filename(p), source=s)
                for p in sorted(glob.glob(os.path.join(d, "CXR_png", "*.png")))]
df = pd.DataFrame(rec)

def clahe(pil):
    img = np.array(pil.convert("L"))
    img = cv2.createCLAHE(2.0, (8, 8)).apply(img)
    img = cv2.GaussianBlur(img, (5, 5), 0)
    return Image.fromarray(cv2.cvtColor(img, cv2.COLOR_GRAY2RGB))

eval_tf = transforms.Compose([transforms.Lambda(clahe),
                              transforms.Resize((IMG_SIZE, IMG_SIZE)),
                              transforms.ToTensor()])

def test_set_for(seed):
    """Rebuild that seed's untouched test split -- identical to Phase 3 / the ablation."""
    strat = df["source"] + "_" + df["label"].astype(str)
    tr, tmp = train_test_split(df, test_size=0.30, stratify=strat, random_state=seed)
    st2 = tmp["source"] + "_" + tmp["label"].astype(str)
    va, te = train_test_split(tmp, test_size=0.50, stratify=st2, random_state=seed)
    X = torch.stack([eval_tf(Image.open(r.image_path).convert("RGB"))
                     for r in te.itertuples()]).to(DEVICE)
    y = np.array([int(r.label) for r in te.itertuples()])
    return X, y

# ---------------------------------------------------------------- models (verbatim)
def build_backbone(name):
    if name == "mobilenetv3_small":
        m = torchvision.models.mobilenet_v3_small(weights=None)
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, 1)
        return m, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
    if name == "shufflenet_v2_x1_0":
        m = torchvision.models.shufflenet_v2_x1_0(weights=None)
        m.fc = nn.Linear(m.fc.in_features, 1)
        return m, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
    tm = {"efficientnet_lite0": "tf_efficientnet_lite0", "ghostnet_100": "ghostnet_100",
          "deit_tiny": "deit_tiny_patch16_224"}
    m = timm.create_model(tm[name], pretrained=False, num_classes=1)
    cfg = timm.data.resolve_model_data_config(m)
    return m, list(cfg["mean"]), list(cfg["std"])

class NormalizedModel(nn.Module):
    def __init__(self, bb, mean, std):
        super().__init__(); self.backbone = bb
        self.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1))
        self.register_buffer("std",  torch.tensor(std).view(1, 3, 1, 1))
    def forward(self, x):
        o = self.backbone((x - self.mean) / self.std)
        return o.squeeze(1) if o.ndim > 1 else o

def load_ckpt(name, tag):
    bb, mean, std = build_backbone(name)
    m = NormalizedModel(bb, mean, std).to(DEVICE)
    m.load_state_dict(torch.load(f"{CKPT}/{tag}.pt", map_location=DEVICE))
    m.eval(); return m

def last_linear(m):
    return [mod for mod in m.modules() if isinstance(mod, nn.Linear)][-1]

def run(model, X):
    store = {}
    h = last_linear(model).register_forward_pre_hook(
        lambda mod, inp: store.__setitem__("f", inp[0].detach().cpu().numpy()))
    with torch.no_grad():
        p = torch.sigmoid(model(X)).cpu().numpy()
    h.remove()
    return p, store["f"]

# ---------------------------------------------------------------- metrics (verbatim)
def linear_cka(A, B):
    A = A - A.mean(0, keepdims=True); B = B - B.mean(0, keepdims=True)
    hsic = (A.T @ B) ** 2
    return float(hsic.sum() / (np.sqrt(((A.T @ A) ** 2).sum()) * np.sqrt(((B.T @ B) ** 2).sum())))

def op(p, y):
    fpr, tpr, thr = roc_curve(y, p); J = tpr - fpr; t = float(thr[np.argmax(J)])
    return dict(recall_05=recall_score(y, p >= 0.5), thr_opt=t,
                recall_opt=recall_score(y, p >= t),
                meanp_pos=float(p[y == 1].mean()), meanp_neg=float(p[y == 0].mean()))

# ---------------------------------------------------------------- per-seed analysis
cka_rows, fid_rows, thr_rows, auc_rows = [], [], [], []

for seed in SEEDS:
    print(f"\n================  SEED {seed}  ================")
    X, y = test_set_for(seed)
    print(f"  test tensor {tuple(X.shape)} | pos {int(y.sum())} neg {int((1-y).sum())}")

    PROB, FEAT = {}, {}
    tags = [f"teacher_s{seed}"] + [f"{n}_{c}_s{seed}" for n in PANEL for c in ("plain", "kd")]
    for tag in tags:
        arch = TEACHER if tag.startswith("teacher") else next(n for n in PANEL if tag.startswith(n))
        p, f = run(load_ckpt(arch, tag), X)
        PROB[tag], FEAT[tag] = p, f
        auc_rows.append(dict(seed=seed, tag=tag, auc=round(float(roc_auc_score(y, p)), 4),
                             feat_dim=f.shape[1]))
    print("  loaded %d checkpoints | teacher AUC=%.3f" % (len(tags), roc_auc_score(y, PROB[f"teacher_s{seed}"])))

    ft = FEAT[f"teacher_s{seed}"]
    pt = PROB[f"teacher_s{seed}"]
    pred_t = (pt >= 0.5).astype(int)

    for n in PANEL:
        fp, fk = FEAT[f"{n}_plain_s{seed}"], FEAT[f"{n}_kd_s{seed}"]
        c_nokd, c_kd = linear_cka(ft, fp), linear_cka(ft, fk)
        cka_rows.append(dict(seed=seed, model=n,
                             cka_teacher_no_kd=round(c_nokd, 3),
                             cka_teacher_kd=round(c_kd, 3),
                             d_cka_teacher=round(c_kd - c_nokd, 3),
                             cka_plain_vs_kd=round(linear_cka(fp, fk), 3)))

        d = dict(seed=seed, model=n)
        for c in ("no_kd", "kd"):
            p = PROB[f"{n}_{'plain' if c == 'no_kd' else 'kd'}_s{seed}"]
            d[f"agree_{c}"] = round(float(np.mean((p >= 0.5).astype(int) == pred_t)), 3)
            d[f"corr_{c}"] = round(float(np.corrcoef(p, pt)[0, 1]), 3)
        d["d_agree"] = round(d["agree_kd"] - d["agree_no_kd"], 3)
        d["d_corr"] = round(d["corr_kd"] - d["corr_no_kd"], 3)
        fid_rows.append(d)

        a, b = op(PROB[f"{n}_plain_s{seed}"], y), op(PROB[f"{n}_kd_s{seed}"], y)
        thr_rows.append(dict(seed=seed, model=n,
                             recall05_no_kd=round(a["recall_05"], 3), recall05_kd=round(b["recall_05"], 3),
                             thr_opt_no_kd=round(a["thr_opt"], 2), thr_opt_kd=round(b["thr_opt"], 2),
                             recallopt_no_kd=round(a["recall_opt"], 3), recallopt_kd=round(b["recall_opt"], 3),
                             meanp_pos_no_kd=round(a["meanp_pos"], 3), meanp_pos_kd=round(b["meanp_pos"], 3)))

cka = pd.DataFrame(cka_rows); fid = pd.DataFrame(fid_rows); thr = pd.DataFrame(thr_rows)
pd.DataFrame(auc_rows).to_csv("results_phase3_why_auc_check_allseeds.csv", index=False)
cka.to_csv("results_phase3_why_cka_allseeds.csv", index=False)
fid.to_csv("results_phase3_why_fidelity_allseeds.csv", index=False)
thr.to_csv("results_phase3_why_threshold_allseeds.csv", index=False)

# ---------------------------------------------------------------- aggregate (mean +/- std over seeds)
def summarize(frame, cols, out):
    g = frame.groupby("model")[cols].agg(["mean", "std"]).round(3)
    g.columns = [f"{c}_{s}" for c, s in g.columns]
    g = g.reset_index()
    g.to_csv(out, index=False)
    return g

print("\n" + "=" * 78)
print("CKA — mean +/- std across seeds 42/0/7")
print("=" * 78)
cs = summarize(cka, ["cka_teacher_no_kd", "cka_teacher_kd", "d_cka_teacher", "cka_plain_vs_kd"],
               "results_phase3_why_cka_summary.csv")
for _, r in cs.iterrows():
    print("  %-22s no_kd=%.3f+/-%.3f  kd=%.3f+/-%.3f  delta=%+.3f+/-%.3f" % (
        r["model"], r["cka_teacher_no_kd_mean"], r["cka_teacher_no_kd_std"],
        r["cka_teacher_kd_mean"], r["cka_teacher_kd_std"],
        r["d_cka_teacher_mean"], r["d_cka_teacher_std"]))
print("\n  per-seed d_cka_teacher (sign consistency check):")
print(cka.pivot(index="model", columns="seed", values="d_cka_teacher").to_string())

print("\n" + "=" * 78)
print("FIDELITY (student-teacher agreement) — mean +/- std")
print("=" * 78)
fs = summarize(fid, ["agree_no_kd", "agree_kd", "d_agree", "corr_no_kd", "corr_kd", "d_corr"],
               "results_phase3_why_fidelity_summary.csv")
for _, r in fs.iterrows():
    print("  %-22s d_agree=%+.3f+/-%.3f  d_corr=%+.3f+/-%.3f" % (
        r["model"], r["d_agree_mean"], r["d_agree_std"], r["d_corr_mean"], r["d_corr_std"]))
print("\n  per-seed d_agree:")
print(fid.pivot(index="model", columns="seed", values="d_agree").to_string())

print("\n" + "=" * 78)
print("THRESHOLD SHIFT — mean +/- std")
print("=" * 78)
ts = summarize(thr, ["recall05_no_kd", "recall05_kd", "recallopt_no_kd", "recallopt_kd",
                     "meanp_pos_no_kd", "meanp_pos_kd"],
               "results_phase3_why_threshold_summary.csv")
for _, r in ts.iterrows():
    print("  %-22s recall@.5 %.3f->%.3f | recall@opt %.3f->%.3f | meanP(pos) %.3f->%.3f" % (
        r["model"], r["recall05_no_kd_mean"], r["recall05_kd_mean"],
        r["recallopt_no_kd_mean"], r["recallopt_kd_mean"],
        r["meanp_pos_no_kd_mean"], r["meanp_pos_kd_mean"]))

print("\nWrote: *_allseeds.csv (per seed) and *_summary.csv (mean/std).")
