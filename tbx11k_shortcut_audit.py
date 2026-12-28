"""
TBX11K shortcut audit — is the TBX11K class signal anatomical, or acquisition?

Motivation: DeiT-Tiny reaches val AUC 0.9959 on tb-vs-sick, the task we adopted
TBX11K for precisely because it was meant to be hard. This script tests whether
that signal survives when pathology is destroyed or removed.

Three probes, each fit on the official train list and scored on the official val list:
  1. degraded    - 8x8 / 16x16 thumbnails and global intensity stats (no lesion is
                   resolvable at 8x8; a chest X-ray is 64 numbers)
  2. z-normalised- per-image standardisation, to rule out a simple brightness offset
  3. border-only - outer 8% ring, all anatomy masked out; a chest X-ray border
                   carries no clinical information whatsoever

The control comparison (sick vs health, no TB involved) is the key row: if a
non-TB comparison also separates trivially, the shortcut is in the class
structure itself, not in TB pathology.

Run:  ./venv/bin/python tbx11k_shortcut_audit.py
Out:  results_tbx11k_shortcut_audit.csv
"""
import numpy as np, pandas as pd
from PIL import Image
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score

ROOT = Path("data/TBX11K")
OUT  = "results_tbx11k_shortcut_audit.csv"
PAIRS = [("tb", {"sick"},   "tb_vs_sick"),
         ("tb", {"health"}, "tb_vs_health"),
         ("sick", {"health"}, "sick_vs_health (CONTROL, no TB)")]

def rows(split, pos, negs):
    out = []
    for ln in open(ROOT / f"lists/TBX11K_{split}.txt"):
        rel = ln.strip()
        if not rel:
            continue
        c = rel.split("/")[0]
        if c == pos:
            out.append((ROOT / "imgs" / rel, 1))
        elif c in negs:
            out.append((ROOT / "imgs" / rel, 0))
    return [p for p, _ in out], np.array([y for _, y in out])

def thumb(paths, size, znorm=False):
    X = []
    for p in paths:
        with Image.open(p) as im:
            a = np.asarray(im.convert("L").resize((size, size)), dtype=np.float32)
        a = (a - a.mean()) / (a.std() + 1e-6) if znorm else a / 255.0
        X.append(a.ravel())
    return np.array(X)

def stats(paths):
    X = []
    for p in paths:
        with Image.open(p) as im:
            a = np.asarray(im.convert("L"), dtype=np.float32)
        h, _ = np.histogram(a, bins=16, range=(0, 255), density=True)
        X.append(np.concatenate([[a.mean(), a.std()], h]))
    return np.array(X)

def border(paths, frac=0.08):
    X = []
    for p in paths:
        with Image.open(p) as im:
            a = np.asarray(im.convert("L"), dtype=np.float32)
        h, w = a.shape; b = int(h * frac)
        ring = np.concatenate([a[:b, :].ravel(), a[-b:, :].ravel(),
                               a[b:-b, :b].ravel(), a[b:-b, -b:].ravel()])
        hist, _ = np.histogram(ring, bins=24, range=(0, 255), density=True)
        X.append(np.concatenate([[ring.mean(), ring.std(),
                                  (ring < 5).mean(), (ring > 250).mean()], hist]))
    return np.array(X)

PROBES = {
    "global stats only (no spatial info)": lambda p: stats(p),
    "8x8 thumbnail":                       lambda p: thumb(p, 8),
    "16x16 thumbnail":                     lambda p: thumb(p, 16),
    "8x8 thumbnail, z-normalised":         lambda p: thumb(p, 8, znorm=True),
    "outer 8% border only (no anatomy)":   lambda p: border(p),
}

if __name__ == "__main__":
    out = []
    for probe, fn in PROBES.items():
        for pos, negs, tag in PAIRS:
            ptr, ytr = rows("train", pos, negs)
            pva, yva = rows("val", pos, negs)
            clf = make_pipeline(StandardScaler(),
                                LogisticRegression(max_iter=3000)).fit(fn(ptr), ytr)
            auc = roc_auc_score(yva, clf.predict_proba(fn(pva))[:, 1])
            print(f"{probe:38s} {tag:32s} val AUC {auc:.4f}", flush=True)
            out.append({"probe": probe, "comparison": tag, "n_val": len(yva),
                        "val_auc": round(auc, 4)})
    pd.DataFrame(out).to_csv(OUT, index=False)
    print(f"\nwrote {OUT}")
