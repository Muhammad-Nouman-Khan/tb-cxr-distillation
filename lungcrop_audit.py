"""
Control for lungcrop_experiment.py: did the lung crop actually remove the shortcut?

Runs the same probes as tbx11k_shortcut_audit.py on Shenzhen+Montgomery, before
and after lung cropping. If the shortcut survives cropping, then any AUC change
in the retraining experiment is uninterpretable, so this must be checked FIRST.

Expectation if the crop works: border-only collapses toward 0.5 (the border is
now masked lung edge), and the 8x8 thumbnail drops substantially.

Out: results_lungcrop_audit.csv
"""
import glob, os, re
import numpy as np, pandas as pd
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score

CROP_DIR = "data/cropped"

def rows():
    out = []
    for root, source in [("data/ChinaSet_AllFiles", "shenzhen"),
                         ("data/MontgomerySet", "montgomery")]:
        for p in sorted(glob.glob(os.path.join(root, "CXR_png", "*.png"))):
            m = re.search(r"_(\d)\.png$", os.path.basename(p))
            crop = f"{CROP_DIR}/{source}/{os.path.basename(p)}"
            if m and os.path.exists(crop):
                out.append((p, crop, int(m.group(1)), source))
    return out

def thumb(paths, size):
    X = []
    for p in paths:
        with Image.open(p) as im:
            a = np.asarray(im.convert("L").resize((size, size)), dtype=np.float32) / 255.0
        X.append(a.ravel())
    return np.array(X)

def border(paths, frac=0.08):
    X = []
    for p in paths:
        with Image.open(p) as im:
            a = np.asarray(im.convert("L"), dtype=np.float32)
        h, w = a.shape; b = max(1, int(min(h, w) * frac))
        ring = np.concatenate([a[:b, :].ravel(), a[-b:, :].ravel(),
                               a[b:-b, :b].ravel(), a[b:-b, -b:].ravel()])
        hist, _ = np.histogram(ring, bins=24, range=(0, 255), density=True)
        X.append(np.concatenate([[ring.mean(), ring.std(),
                                  (ring < 5).mean(), (ring > 250).mean()], hist]))
    return np.array(X)

if __name__ == "__main__":
    data = rows()
    full = [r[0] for r in data]; crop = [r[1] for r in data]
    y = np.array([r[2] for r in data]); src = np.array([r[3] for r in data])
    print(f"n={len(y)}  TB={y.sum()}  normal={len(y)-y.sum()}", flush=True)

    cv = StratifiedKFold(5, shuffle=True, random_state=0)
    out = []
    for probe, fn in [("8x8 thumbnail", lambda ps: thumb(ps, 8)),
                      ("outer 8% border only", border)]:
        for cond, paths in [("full", full), ("cropped", crop)]:
            X = fn(paths)
            for subset, mask in [("Shenzhen+Montgomery", np.ones(len(y), bool)),
                                 ("Shenzhen only", src == "shenzhen"),
                                 ("Montgomery only", src == "montgomery")]:
                pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000))
                pr = cross_val_predict(pipe, X[mask], y[mask], cv=cv, method="predict_proba")[:, 1]
                auc = roc_auc_score(y[mask], pr)
                print(f"{probe:22s} {cond:8s} {subset:22s} n={mask.sum():4d}  CV AUC {auc:.4f}", flush=True)
                out.append({"probe": probe, "condition": cond, "subset": subset,
                            "n": int(mask.sum()), "cv_auc": round(auc, 4)})
    pd.DataFrame(out).to_csv("results_lungcrop_audit.csv", index=False)
    print("\nwrote results_lungcrop_audit.csv", flush=True)
