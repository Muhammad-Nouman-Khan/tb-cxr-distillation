"""
Phase 3 — Priority-2 ablation: temperature (T) x soft-loss weight (alpha) grid.

Self-contained, resumable driver. The data pipeline, model builders, KD loss and
evaluation below are copied VERBATIM from kd_tb_phase3.ipynb (that notebook is frozen
now that its 8-seed results are on disk) so this run is directly comparable to Phase 3.
The ONLY additions here are: (a) fit() threads T/alpha into kd_loss, (b) a grid driver.

Grid:  T in {2,4,6,8}  x  alpha in {0.3,0.5,0.7,0.9}   (16 cells; center (4,0.5) == Phase-3 KD)
Panel: all 4 students, distilled from the same DeiT-Tiny teacher.
Seeds: 42, 0, 7  (seed 42 reuses the saved Phase-3 teacher checkpoint if present).

Each (seed, model, T, alpha) cell is written to results_phase3_ablation.csv the instant
it finishes, so an interruption costs at most the cell in progress. Re-running resumes.

Usage:
    python kd_tb_phase3_ablation.py --calibrate   # time ONE KD run end-to-end, then exit
    python kd_tb_phase3_ablation.py               # full grid, resumable
    caffeinate -i -s python kd_tb_phase3_ablation.py   # keep the Mac awake for the long run
"""

import os, glob, re, random, time, argparse
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import torchvision
from torchvision import transforms
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score)
import timm
import cv2

DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)

# ---------------------------------------------------------------- config (matches Phase 3)
SHENZHEN_DIR   = "data/ChinaSet_AllFiles"
MONTGOMERY_DIR = "data/MontgomerySet"
IMG_SIZE   = 224
BATCH_SIZE = 16
EPOCHS     = 25
LR         = 1e-4
USE_CLAHE  = True
TEACHER_NAME = "deit_tiny"
PANEL = ["mobilenetv3_small", "shufflenet_v2_x1_0", "efficientnet_lite0", "ghostnet_100"]

# ---------------------------------------------------------------- ablation grid
GRID_T     = [2.0, 4.0, 6.0, 8.0]
GRID_ALPHA = [0.3, 0.5, 0.7, 0.9]
ABL_SEEDS  = [42, 0, 7]
CSV        = "results_phase3_ablation.csv"

# --- checkpoint saving (so all-seed why/Grad-CAM are FREE post-hoc, no re-run) ---
# checkpoints_p3/ uses Phase-3 naming so the existing why & Grad-CAM notebooks work
# UNCHANGED on seeds 0 and 7: teacher_s{seed}.pt, {name}_plain_s{seed}.pt, {name}_kd_s{seed}.pt
# (the last from the default T=4,alpha=0.5 cell). Existing seed-42 files are never overwritten.
CKPT_DIR      = "checkpoints_p3"            # Phase-3-compatible: teacher, plain, default-cell kd
CKPT_DIR_ABL  = "checkpoints_p3_ablation"   # every (T,alpha) kd cell, for Grad-CAM on any cell later
SAVE_ALL_CELLS = True                       # False -> only save the default-cell kd (saves ~2GB disk)
DEFAULT_CELL   = (4.0, 0.5)                 # the Phase-3 KD operating point

# ================================================================ data (verbatim from Phase 3)
def label_from_filename(path):
    m = re.search(r"_(\d)\.png$", os.path.basename(path))
    return int(m.group(1)) if m else None

def build_records(root, source):
    rows = []
    for img_path in sorted(glob.glob(os.path.join(root, "CXR_png", "*.png"))):
        rows.append(dict(image_path=img_path, label=label_from_filename(img_path), source=source))
    return rows

records = []
if os.path.isdir(SHENZHEN_DIR):   records += build_records(SHENZHEN_DIR, "shenzhen")
if os.path.isdir(MONTGOMERY_DIR): records += build_records(MONTGOMERY_DIR, "montgomery")
df = pd.DataFrame(records)

def clahe_preprocess(pil_img):
    img = np.array(pil_img.convert("L"))
    img = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(img)
    img = cv2.GaussianBlur(img, (5, 5), 0)
    img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    return Image.fromarray(img)

_clahe_step = [transforms.Lambda(clahe_preprocess)] if USE_CLAHE else []
train_tf = transforms.Compose(_clahe_step + [
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomRotation(10),
    transforms.RandomHorizontalFlip(0.5),
    transforms.RandomAffine(degrees=0, translate=(0.04, 0.04)),
    transforms.ToTensor(),
])
eval_tf = transforms.Compose(_clahe_step + [
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
])

class TBDataset(Dataset):
    def __init__(self, frame, tf):
        self.frame = frame.reset_index(drop=True); self.tf = tf
    def __len__(self): return len(self.frame)
    def __getitem__(self, i):
        row = self.frame.iloc[i]
        x01 = self.tf(Image.open(row["image_path"]).convert("RGB"))
        return x01, torch.tensor(float(row["label"]))

def make_loader(frame, tf, shuffle):
    return DataLoader(TBDataset(frame, tf), batch_size=BATCH_SIZE,
                      shuffle=shuffle, num_workers=0, pin_memory=False)

def make_splits(seed):
    strat = df["source"] + "_" + df["label"].astype(str)
    tr, tmp = train_test_split(df, test_size=0.30, stratify=strat, random_state=seed)
    strat2 = tmp["source"] + "_" + tmp["label"].astype(str)
    va, te = train_test_split(tmp, test_size=0.50, stratify=strat2, random_state=seed)
    return dict(train_df=tr,
                train_loader=make_loader(tr, train_tf, True),
                val_loader=make_loader(va, eval_tf, False),
                test_loader=make_loader(te, eval_tf, False))

# ================================================================ models (verbatim from Phase 3)
def build_backbone(name):
    if name == "mobilenetv3_small":
        w = torchvision.models.MobileNet_V3_Small_Weights.IMAGENET1K_V1
        m = torchvision.models.mobilenet_v3_small(weights=w)
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, 1)
        t = w.transforms()
        return m, list(t.mean), list(t.std), t.crop_size[0], "torchvision"
    if name == "shufflenet_v2_x1_0":
        w = torchvision.models.ShuffleNet_V2_X1_0_Weights.IMAGENET1K_V1
        m = torchvision.models.shufflenet_v2_x1_0(weights=w)
        m.fc = nn.Linear(m.fc.in_features, 1)
        t = w.transforms()
        return m, list(t.mean), list(t.std), t.crop_size[0], "torchvision"
    timm_map = {
        "efficientnet_lite0": "tf_efficientnet_lite0",
        "ghostnet_100":       "ghostnet_100",
        "deit_tiny":          "deit_tiny_patch16_224",
    }
    real = timm_map[name]
    m = timm.create_model(real, pretrained=True, num_classes=1)
    try:
        cfg = timm.data.resolve_model_data_config(m)
        mean, std, size = list(cfg["mean"]), list(cfg["std"]), cfg["input_size"][-1]
    except Exception:
        pc = m.pretrained_cfg
        mean, std, size = list(pc["mean"]), list(pc["std"]), pc["input_size"][-1]
    return m, mean, std, size, "timm"

class NormalizedModel(nn.Module):
    def __init__(self, backbone, mean, std):
        super().__init__()
        self.backbone = backbone
        self.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1))
        self.register_buffer("std",  torch.tensor(std).view(1, 3, 1, 1))
    def forward(self, x01):
        x = (x01 - self.mean) / self.std
        out = self.backbone(x)
        return out.squeeze(1) if out.ndim > 1 else out

def make_model(name):
    bb, mean, std, size, src = build_backbone(name)
    assert size == IMG_SIZE, f"{name} expects {size}px but pipeline uses {IMG_SIZE}px."
    return NormalizedModel(bb, mean, std).to(DEVICE)

def count_params(m):
    return sum(p.numel() for p in m.parameters())

# ================================================================ loss + eval (verbatim) + fit (T/alpha threaded)
def kd_loss(student_logit, teacher_logit, target, T, alpha, pos_weight=None):
    s2 = torch.stack([torch.zeros_like(student_logit), student_logit], dim=1)
    t2 = torch.stack([torch.zeros_like(teacher_logit), teacher_logit], dim=1)
    soft = F.kl_div(F.log_softmax(s2 / T, 1), F.softmax(t2 / T, 1), reduction="batchmean") * (T * T)
    hard = F.binary_cross_entropy_with_logits(student_logit, target, pos_weight=pos_weight)
    return alpha * soft + (1 - alpha) * hard

def _ece(probs, ys, n_bins=10):
    probs = np.asarray(probs, float); ys = np.asarray(ys, int)
    conf = np.maximum(probs, 1 - probs)
    correct = ((probs >= 0.5).astype(int) == ys).astype(float)
    edges = np.linspace(0, 1, n_bins + 1); e = 0.0; N = len(probs)
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        m = (conf > lo) & (conf <= hi) if i > 0 else (conf >= lo) & (conf <= hi)
        if m.sum() == 0: continue
        e += (m.sum() / N) * abs(correct[m].mean() - conf[m].mean())
    return float(e)

def _brier(probs, ys):
    return float(np.mean((probs - ys) ** 2))

def evaluate(model, loader):
    model.eval(); probs, ys = [], []
    with torch.no_grad():
        for x, y in loader:
            p = torch.sigmoid(model(x.to(DEVICE))).cpu().numpy()
            probs += p.tolist(); ys += y.numpy().tolist()
    probs = np.array(probs); preds = (probs >= 0.5).astype(int); ys = np.array(ys, dtype=int)
    return dict(
        accuracy=accuracy_score(ys, preds),
        precision=precision_score(ys, preds, zero_division=0),
        recall=recall_score(ys, preds, zero_division=0),
        f1=f1_score(ys, preds, zero_division=0),
        auc=roc_auc_score(ys, probs) if len(set(ys)) > 1 else float("nan"),
        ece=_ece(probs, ys), brier=_brier(probs, ys),
    )

def fit(model, tag, sp, mode="plain", teacher=None, T=4.0, alpha=0.5, epochs=EPOCHS, lr=LR, quiet=False):
    train_loader, val_loader, train_df = sp["train_loader"], sp["val_loader"], sp["train_df"]
    pos = (train_df["label"] == 1).sum(); neg = (train_df["label"] == 0).sum()
    pos_weight = torch.tensor([neg / max(pos, 1)], dtype=torch.float32, device=DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    if teacher is not None: teacher.eval()
    best_auc, best_state = 0.0, None
    for epoch in range(epochs):
        model.train()
        for x, y in train_loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            opt.zero_grad()
            logit = model(x)
            if mode == "kd":
                with torch.no_grad():
                    t_logit = teacher(x)
                loss = kd_loss(logit, t_logit, y, T=T, alpha=alpha, pos_weight=pos_weight)
            else:
                loss = F.binary_cross_entropy_with_logits(logit, y, pos_weight=pos_weight)
            loss.backward(); opt.step()
        sched.step()
        model.eval(); pr, ys = [], []
        with torch.no_grad():
            for x, y in val_loader:
                pr += torch.sigmoid(model(x.to(DEVICE))).cpu().numpy().tolist(); ys += y.numpy().tolist()
        auc = roc_auc_score(ys, pr) if len(set(ys)) > 1 else float("nan")
        if not quiet and ((epoch + 1) % 5 == 0 or epoch == 0):
            print(f"    [{tag}] epoch {epoch+1:2d}/{epochs}  val_AUC={auc:.3f}")
        if best_state is None or auc > best_auc:
            best_auc = auc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    if not quiet: print(f"  [{tag}] best val AUC = {best_auc:.3f}")
    return model

# ================================================================ teacher per seed (reuse saved seed-42 teacher)
def get_teacher(seed, sp):
    ckpt = f"checkpoints_p3/teacher_s{seed}.pt"
    teacher = make_model(TEACHER_NAME)
    if os.path.exists(ckpt):
        teacher.load_state_dict(torch.load(ckpt, map_location=DEVICE))
        print(f"  teacher: loaded saved checkpoint {ckpt}")
        return teacher
    print(f"  teacher: no checkpoint for seed {seed}, training fresh")
    teacher = fit(make_model(TEACHER_NAME), f"teacher(deit) s{seed}", sp, mode="plain")
    os.makedirs(CKPT_DIR, exist_ok=True)
    torch.save(teacher.state_dict(), ckpt)
    return teacher

def ensure_plain_baseline(name, seed, sp):
    """Train + save the no-KD baseline checkpoint (needed by CKA/fidelity, which compare
    plain vs kd vs teacher). Load if it already exists so seed-42 keeps the exact Phase-3
    weights the current why/Grad-CAM results were computed from. Resumable via file existence."""
    ckpt = f"{CKPT_DIR}/{name}_plain_s{seed}.pt"
    if os.path.exists(ckpt):
        print(f"  {name} plain s{seed}: checkpoint exists, keeping it")
        return
    print(f"  {name} plain s{seed}: training baseline (for all-seed why/Grad-CAM)")
    # set_seed here, not just at seed start: otherwise this model's init depends on how much
    # RNG the teacher step consumed, which DIFFERS between a fresh run (teacher trained) and a
    # resumed run (teacher loaded from disk) -- making the baseline non-reproducible on resume.
    # Matches the cell loop below, which also re-seeds before each training.
    set_seed(seed)
    model = fit(make_model(name), f"{name}-plain s{seed}", sp, mode="plain", quiet=True)
    os.makedirs(CKPT_DIR, exist_ok=True)
    torch.save(model.state_dict(), ckpt)

# ================================================================ resume bookkeeping
def load_done():
    if not os.path.exists(CSV):
        return set()
    d = pd.read_csv(CSV)
    return set(zip(d["seed"], d["model"], d["T"], d["alpha"]))

def append_row(row):
    header = not os.path.exists(CSV)
    pd.DataFrame([row]).to_csv(CSV, mode="a", header=header, index=False)

# ================================================================ calibration
def calibrate():
    print("=== CALIBRATION: one MobileNetV3-Small KD run, 25 epochs (T=4, alpha=0.5) ===")
    set_seed(42); sp = make_splits(42)
    teacher = get_teacher(42, sp)
    t0 = time.time()
    m = fit(make_model("mobilenetv3_small"), "calib", sp, mode="kd", teacher=teacher, T=4.0, alpha=0.5)
    dt = time.time() - t0
    out = evaluate(m, sp["test_loader"])
    print(f"\n  one KD training = {dt/60:.2f} min  (AUC={out['auc']:.3f}, recall={out['recall']:.3f})")
    n_cells = len(ABL_SEEDS) * len(PANEL) * len(GRID_T) * len(GRID_ALPHA)
    print(f"  full grid = {n_cells} KD runs -> est {n_cells*dt/3600:.1f} h "
          f"(+3 teacher trainings, though seed 42 is cached)")

# ================================================================ full grid
def run_grid():
    print(f"Device: {DEVICE} | torch {torch.__version__} | timm {timm.__version__}")
    print(f"Total images: {len(df)}")
    n_cells = len(ABL_SEEDS) * len(PANEL) * len(GRID_T) * len(GRID_ALPHA)
    done = load_done()
    print(f"Grid: T={GRID_T} x alpha={GRID_ALPHA} x {len(PANEL)} students x {len(ABL_SEEDS)} seeds "
          f"= {n_cells} cells | already done: {len(done)}")
    t_start = time.time(); n_done_this_run = 0

    for seed in ABL_SEEDS:
        # skip whole seed if every cell already present
        remaining = [(mn, T, a) for mn in PANEL for T in GRID_T for a in GRID_ALPHA
                     if (seed, mn, T, a) not in done]
        if not remaining:
            print(f"\n==== SEED {seed}: all cells done, skipping ====")
            continue
        print(f"\n================  SEED {seed}  ({len(remaining)} cells remaining)  ================")
        set_seed(seed); sp = make_splits(seed)
        teacher = get_teacher(seed, sp)
        t_out = evaluate(teacher, sp["test_loader"])
        print(f"  teacher test AUC={t_out['auc']:.3f} f1={t_out['f1']:.3f} recall={t_out['recall']:.3f}")

        for name in PANEL:
            ensure_plain_baseline(name, seed, sp)  # no-KD checkpoint for all-seed why/Grad-CAM
            params = None
            for T in GRID_T:
                for a in GRID_ALPHA:
                    if (seed, name, T, a) in done:
                        continue
                    set_seed(seed)  # same init per cell within a seed
                    model = make_model(name)
                    if params is None: params = count_params(model)
                    tag = f"{name} T={T} a={a} s{seed}"
                    t0 = time.time()
                    model = fit(model, tag, sp, mode="kd", teacher=teacher, T=T, alpha=a, quiet=True)
                    out = evaluate(model, sp["test_loader"])
                    dt = time.time() - t0
                    # --- save checkpoints so analysis is free later (never retrain to analyze) ---
                    if SAVE_ALL_CELLS:
                        os.makedirs(CKPT_DIR_ABL, exist_ok=True)
                        torch.save(model.state_dict(),
                                   f"{CKPT_DIR_ABL}/{name}_kd_T{T:g}_a{a:g}_s{seed}.pt")
                    if (T, a) == DEFAULT_CELL:
                        # Phase-3 naming so existing why/Grad-CAM notebooks run unchanged on new seeds;
                        # never clobber the seed-42 files the current results were computed from.
                        dflt = f"{CKPT_DIR}/{name}_kd_s{seed}.pt"
                        if not os.path.exists(dflt):
                            os.makedirs(CKPT_DIR, exist_ok=True)
                            torch.save(model.state_dict(), dflt)
                    row = dict(seed=seed, model=name, T=T, alpha=a,
                               auc=out["auc"], f1=out["f1"], recall=out["recall"],
                               accuracy=out["accuracy"], ece=out["ece"], brier=out["brier"],
                               params_M=round(params / 1e6, 3), teacher_auc=round(t_out["auc"], 4),
                               train_min=round(dt / 60, 2))
                    append_row(row)
                    n_done_this_run += 1
                    elapsed = time.time() - t_start
                    rate = elapsed / n_done_this_run
                    remaining_cells = n_cells - len(done) - n_done_this_run
                    eta_h = remaining_cells * rate / 3600
                    print(f"  [{name} T={T} a={a}] AUC={out['auc']:.3f} recall={out['recall']:.3f} "
                          f"ece={out['ece']:.3f} | {dt/60:.1f}min | ETA {eta_h:.1f}h")
    print(f"\nDONE. Grid results in {CSV}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--calibrate", action="store_true", help="time one KD run and exit")
    args = ap.parse_args()
    if args.calibrate:
        calibrate()
    else:
        run_grid()
