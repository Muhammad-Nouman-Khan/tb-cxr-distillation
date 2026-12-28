"""
TBX11K ceiling check — go/no-go for the dataset migration.

Question: is TBX11K saturated like Shenzhen+Montgomery, or does the
"sick but non-TB" class give us real headroom?

Runs one DeiT-Tiny per task on the official TBX11K train/val split and
reports val AUC plus a bootstrap SE, so we get the new measurement error
in the same run.

Tasks:
  tb_vs_health  TB vs healthy            (easy; published ~0.99, expect saturation)
  tb_vs_sick    TB vs sick-but-non-TB    (hard; THE question)
  tb_vs_rest    TB vs everything else    (realistic screening task)

Uses the TBX11K_* lists, not the all_* lists: the all_* lists mix in
imgs/extra/ (DA, DB, Montgomery, Shenzhen), which overlaps our old data.
Keeping them out keeps this clean and avoids leakage against prior work.
"""
import os, sys, time, random
import numpy as np, pandas as pd, cv2, torch, timm
import torch.nn as nn
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from sklearn.metrics import roc_auc_score

# ---------------------------------------------------------------- config (matches Phase 3)
ROOT       = "data/TBX11K"
IMG_SIZE   = 224
BATCH_SIZE = 32
EPOCHS     = 20
LR         = 1e-4
USE_CLAHE  = True
MODEL_NAME = "deit_tiny"
SEED       = 42
N_BOOT     = 2000
CSV        = "results_tbx11k_ceiling.csv"
DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

TASKS = {
    "tb_vs_health": ("health",),
    "tb_vs_sick":   ("sick",),
    "tb_vs_rest":   ("health", "sick"),
}

def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)

# ---------------------------------------------------------------- data
def read_list(split):
    with open(f"{ROOT}/lists/TBX11K_{split}.txt") as f:
        return [ln.strip() for ln in f if ln.strip()]

def build_frame(split, negatives):
    rows = []
    for rel in read_list(split):
        cls = rel.split("/")[0]
        if cls == "tb":
            rows.append({"image_path": f"{ROOT}/imgs/{rel}", "label": 1.0, "cls": cls})
        elif cls in negatives:
            rows.append({"image_path": f"{ROOT}/imgs/{rel}", "label": 0.0, "cls": cls})
    return pd.DataFrame(rows)

def clahe_preprocess(pil_img):
    img = np.array(pil_img.convert("L"))
    img = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(img)
    img = cv2.GaussianBlur(img, (5, 5), 0)
    img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    return Image.fromarray(img)

_pre = [transforms.Lambda(clahe_preprocess)] if USE_CLAHE else []
train_tf = transforms.Compose(_pre + [
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomRotation(10),
    transforms.RandomHorizontalFlip(0.5),
    transforms.RandomAffine(degrees=0, translate=(0.04, 0.04)),
    transforms.ToTensor(),
])
eval_tf = transforms.Compose(_pre + [
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
])

class TBDataset(Dataset):
    def __init__(self, frame, tf):
        self.frame = frame.reset_index(drop=True); self.tf = tf
    def __len__(self): return len(self.frame)
    def __getitem__(self, i):
        row = self.frame.iloc[i]
        return self.tf(Image.open(row["image_path"]).convert("RGB")), torch.tensor(float(row["label"]))

def make_loader(frame, tf, shuffle):
    return DataLoader(TBDataset(frame, tf), batch_size=BATCH_SIZE, shuffle=shuffle,
                      num_workers=0, pin_memory=False)

# ---------------------------------------------------------------- model
class NormalizedModel(nn.Module):
    def __init__(self, backbone, mean, std):
        super().__init__()
        self.backbone = backbone
        self.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1))
        self.register_buffer("std",  torch.tensor(std).view(1, 3, 1, 1))
    def forward(self, x01):
        out = self.backbone((x01 - self.mean) / self.std)
        return out.squeeze(1) if out.ndim > 1 else out

def make_model():
    m = timm.create_model("deit_tiny_patch16_224", pretrained=True, num_classes=1)
    cfg = timm.data.resolve_model_data_config(m)
    return NormalizedModel(m, list(cfg["mean"]), list(cfg["std"])).to(DEVICE)

# ---------------------------------------------------------------- eval
@torch.no_grad()
def predict(model, loader):
    model.eval(); ps, ys = [], []
    for x, y in loader:
        ps.append(torch.sigmoid(model(x.to(DEVICE))).float().cpu().numpy()); ys.append(y.numpy())
    return np.concatenate(ps), np.concatenate(ys)

def bootstrap_se(y, p, n_boot=N_BOOT, seed=0):
    rng = np.random.default_rng(seed); n = len(y); aucs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if len(np.unique(y[idx])) < 2:
            continue
        aucs.append(roc_auc_score(y[idx], p[idx]))
    a = np.array(aucs)
    return float(a.std()), float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))

# ---------------------------------------------------------------- train
def run_task(task, negatives):
    set_seed(SEED)
    tr, va = build_frame("train", negatives), build_frame("val", negatives)
    print(f"\n=== {task} | train {len(tr)} ({int(tr.label.sum())} TB) "
          f"| val {len(va)} ({int(va.label.sum())} TB) ===", flush=True)

    tr_loader, va_loader = make_loader(tr, train_tf, True), make_loader(va, eval_tf, False)
    model = make_model()
    pos = float(tr.label.sum()); neg = len(tr) - pos
    crit = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([neg / max(pos, 1)], device=DEVICE))
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)

    best = {"auc": -1.0, "epoch": -1, "p": None, "y": None}
    t0 = time.time()
    for ep in range(1, EPOCHS + 1):
        model.train()
        for x, y in tr_loader:
            opt.zero_grad()
            loss = crit(model(x.to(DEVICE)), y.to(DEVICE))
            loss.backward(); opt.step()
        p, y = predict(model, va_loader)
        auc = roc_auc_score(y, p)
        flag = ""
        if auc > best["auc"]:
            best = {"auc": auc, "epoch": ep, "p": p, "y": y}; flag = "  <-- best"
        print(f"  epoch {ep:2d}/{EPOCHS}  val AUC {auc:.4f}  ({time.time()-t0:.0f}s){flag}", flush=True)

    se, lo, hi = bootstrap_se(best["y"], best["p"])
    print(f"  BEST {best['auc']:.4f} @ epoch {best['epoch']}  bootstrap SE +/-{se:.4f}  95% CI [{lo:.4f}, {hi:.4f}]", flush=True)
    return {
        "task": task, "model": MODEL_NAME, "seed": SEED,
        "n_train": len(tr), "n_train_tb": int(tr.label.sum()),
        "n_val": len(va), "n_val_tb": int(va.label.sum()),
        "best_val_auc": round(best["auc"], 4), "best_epoch": best["epoch"],
        "boot_se": round(se, 4), "ci_lo": round(lo, 4), "ci_hi": round(hi, 4),
        "minutes": round((time.time() - t0) / 60, 1),
    }

if __name__ == "__main__":
    print(f"device={DEVICE}  model={MODEL_NAME}  epochs={EPOCHS}  seed={SEED}", flush=True)
    done = set()
    if os.path.exists(CSV):
        done = set(pd.read_csv(CSV)["task"])
        print(f"already done: {sorted(done)}", flush=True)
    wanted = sys.argv[1:] or list(TASKS)
    for task in wanted:
        if task in done:
            print(f"skip {task} (in {CSV})", flush=True); continue
        row = run_task(task, TASKS[task])
        pd.DataFrame([row]).to_csv(CSV, mode="a", header=not os.path.exists(CSV), index=False)
        print(f"wrote {task} -> {CSV}", flush=True)
    print("\n=== summary ===", flush=True)
    if os.path.exists(CSV):
        print(pd.read_csv(CSV).to_string(index=False), flush=True)
