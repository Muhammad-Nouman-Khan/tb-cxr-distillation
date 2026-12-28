"""
Does the Phase 1-3 performance depend on the acquisition shortcut?

tbx11k_shortcut_audit.py showed a non-anatomical shortcut is AVAILABLE on
Shenzhen+Montgomery (border-only LR: 0.828 Shenzhen, 0.710 combined). This
script tests whether the trained model USED it, by retraining the Phase 3
teacher on lung-cropped images where the shortcut has been physically removed.

Design: the split is computed from the ORIGINAL file list and only the pixel
source is swapped, so 'full' and 'cropped' see byte-identical train/val/test
assignments. The only difference is the image content. Paired by seed.

Pipeline is verbatim Phase 3: CLAHE -> 224px -> DeiT-Tiny, AdamW lr=1e-4,
batch 16, 25 epochs, pos_weight, 70/15/15 stratified by source+label.

Reading the result:
  large drop  -> the shortcut was load-bearing; Phase 1-3 AUC was inflated
  small drop  -> models read anatomy; the audit is a caveat, not a thesis

Out: results_lungcrop.csv
"""
import os, re, glob, random, time
import numpy as np, pandas as pd, cv2, torch, timm
import torch.nn as nn
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, f1_score, recall_score

DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
IMG_SIZE, BATCH_SIZE, EPOCHS, LR = 224, 16, 25, 1e-4
MODEL_NAME = "deit_tiny"
SEEDS = [42, 0, 7]
CROP_DIR = "data/cropped"
CSV = "results_lungcrop.csv"

def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)

def label_from_filename(p):
    m = re.search(r"_(\d)\.png$", os.path.basename(p))
    return int(m.group(1)) if m else None

def build_df():
    """One row per image, carrying BOTH pixel sources so splits are identical."""
    rows = []
    for root, source in [("data/ChinaSet_AllFiles", "shenzhen"),
                         ("data/MontgomerySet", "montgomery")]:
        for p in sorted(glob.glob(os.path.join(root, "CXR_png", "*.png"))):
            lab = label_from_filename(p)
            crop = f"{CROP_DIR}/{source}/{os.path.basename(p)}"
            if lab is None or not os.path.exists(crop):
                continue
            rows.append(dict(full_path=p, crop_path=crop, label=lab, source=source))
    return pd.DataFrame(rows)

def clahe_preprocess(pil_img):
    img = np.array(pil_img.convert("L"))
    img = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(img)
    img = cv2.GaussianBlur(img, (5, 5), 0)
    return Image.fromarray(cv2.cvtColor(img, cv2.COLOR_GRAY2RGB))

_pre = [transforms.Lambda(clahe_preprocess)]
train_tf = transforms.Compose(_pre + [
    transforms.Resize((IMG_SIZE, IMG_SIZE)), transforms.RandomRotation(10),
    transforms.RandomHorizontalFlip(0.5),
    transforms.RandomAffine(degrees=0, translate=(0.04, 0.04)), transforms.ToTensor()])
eval_tf = transforms.Compose(_pre + [
    transforms.Resize((IMG_SIZE, IMG_SIZE)), transforms.ToTensor()])

class TBDataset(Dataset):
    def __init__(self, frame, tf, col):
        self.frame = frame.reset_index(drop=True); self.tf = tf; self.col = col
    def __len__(self): return len(self.frame)
    def __getitem__(self, i):
        row = self.frame.iloc[i]
        return self.tf(Image.open(row[self.col]).convert("RGB")), torch.tensor(float(row["label"]))

def make_loader(frame, tf, col, shuffle):
    return DataLoader(TBDataset(frame, tf, col), batch_size=BATCH_SIZE,
                      shuffle=shuffle, num_workers=0, pin_memory=False)

def make_splits(df, seed):
    strat = df["source"] + "_" + df["label"].astype(str)
    tr, tmp = train_test_split(df, test_size=0.30, stratify=strat, random_state=seed)
    strat2 = tmp["source"] + "_" + tmp["label"].astype(str)
    va, te = train_test_split(tmp, test_size=0.50, stratify=strat2, random_state=seed)
    return tr, va, te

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

@torch.no_grad()
def predict(model, loader):
    model.eval(); ps, ys = [], []
    for x, y in loader:
        ps.append(torch.sigmoid(model(x.to(DEVICE))).float().cpu().numpy()); ys.append(y.numpy())
    return np.concatenate(ps), np.concatenate(ys)

def run(df, condition, seed):
    col = "full_path" if condition == "full" else "crop_path"
    set_seed(seed)
    tr, va, te = make_splits(df, seed)
    trl = make_loader(tr, train_tf, col, True)
    val = make_loader(va, eval_tf, col, False)
    tel = make_loader(te, eval_tf, col, False)
    model = make_model()
    pos = float(tr.label.sum()); neg = len(tr) - pos
    crit = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([neg / max(pos, 1)], device=DEVICE))
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)

    best_va, best_state, best_ep = -1.0, None, -1
    t0 = time.time()
    for ep in range(1, EPOCHS + 1):
        model.train()
        for x, y in trl:
            opt.zero_grad(); crit(model(x.to(DEVICE)), y.to(DEVICE)).backward(); opt.step()
        p, y = predict(model, val)
        auc = roc_auc_score(y, p)
        if auc > best_va:
            best_va, best_ep = auc, ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    pt, yt = predict(model, tel)
    row = dict(condition=condition, seed=seed, model=MODEL_NAME,
               n_train=len(tr), n_val=len(va), n_test=len(te),
               val_auc=round(best_va, 4), best_epoch=best_ep,
               test_auc=round(roc_auc_score(yt, pt), 4),
               test_f1=round(f1_score(yt, (pt > 0.5).astype(int)), 4),
               test_recall=round(recall_score(yt, (pt > 0.5).astype(int)), 4),
               minutes=round((time.time() - t0) / 60, 1))
    print(f"  {condition:8s} seed {seed:2d}  val {row['val_auc']:.4f}  "
          f"TEST {row['test_auc']:.4f}  ({row['minutes']} min)", flush=True)
    return row

if __name__ == "__main__":
    df = build_df()
    print(f"device={DEVICE}  n={len(df)}  TB={int(df.label.sum())}  "
          f"shenzhen={(df.source=='shenzhen').sum()}  montgomery={(df.source=='montgomery').sum()}", flush=True)
    done = set()
    if os.path.exists(CSV):
        prev = pd.read_csv(CSV); done = set(zip(prev.condition, prev.seed))
    for seed in SEEDS:
        for cond in ["full", "cropped"]:
            if (cond, seed) in done:
                print(f"  skip {cond} seed {seed}", flush=True); continue
            row = run(df, cond, seed)
            pd.DataFrame([row]).to_csv(CSV, mode="a", header=not os.path.exists(CSV), index=False)
    res = pd.read_csv(CSV)
    print("\n=== per run ===\n", res.to_string(index=False), flush=True)
    print("\n=== paired summary (test AUC) ===", flush=True)
    piv = res.pivot_table(index="seed", columns="condition", values="test_auc")
    piv["delta"] = piv["cropped"] - piv["full"]
    print(piv.to_string(), flush=True)
    print(f"\nmean full {piv['full'].mean():.4f}  mean cropped {piv['cropped'].mean():.4f}  "
          f"mean delta {piv['delta'].mean():+.4f}", flush=True)
