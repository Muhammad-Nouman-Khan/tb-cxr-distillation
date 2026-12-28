"""
Lung-crop the Shenzhen + Montgomery images, to test whether the Phase 1-3
performance depended on the acquisition shortcut found by tbx11k_shortcut_audit.py.

Border-only logistic regression reaches AUC 0.828 on Shenzhen and 0.710 on the
combined set, which shows a non-anatomical shortcut is AVAILABLE. It does not
show the trained models USED it. This script builds the counterfactual: the same
images with everything outside the lung fields removed.

Segmentation: torchxrayvision's pretrained PSPNet (chestx_det), which outputs
'Left Lung' and 'Right Lung' masks. We take the union, dilate slightly so lesions
at the lung margin survive, crop to its bounding box, and zero everything outside
the mask. That removes the collimation border, the letterboxing, the burned-in
markers and the soft-tissue framing that carry the shortcut.

Out: data/cropped/{shenzhen,montgomery}/<same filename>.png  (+ a QC contact sheet)
"""
import glob, os, re
import numpy as np, torch, cv2
from PIL import Image
import torchxrayvision as xrv
import skimage

SRC = [("data/ChinaSet_AllFiles", "shenzhen"), ("data/MontgomerySet", "montgomery")]
OUT = "data/cropped"
DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
DILATE_FRAC = 0.02   # dilate mask by 2% of image width, so peripheral lesions survive
PAD_FRAC    = 0.03   # small bbox pad

def load_seg():
    m = xrv.baseline_models.chestx_det.PSPNet()
    return m.to(DEVICE).eval(), m.targets

@torch.no_grad()
def lung_mask(gray_u8, model, targets):
    """gray_u8: HxW uint8. Returns bool mask at original resolution."""
    img = xrv.datasets.normalize(gray_u8.astype(np.float32), 255)   # -> [-1024, 1024]
    img = img[None, ...]
    img = xrv.datasets.XRayResizer(512, engine="cv2")(img)
    x = torch.from_numpy(img)[None].to(DEVICE)
    pred = model(x)                                                  # 1 x C x 512 x 512
    prob = torch.sigmoid(pred)[0].cpu().numpy()
    idx = [i for i, t in enumerate(targets) if "Lung" in t]
    assert idx, f"no lung channel in {targets}"
    m = (prob[idx].max(axis=0) > 0.5)
    return cv2.resize(m.astype(np.uint8), (gray_u8.shape[1], gray_u8.shape[0]),
                      interpolation=cv2.INTER_NEAREST).astype(bool)

def crop_one(path, model, targets):
    with Image.open(path) as im:
        gray = np.asarray(im.convert("L"))
    m = lung_mask(gray, model, targets)
    if m.sum() < 0.01 * m.size:
        return None, 0.0
    k = max(3, int(gray.shape[1] * DILATE_FRAC) | 1)
    m = cv2.dilate(m.astype(np.uint8), np.ones((k, k), np.uint8), 1).astype(bool)
    ys, xs = np.where(m)
    pad = int(min(gray.shape) * PAD_FRAC)
    y0, y1 = max(0, ys.min() - pad), min(gray.shape[0], ys.max() + pad)
    x0, x1 = max(0, xs.min() - pad), min(gray.shape[1], xs.max() + pad)
    out = np.where(m, gray, 0)[y0:y1, x0:x1]
    return out, m.mean()

if __name__ == "__main__":
    model, targets = load_seg()
    print(f"device={DEVICE} seg targets={targets}", flush=True)
    fracs, failed, qc = [], [], []
    for root, name in SRC:
        os.makedirs(f"{OUT}/{name}", exist_ok=True)
        files = sorted(glob.glob(os.path.join(root, "CXR_png", "*.png")))
        for i, p in enumerate(files):
            out, frac = crop_one(p, model, targets)
            if out is None:
                failed.append(p); continue
            Image.fromarray(out).save(f"{OUT}/{name}/{os.path.basename(p)}")
            fracs.append(frac)
            if len(qc) < 8 and i % 37 == 0:
                qc.append((p, f"{OUT}/{name}/{os.path.basename(p)}"))
            if (i + 1) % 100 == 0:
                print(f"  {name} {i+1}/{len(files)}", flush=True)
        print(f"{name}: done ({len(files)} files)", flush=True)
    print(f"\nmean lung-mask fraction {np.mean(fracs):.3f}; failures {len(failed)}", flush=True)
    if failed:
        print("FAILED:", failed[:10], flush=True)

    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, len(qc), figsize=(len(qc) * 2, 4.4))
    for c, (a, b) in enumerate(qc):
        for r, f in enumerate([a, b]):
            with Image.open(f) as im: ax[r, c].imshow(np.asarray(im.convert("L")), cmap="gray")
            ax[r, c].set_xticks([]); ax[r, c].set_yticks([])
    ax[0, 0].set_ylabel("original", fontsize=8); ax[1, 0].set_ylabel("lung crop", fontsize=8)
    fig.suptitle("Lung-crop QC", fontsize=10)
    plt.tight_layout(rect=[0, 0, 1, 0.94]); plt.savefig("fig_lungcrop_qc.png", dpi=140)
    print("wrote fig_lungcrop_qc.png", flush=True)
