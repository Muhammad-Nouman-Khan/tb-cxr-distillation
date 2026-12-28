"""Paired bootstrap comparison of the KED lambda/T sweep against its own baseline.

Validation-only. Every model is scored on the same 120 validation images, so the
bootstrap resamples images and compares AUC differences pairwise, which removes
the split variance that dominates single-seed comparisons.

Usage:
    python ked_tb_sweep_report.py --seed 31415
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

import ked_tb_experiment as E
from ked_tb_core import KEDOutput

PROJECT_ROOT = Path(__file__).resolve().parent
SWEEP_RESULTS = PROJECT_ROOT / "results_ked_sweep.csv"
REPORT = PROJECT_ROOT / "results_ked_sweep_significance.csv"
BASELINE = "type_m_supervised"


def validation_probabilities(path, prior, loader, device):
    model = E.build_model("type_m_student", prior=prior, pretrained=False)
    model.load_state_dict(
        torch.load(path, map_location=device, weights_only=True)["state_dict"])
    model.to(device).eval()
    probabilities, labels = [], []
    with torch.inference_mode():
        for images, targets in loader:
            output = model(images.to(device))
            logits = output.final_logits if isinstance(output, KEDOutput) else output
            probabilities.extend(logits.softmax(-1)[:, 1].cpu().tolist())
            labels.extend(targets.tolist())
    return np.asarray(probabilities), np.asarray(labels, dtype=int)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=31415)
    parser.add_argument("--resamples", type=int, default=10000)
    args = parser.parse_args()

    device = E.preferred_device()
    records = E.build_records()
    train_records, validation_records = E.make_split(records, args.seed)
    prior = E.class_prior(train_records, "uniform")
    loader = E.make_loader(validation_records, train=False, batch_size=32, seed=args.seed)

    with SWEEP_RESULTS.open(newline="") as stream:
        cells = [row for row in csv.DictReader(stream) if int(row["seed"]) == args.seed]
    if not cells:
        raise RuntimeError(f"No sweep rows for seed {args.seed} in {SWEEP_RESULTS}.")

    models = [(BASELINE, E.checkpoint_path(args.seed, BASELINE))]
    for row in cells:
        hyper = E.Hyper(temperature=float(row["temperature"]),
                        explanation_temperature=float(row["explanation_temperature"]),
                        teacher_weight=float(row["teacher_weight"]),
                        explanation_share=float(row["explanation_share"]))
        models.append((f"lambda={row['teacher_weight']} T={row['temperature']}",
                       E.SWEEP_CHECKPOINT_DIR
                       / f"{row['condition']}_{hyper.tag()}_s{args.seed}.pt"))

    scores, labels = {}, None
    for name, path in models:
        scores[name], labels = validation_probabilities(path, prior, loader, device)

    rng = np.random.default_rng(0)
    n = len(labels)
    draws = [rng.choice(n, n, replace=True) for _ in range(args.resamples)]
    draws = [d for d in draws if len(np.unique(labels[d])) == 2]
    base = scores[BASELINE]
    base_auc = roc_auc_score(labels, base)

    rows = []
    for name, _ in models:
        auc = roc_auc_score(labels, scores[name])
        if name == BASELINE:
            rows.append({"model": name, "val_auc": auc, "delta_vs_baseline": 0.0,
                         "ci_low": "", "ci_high": "", "p_delta_positive": ""})
            continue
        deltas = np.array([roc_auc_score(labels[d], scores[name][d])
                           - roc_auc_score(labels[d], base[d]) for d in draws])
        low, high = np.percentile(deltas, [2.5, 97.5])
        rows.append({"model": name, "val_auc": auc, "delta_vs_baseline": auc - base_auc,
                     "ci_low": low, "ci_high": high,
                     "p_delta_positive": float((deltas > 0).mean())})

    with REPORT.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(row, flush=True)
    print(f"\nWrote {REPORT} | resamples={len(draws)} n={n}", flush=True)


if __name__ == "__main__":
    main()
