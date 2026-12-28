"""Dataset-backed KED development runner for the TB project.

The development run uses train/validation data only. It deliberately does not
construct or evaluate the test loader. Reportable multi-seed evaluation remains
disabled until the development protocol is reviewed and locked.

Usage:
    python ked_tb_experiment.py --smoke
    python ked_tb_experiment.py --data-smoke
    python ked_tb_experiment.py --development --seed 31415
    python ked_tb_experiment.py --development --seed 31415 --resume
"""

from __future__ import annotations

import argparse
import csv
import glob
import os
import random
import re
import time
from copy import deepcopy
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from ked_tb_core import (
    KEDOutput,
    TypeMResNet,
    build_ordinary_resnet,
    classical_kd_loss,
    count_parameters,
    freeze_module,
    ked_loss,
)


PROJECT_ROOT = Path(__file__).resolve().parent
SHENZHEN_DIR = PROJECT_ROOT / "data/ChinaSet_AllFiles"
MONTGOMERY_DIR = PROJECT_ROOT / "data/MontgomerySet"
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints_ked/development"
SWEEP_CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints_ked/sweep"
DEVELOPMENT_RESULTS = PROJECT_ROOT / "results_ked_development.csv"
SWEEP_RESULTS = PROJECT_ROOT / "results_ked_sweep.csv"
IMAGE_SIZE = 224
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
RESULT_FIELDS = (
    "seed", "role", "condition", "architecture", "prior_mode", "epochs",
    "best_epoch", "val_auc", "val_accuracy", "val_f1", "val_recall",
    "parameters", "minutes",
)
SWEEP_FIELDS = (
    "seed", "condition", "temperature", "explanation_temperature", "teacher_weight",
    "explanation_share", "epochs", "best_epoch", "val_auc", "val_accuracy", "val_f1",
    "val_recall", "minutes",
)
CONDITION_MU = {"type_m_prediction_only": 0.0, "type_m_ked": 0.7,
                "type_m_explanation_only": 1.0}


@dataclass(frozen=True)
class FitResult:
    best_epoch: int
    metrics: dict[str, float]
    minutes: float


@dataclass(frozen=True)
class Hyper:
    """Distillation hyperparameters (paper defaults: T = tau = 10, lambda = mu = 0.7).

    ``explanation_share`` of ``None`` keeps the per-condition mu used by the
    development protocol, so the defaults reproduce the original runs exactly.
    """

    temperature: float = 10.0
    explanation_temperature: float = 10.0
    teacher_weight: float = 0.7
    explanation_share: float | None = None

    def mu_for(self, condition: str) -> float:
        if self.explanation_share is not None:
            return self.explanation_share
        return CONDITION_MU[condition]

    def tag(self) -> str:
        return (f"T{self.temperature:g}_tau{self.explanation_temperature:g}"
                f"_L{self.teacher_weight:g}_mu{self.mu_for('type_m_ked'):g}")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def preferred_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def label_from_filename(path: str) -> int:
    match = re.search(r"_(\d)\.png$", os.path.basename(path))
    if match is None:
        raise ValueError(f"Cannot infer label from filename: {path}")
    return int(match.group(1))


def build_records() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for root, source in ((SHENZHEN_DIR, "shenzhen"), (MONTGOMERY_DIR, "montgomery")):
        for image_path in sorted(glob.glob(str(root / "CXR_png/*.png"))):
            rows.append({"image_path": image_path,
                         "label": label_from_filename(image_path),
                         "source": source})
    if len(rows) != 800:
        raise RuntimeError(f"Expected 800 TB images, found {len(rows)}.")
    return rows


def make_split(records: list[dict[str, object]], seed: int) -> tuple[list, list]:
    indices = np.arange(len(records))
    strata = np.array([f"{row['source']}_{row['label']}" for row in records])
    train_indices, remainder = train_test_split(
        indices, test_size=0.30, stratify=strata, random_state=seed
    )
    validation_indices, _test_indices = train_test_split(
        remainder, test_size=0.50, stratify=strata[remainder], random_state=seed
    )
    # Test indices are intentionally discarded in development mode.
    return [records[i] for i in train_indices], [records[i] for i in validation_indices]


def clahe_preprocess(image: Image.Image) -> Image.Image:
    array = np.asarray(image.convert("L"))
    array = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(array)
    array = cv2.GaussianBlur(array, (5, 5), 0)
    return Image.fromarray(cv2.cvtColor(array, cv2.COLOR_GRAY2RGB))


TRAIN_TRANSFORM = transforms.Compose([
    transforms.Lambda(clahe_preprocess), transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.RandomRotation(10), transforms.RandomHorizontalFlip(0.5),
    transforms.RandomAffine(degrees=0, translate=(0.04, 0.04)), transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])
EVAL_TRANSFORM = transforms.Compose([
    transforms.Lambda(clahe_preprocess), transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])


class TBDataset(Dataset):
    def __init__(self, records: list[dict[str, object]], transform) -> None:
        self.records, self.transform = records, transform

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        row = self.records[index]
        with Image.open(str(row["image_path"])) as image:
            tensor = self.transform(image.convert("RGB"))
        return tensor, torch.tensor(int(row["label"]), dtype=torch.long)


def make_loader(records, *, train: bool, batch_size: int, seed: int) -> DataLoader:
    return DataLoader(
        TBDataset(records, TRAIN_TRANSFORM if train else EVAL_TRANSFORM),
        batch_size=batch_size, shuffle=train,
        generator=torch.Generator().manual_seed(seed), num_workers=0, pin_memory=False,
    )


def class_prior(train_records, mode: str) -> tuple[float, float]:
    if mode == "uniform":
        return 0.5, 0.5
    positive = sum(int(row["label"]) for row in train_records) / len(train_records)
    return 1.0 - positive, positive


def build_model(role: str, *, prior: tuple[float, float], pretrained: bool) -> nn.Module:
    if role == "ordinary_teacher":
        return build_ordinary_resnet("resnet34", pretrained=pretrained)
    if role == "ordinary_student":
        return build_ordinary_resnet("resnet18", pretrained=pretrained)
    if role == "type_m_teacher":
        return TypeMResNet("resnet34", branch_width=248,
                           class_prior=prior, pretrained=pretrained)
    if role == "type_m_student":
        return TypeMResNet("resnet18", branch_width=236,
                           class_prior=prior, pretrained=pretrained)
    raise ValueError(f"Unknown model role: {role}")


def final_logits(output: torch.Tensor | KEDOutput) -> torch.Tensor:
    return output.final_logits if isinstance(output, KEDOutput) else output


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> dict[str, float]:
    model.eval()
    probabilities, labels = [], []
    with torch.inference_mode():
        for images, targets in loader:
            logits = final_logits(model(images.to(device)))
            probabilities.extend(logits.softmax(dim=-1)[:, 1].cpu().tolist())
            labels.extend(targets.tolist())
    probabilities = np.asarray(probabilities)
    labels = np.asarray(labels, dtype=int)
    predictions = (probabilities >= 0.5).astype(int)
    return {
        "auc": float(roc_auc_score(labels, probabilities)),
        "accuracy": float(accuracy_score(labels, predictions)),
        "f1": float(f1_score(labels, predictions, zero_division=0)),
        "recall": float(recall_score(labels, predictions, zero_division=0)),
    }


def training_loss(condition, student_output, targets, teacher_output, hyper=Hyper()):
    if condition in {"ordinary_supervised", "type_m_supervised", "teacher"}:
        loss = F.cross_entropy(final_logits(student_output), targets)
        return loss, {"hard": float(loss.detach())}
    if condition == "ordinary_kd":
        if not isinstance(student_output, torch.Tensor) or not isinstance(teacher_output, torch.Tensor):
            raise TypeError("Ordinary KD requires tensor outputs.")
        parts = classical_kd_loss(student_output, teacher_output, targets,
                                  temperature=hyper.temperature,
                                  teacher_weight=hyper.teacher_weight)
    else:
        if not isinstance(student_output, KEDOutput) or not isinstance(teacher_output, KEDOutput):
            raise TypeError("Type-M distillation requires KEDOutput values.")
        parts = ked_loss(student_output, teacher_output, targets,
                         temperature=hyper.temperature,
                         explanation_temperature=hyper.explanation_temperature,
                         teacher_weight=hyper.teacher_weight,
                         explanation_share=hyper.mu_for(condition))
    return parts.total, {"hard": float(parts.hard.detach()),
                         "final_kd": float(parts.final_kd.detach()),
                         "explanation": float(parts.explanation.detach())}


def fit(model, *, condition, teacher, train_records, validation_loader, device,
        epochs, batch_size, run_seed, tag, hyper=Hyper()) -> FitResult:
    set_seed(run_seed)
    train_loader = make_loader(train_records, train=True,
                               batch_size=batch_size, seed=run_seed)
    model.to(device)
    if teacher is not None:
        freeze_module(teacher.to(device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    best_auc, best_epoch, best_state = float("-inf"), 0, None
    started = time.monotonic()
    for epoch in range(1, epochs + 1):
        model.train()
        running_loss, examples = 0.0, 0
        component_sums: dict[str, float] = {}
        for images, targets in train_loader:
            images, targets = images.to(device), targets.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.no_grad():
                teacher_output = teacher(images) if teacher is not None else None
            student_output = model(images)
            loss, components = training_loss(condition, student_output, targets,
                                             teacher_output, hyper)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss in {tag}, epoch {epoch}.")
            loss.backward()
            optimizer.step()
            n = targets.shape[0]
            examples += n
            running_loss += float(loss.detach()) * n
            for name, value in components.items():
                component_sums[name] = component_sums.get(name, 0.0) + value * n
        scheduler.step()
        metrics = evaluate(model, validation_loader, device)
        if metrics["auc"] > best_auc:
            best_auc, best_epoch = metrics["auc"], epoch
            best_state = {name: value.detach().cpu().clone()
                          for name, value in model.state_dict().items()}
        components = " ".join(f"{n}={v/examples:.4f}" for n, v in component_sums.items())
        print(f"[{tag}] epoch {epoch:02d}/{epochs} total={running_loss/examples:.4f} "
              f"{components} val_auc={metrics['auc']:.4f}", flush=True)
    if best_state is None:
        raise RuntimeError(f"No checkpoint selected for {tag}.")
    model.load_state_dict(best_state)
    return FitResult(best_epoch, evaluate(model, validation_loader, device),
                     (time.monotonic() - started) / 60)


def checkpoint_path(seed: int, condition: str) -> Path:
    return CHECKPOINT_DIR / f"{condition}_s{seed}.pt"


def completed_conditions(seed: int) -> set[str]:
    if not DEVELOPMENT_RESULTS.exists():
        return set()
    with DEVELOPMENT_RESULTS.open(newline="") as stream:
        return {row["condition"] for row in csv.DictReader(stream)
                if int(row["seed"]) == seed}


def append_result(row: dict[str, object]) -> None:
    exists = DEVELOPMENT_RESULTS.exists()
    with DEVELOPMENT_RESULTS.open("a", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=RESULT_FIELDS)
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def train_or_resume(*, seed, role, condition, architecture, prior_mode, prior,
                    initial_state, teacher, train_records, validation_loader,
                    device, epochs, batch_size, run_seed, resume):
    model = build_model(role, prior=prior, pretrained=initial_state is None)
    if initial_state is not None:
        model.load_state_dict(initial_state)
    model.to(device)
    path = checkpoint_path(seed, condition)
    done = condition in completed_conditions(seed)
    if resume and done and path.exists():
        payload = torch.load(path, map_location=device, weights_only=True)
        model.load_state_dict(payload["state_dict"])
        metrics = evaluate(model, validation_loader, device)
        print(f"[{condition}] resumed val_auc={metrics['auc']:.4f}", flush=True)
        return model, FitResult(-1, metrics, 0.0)
    if done:
        raise RuntimeError(f"Result for {condition}, seed {seed} exists; use --resume.")
    result = fit(model, condition="teacher" if role.endswith("teacher") else condition,
                 teacher=teacher, train_records=train_records,
                 validation_loader=validation_loader, device=device, epochs=epochs,
                 batch_size=batch_size, run_seed=run_seed, tag=condition)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(),
                "metadata": {"seed": seed, "condition": condition,
                             "prior_mode": prior_mode, "fit_result": asdict(result)}}, path)
    append_result({
        "seed": seed, "role": role, "condition": condition,
        "architecture": architecture, "prior_mode": prior_mode, "epochs": epochs,
        "best_epoch": result.best_epoch, "val_auc": result.metrics["auc"],
        "val_accuracy": result.metrics["accuracy"], "val_f1": result.metrics["f1"],
        "val_recall": result.metrics["recall"], "parameters": count_parameters(model),
        "minutes": result.minutes,
    })
    print(f"[{condition}] COMPLETE best_epoch={result.best_epoch} "
          f"val_auc={result.metrics['auc']:.4f} minutes={result.minutes:.1f}", flush=True)
    return model, result


def run_data_smoke(seed: int, batch_size: int) -> None:
    records = build_records()
    train_records, validation_records = make_split(records, seed)
    train_batch = next(iter(make_loader(train_records, train=True,
                                        batch_size=batch_size, seed=seed)))
    val_batch = next(iter(make_loader(validation_records, train=False,
                                      batch_size=batch_size, seed=seed)))
    counts = {label: sum(int(r["label"]) == label for r in train_records) for label in (0, 1)}
    print(f"Data smoke passed | total={len(records)} train={len(train_records)} "
          f"val={len(validation_records)} train_classes={counts} "
          f"train_batch={tuple(train_batch[0].shape)} val_batch={tuple(val_batch[0].shape)}",
          flush=True)


def run_development(*, seed, epochs, batch_size, prior_mode, teacher_gap, resume) -> None:
    device = preferred_device()
    if device.type == "cpu":
        raise RuntimeError("Development training requires MPS/CUDA; run outside the sandbox.")
    records = build_records()
    train_records, validation_records = make_split(records, seed)
    prior = class_prior(train_records, prior_mode)
    validation_loader = make_loader(validation_records, train=False,
                                    batch_size=batch_size, seed=seed)
    print(f"KED DEVELOPMENT | device={device} seed={seed} train={len(train_records)} "
          f"validation={len(validation_records)} test=UNTOUCHED prior={prior_mode}:{prior} "
          f"epochs={epochs} batch={batch_size}", flush=True)

    common = dict(seed=seed, prior_mode=prior_mode, prior=prior,
                  train_records=train_records, validation_loader=validation_loader,
                  device=device, epochs=epochs, batch_size=batch_size, resume=resume)
    ordinary_teacher, ordinary_result = train_or_resume(
        role="ordinary_teacher", condition="ordinary_teacher", architecture="resnet34",
        initial_state=None, teacher=None, run_seed=seed + 10, **common)
    type_m_teacher, type_m_result = train_or_resume(
        role="type_m_teacher", condition="type_m_teacher", architecture="type_m_resnet34",
        initial_state=None, teacher=None, run_seed=seed + 20, **common)
    gap = ordinary_result.metrics["auc"] - type_m_result.metrics["auc"]
    print(f"TEACHER GATE | ordinary={ordinary_result.metrics['auc']:.4f} "
          f"type_m={type_m_result.metrics['auc']:.4f} gap={gap:+.4f} "
          f"allowed={teacher_gap:.4f}", flush=True)
    if gap > teacher_gap:
        raise RuntimeError("Teacher gate failed; student training intentionally stopped.")
    freeze_module(ordinary_teacher)
    freeze_module(type_m_teacher)

    set_seed(seed + 1000)
    ordinary_initial = deepcopy(build_model("ordinary_student", prior=prior,
                                             pretrained=True).state_dict())
    set_seed(seed + 2000)
    type_m_initial = deepcopy(build_model("type_m_student", prior=prior,
                                           pretrained=True).state_dict())
    jobs = (
        ("ordinary_supervised", None, ordinary_initial, "ordinary_student", "resnet18", seed + 3000),
        ("ordinary_kd", ordinary_teacher, ordinary_initial, "ordinary_student", "resnet18", seed + 3000),
        ("type_m_supervised", None, type_m_initial, "type_m_student", "type_m_resnet18", seed + 4000),
        ("type_m_prediction_only", type_m_teacher, type_m_initial, "type_m_student", "type_m_resnet18", seed + 4000),
        ("type_m_ked", type_m_teacher, type_m_initial, "type_m_student", "type_m_resnet18", seed + 4000),
        ("type_m_explanation_only", type_m_teacher, type_m_initial, "type_m_student", "type_m_resnet18", seed + 4000),
    )
    for condition, teacher, initial, role, architecture, run_seed in jobs:
        train_or_resume(role=role, condition=condition, architecture=architecture,
                        initial_state=initial, teacher=teacher, run_seed=run_seed, **common)
    print(f"DEVELOPMENT COMPLETE | validation-only results={DEVELOPMENT_RESULTS}", flush=True)


def parse_grid(text: str) -> list[tuple[float, float]]:
    """Parse a ``lambda:T`` grid such as ``0.7:10,0.2:4`` (tau is tied to T)."""

    cells = []
    for token in text.split(","):
        weight, _, temperature = token.strip().partition(":")
        if not temperature:
            raise ValueError(f"Grid cell {token!r} must have the form lambda:T.")
        cells.append((float(weight), float(temperature)))
    return cells


def completed_cells(seed: int) -> set[tuple[str, str, str, str]]:
    if not SWEEP_RESULTS.exists():
        return set()
    with SWEEP_RESULTS.open(newline="") as stream:
        return {(row["condition"], row["temperature"], row["teacher_weight"],
                 row["explanation_share"])
                for row in csv.DictReader(stream) if int(row["seed"]) == seed}


def run_sweep(*, seed, epochs, batch_size, prior_mode, grid, mu, condition) -> None:
    """Retrain one Type-M student across a lambda/T grid, reusing the frozen teacher.

    The teacher is loaded from the development run rather than retrained, and the
    student starts from the same initial weights as the development protocol, so a
    cell at the paper defaults reproduces the corresponding development result.
    """

    device = preferred_device()
    if device.type == "cpu":
        raise RuntimeError("Sweep training requires MPS/CUDA; run outside the sandbox.")
    records = build_records()
    train_records, validation_records = make_split(records, seed)
    prior = class_prior(train_records, prior_mode)
    validation_loader = make_loader(validation_records, train=False,
                                    batch_size=batch_size, seed=seed)

    teacher_checkpoint = checkpoint_path(seed, "type_m_teacher")
    if not teacher_checkpoint.exists():
        raise RuntimeError(f"Missing frozen teacher {teacher_checkpoint}; "
                           "run --development for this seed first.")
    teacher = build_model("type_m_teacher", prior=prior, pretrained=False)
    teacher.load_state_dict(
        torch.load(teacher_checkpoint, map_location=device, weights_only=True)["state_dict"])
    freeze_module(teacher.to(device))
    teacher_auc = evaluate(teacher, validation_loader, device)["auc"]

    set_seed(seed + 2000)
    initial_state = deepcopy(build_model("type_m_student", prior=prior,
                                          pretrained=True).state_dict())
    done = completed_cells(seed)
    print(f"KED SWEEP | device={device} seed={seed} condition={condition} "
          f"teacher_val_auc={teacher_auc:.4f} train={len(train_records)} "
          f"validation={len(validation_records)} test=UNTOUCHED cells={len(grid)} "
          f"already_done={len(done)}", flush=True)

    for teacher_weight, temperature in grid:
        hyper = Hyper(temperature=temperature, explanation_temperature=temperature,
                      teacher_weight=teacher_weight, explanation_share=mu)
        key = (condition, f"{temperature}", f"{teacher_weight}",
               f"{hyper.mu_for(condition)}")
        if key in done:
            print(f"[{condition} {hyper.tag()}] already recorded; skipping.", flush=True)
            continue
        model = build_model("type_m_student", prior=prior, pretrained=False)
        model.load_state_dict(initial_state)
        result = fit(model, condition=condition, teacher=teacher,
                     train_records=train_records, validation_loader=validation_loader,
                     device=device, epochs=epochs, batch_size=batch_size,
                     run_seed=seed + 4000, tag=f"{condition} {hyper.tag()}", hyper=hyper)
        SWEEP_CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": model.state_dict(),
                    "metadata": {"seed": seed, "condition": condition,
                                 "prior_mode": prior_mode, "hyper": asdict(hyper),
                                 "fit_result": asdict(result)}},
                   SWEEP_CHECKPOINT_DIR / f"{condition}_{hyper.tag()}_s{seed}.pt")
        exists = SWEEP_RESULTS.exists()
        with SWEEP_RESULTS.open("a", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=SWEEP_FIELDS)
            if not exists:
                writer.writeheader()
            writer.writerow({
                "seed": seed, "condition": condition, "temperature": temperature,
                "explanation_temperature": temperature, "teacher_weight": teacher_weight,
                "explanation_share": hyper.mu_for(condition), "epochs": epochs,
                "best_epoch": result.best_epoch, "val_auc": result.metrics["auc"],
                "val_accuracy": result.metrics["accuracy"], "val_f1": result.metrics["f1"],
                "val_recall": result.metrics["recall"], "minutes": result.minutes,
            })
        print(f"[{condition} {hyper.tag()}] COMPLETE best_epoch={result.best_epoch} "
              f"val_auc={result.metrics['auc']:.4f} minutes={result.minutes:.1f}", flush=True)
    print(f"SWEEP COMPLETE | validation-only results={SWEEP_RESULTS}", flush=True)


def run_synthetic_smoke(steps: int, seed: int) -> None:
    set_seed(seed)
    device = preferred_device()
    targets = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1], device=device)
    images = torch.empty(8, 3, 32, 32, device=device)
    images[:4].fill_(-1.0); images[4:].fill_(1.0)
    images.add_((torch.randn(images.shape, generator=torch.Generator().manual_seed(seed + 1)) * 0.03).to(device))
    teacher = TypeMResNet("resnet18", branch_width=8, pretrained=False).to(device)
    student = TypeMResNet("resnet18", branch_width=8, pretrained=False).to(device)
    optimizer = torch.optim.Adam(teacher.parameters(), lr=3e-3)
    for _ in range(max(20, steps // 2)):
        optimizer.zero_grad(set_to_none=True)
        loss = F.cross_entropy(teacher(images).final_logits, targets)
        loss.backward(); optimizer.step()
    teacher.zero_grad(set_to_none=True); freeze_module(teacher)
    optimizer = torch.optim.Adam(student.parameters(), lr=3e-3)
    initial = None
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        with torch.no_grad(): teacher_output = teacher(images)
        output = student(images)
        loss = ked_loss(output, teacher_output, targets, temperature=4,
                        explanation_temperature=4, teacher_weight=.5,
                        explanation_share=.5).total
        if initial is None: initial = float(loss.detach().cpu())
        loss.backward(); optimizer.step()
    student.eval()
    with torch.inference_mode():
        output = student(images)
        final = float(ked_loss(output, teacher(images), targets, temperature=4,
                               explanation_temperature=4, teacher_weight=.5,
                               explanation_share=.5).total.cpu())
        accuracy = float((output.final_logits.argmax(-1) == targets).float().mean().cpu())
    if initial is None or final >= initial or accuracy < 1 or any(p.grad is not None for p in teacher.parameters()):
        raise RuntimeError(f"Synthetic smoke failed: loss={initial}->{final}, accuracy={accuracy}")
    print(f"KED synthetic smoke passed | device={device} loss={initial:.6f}->{final:.6f} "
          f"accuracy={accuracy:.3f}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--data-smoke", action="store_true")
    mode.add_argument("--development", action="store_true")
    mode.add_argument("--sweep", action="store_true")
    parser.add_argument("--seed", type=int, default=31415)
    parser.add_argument("--steps", type=int, default=80)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--prior", choices=("uniform", "empirical"), default="uniform")
    parser.add_argument("--teacher-gap", type=float, default=0.05)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--grid", default="0.7:10,0.2:10,0.2:4,0.7:4,0.4:2",
                        help="Sweep cells as lambda:T, comma separated (tau is tied to T).")
    parser.add_argument("--mu", type=float, default=0.7,
                        help="Explanation share for sweep runs.")
    parser.add_argument("--condition", default="type_m_ked",
                        choices=sorted(CONDITION_MU), help="Sweep condition.")
    args = parser.parse_args()
    if args.smoke:
        run_synthetic_smoke(args.steps, args.seed)
    elif args.data_smoke:
        run_data_smoke(args.seed, args.batch_size)
    elif args.sweep:
        run_sweep(seed=args.seed, epochs=args.epochs, batch_size=args.batch_size,
                  prior_mode=args.prior, grid=parse_grid(args.grid), mu=args.mu,
                  condition=args.condition)
    else:
        run_development(seed=args.seed, epochs=args.epochs, batch_size=args.batch_size,
                        prior_mode=args.prior, teacher_gap=args.teacher_gap, resume=args.resume)


if __name__ == "__main__":
    main()
