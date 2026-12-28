"""Core models and losses for Knowledge Explaining Distillation on TB X-rays.

The implementation follows Equations (4) and (9) of Chowdhury et al.,
"Harnessing Teacher's Explanation for Improved Knowledge Distillation".

This module deliberately contains no data loading or training side effects.  It is
small enough to map line-by-line to the theory and can be tested independently of
the expensive experiment runner.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import (
    ResNet18_Weights,
    ResNet34_Weights,
    resnet18,
    resnet34,
)
from torchvision.models.resnet import BasicBlock


SUPPORTED_RESNETS = {"resnet18": 2, "resnet34": 3}


@dataclass(frozen=True)
class KEDOutput:
    """Outputs exposed by a Type-M model.

    ``final_logits`` has shape ``[batch, classes]`` and contains the combined
    class scores. ``branch_logits`` has shape ``[batch, M, classes]`` and
    contains the explicit superfeature-level outputs before softmax.
    """

    final_logits: torch.Tensor
    branch_logits: torch.Tensor


@dataclass(frozen=True)
class LossBreakdown:
    """A differentiable total loss plus detached-friendly component tensors."""

    total: torch.Tensor
    hard: torch.Tensor
    final_kd: torch.Tensor
    explanation: torch.Tensor


def _torchvision_resnet(architecture: str, pretrained: bool) -> nn.Module:
    if architecture == "resnet18":
        weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        return resnet18(weights=weights)
    if architecture == "resnet34":
        weights = ResNet34_Weights.IMAGENET1K_V1 if pretrained else None
        return resnet34(weights=weights)
    raise ValueError(
        f"Unsupported architecture {architecture!r}; expected one of "
        f"{sorted(SUPPORTED_RESNETS)}."
    )


def _initialize_new_layers(module: nn.Module) -> None:
    """Apply torchvision-style initialization only to newly created layers."""

    for layer in module.modules():
        if isinstance(layer, nn.Conv2d):
            nn.init.kaiming_normal_(layer.weight, mode="fan_out", nonlinearity="relu")
        elif isinstance(layer, (nn.BatchNorm2d, nn.GroupNorm)):
            if layer.weight is not None:
                nn.init.constant_(layer.weight, 1)
            if layer.bias is not None:
                nn.init.constant_(layer.bias, 0)
        elif isinstance(layer, nn.Linear):
            nn.init.normal_(layer.weight, 0, 0.01)
            if layer.bias is not None:
                nn.init.constant_(layer.bias, 0)


def build_ordinary_resnet(
    architecture: str,
    *,
    num_classes: int = 2,
    pretrained: bool = True,
) -> nn.Module:
    """Build the black-box teacher/student used by supervised learning and KD."""

    model = _torchvision_resnet(architecture, pretrained=pretrained)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    _initialize_new_layers(model.fc)
    return model


def aggregate_branch_logits(
    branch_logits: torch.Tensor,
    class_prior: torch.Tensor | Sequence[float],
) -> torch.Tensor:
    """Combine branch outputs using the KED product/prior rule.

    For branch distributions p_m(y|x_m), Equation (4) is evaluated in log
    space as

        score_y = sum_m log p_m(y|x_m) - (M - 1) log p(y).

    Returning scores instead of probabilities lets callers use stable PyTorch
    cross-entropy and log-softmax operations.  Applying softmax to the returned
    tensor produces the final class distribution.
    """

    if branch_logits.ndim != 3:
        raise ValueError(
            "branch_logits must have shape [batch, superfeatures, classes], "
            f"got {tuple(branch_logits.shape)}."
        )
    _, num_superfeatures, num_classes = branch_logits.shape
    prior = torch.as_tensor(
        class_prior,
        dtype=branch_logits.dtype,
        device=branch_logits.device,
    )
    if prior.shape != (num_classes,):
        raise ValueError(
            f"class_prior must have shape [{num_classes}], got {tuple(prior.shape)}."
        )
    if not torch.isfinite(prior).all() or torch.any(prior <= 0):
        raise ValueError("Every class-prior value must be finite and strictly positive.")
    prior = prior / prior.sum()
    branch_log_probs = F.log_softmax(branch_logits, dim=-1)
    return branch_log_probs.sum(dim=1) - (num_superfeatures - 1) * prior.log()


class TypeMResNet(nn.Module):
    """Four-branch (or general Type-M) ResNet for KED.

    The ImageNet-compatible trunk ends after ``layer3``.  A new 1x1 projector
    expands its 256 channels, the channels are divided into M disjoint groups,
    and each group is processed by an independent layer4-style branch.

    Only the shared trunk can inherit ordinary ImageNet ResNet weights.  The
    projector, branches, and branch heads are new and are initialized explicitly.
    """

    def __init__(
        self,
        architecture: str,
        *,
        num_superfeatures: int = 4,
        branch_width: int,
        num_classes: int = 2,
        class_prior: Sequence[float] = (0.5, 0.5),
        pretrained: bool = True,
    ) -> None:
        super().__init__()
        if architecture not in SUPPORTED_RESNETS:
            raise ValueError(
                f"Unsupported architecture {architecture!r}; expected one of "
                f"{sorted(SUPPORTED_RESNETS)}."
            )
        if num_superfeatures < 1:
            raise ValueError("num_superfeatures must be at least 1.")
        if branch_width < 1:
            raise ValueError("branch_width must be at least 1.")
        if num_classes < 2:
            raise ValueError("num_classes must be at least 2.")

        base = _torchvision_resnet(architecture, pretrained=pretrained)
        self.architecture = architecture
        self.num_superfeatures = num_superfeatures
        self.branch_width = branch_width
        self.num_classes = num_classes

        # Shared ImageNet-compatible trunk. At 224px its output is [B, 256, 14, 14].
        self.conv1 = base.conv1
        self.bn1 = base.bn1
        self.relu = base.relu
        self.maxpool = base.maxpool
        self.layer1 = base.layer1
        self.layer2 = base.layer2
        self.layer3 = base.layer3

        projected_channels = num_superfeatures * branch_width
        self.projector = nn.Sequential(
            nn.Conv2d(256, projected_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(projected_channels),
            nn.ReLU(inplace=True),
        )
        blocks_per_branch = SUPPORTED_RESNETS[architecture]
        self.branches = nn.ModuleList(
            [
                self._make_branch(branch_width, blocks_per_branch)
                for _ in range(num_superfeatures)
            ]
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.branch_heads = nn.ModuleList(
            [nn.Linear(branch_width, num_classes) for _ in range(num_superfeatures)]
        )

        prior = torch.as_tensor(class_prior, dtype=torch.float32)
        if prior.shape != (num_classes,):
            raise ValueError(
                f"class_prior must contain {num_classes} values, got {prior.numel()}."
            )
        if not torch.isfinite(prior).all() or torch.any(prior <= 0):
            raise ValueError("Every class-prior value must be finite and strictly positive.")
        self.register_buffer("class_prior", prior / prior.sum())

        _initialize_new_layers(self.projector)
        _initialize_new_layers(self.branches)
        _initialize_new_layers(self.branch_heads)

    @staticmethod
    def _make_branch(width: int, blocks: int) -> nn.Sequential:
        # The first final-stage block downsamples 14x14 -> 7x7.  A residual
        # projection is required even though the number of channels is unchanged.
        downsample = nn.Sequential(
            nn.Conv2d(width, width, kernel_size=1, stride=2, bias=False),
            nn.BatchNorm2d(width),
        )
        layers: list[nn.Module] = [
            BasicBlock(width, width, stride=2, downsample=downsample)
        ]
        layers.extend(BasicBlock(width, width) for _ in range(1, blocks))
        return nn.Sequential(*layers)

    def set_class_prior(self, values: Sequence[float] | torch.Tensor) -> None:
        prior = torch.as_tensor(
            values,
            dtype=self.class_prior.dtype,
            device=self.class_prior.device,
        )
        if prior.shape != self.class_prior.shape:
            raise ValueError(
                f"Expected class prior with shape {tuple(self.class_prior.shape)}, "
                f"got {tuple(prior.shape)}."
            )
        if not torch.isfinite(prior).all() or torch.any(prior <= 0):
            raise ValueError("Every class-prior value must be finite and strictly positive.")
        self.class_prior.copy_(prior / prior.sum())

    def shared_features(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        return self.layer3(x)

    def forward(self, x: torch.Tensor) -> KEDOutput:
        projected = self.projector(self.shared_features(x))
        chunks = projected.split(self.branch_width, dim=1)
        if len(chunks) != self.num_superfeatures:
            raise RuntimeError(
                f"Expected {self.num_superfeatures} channel groups, got {len(chunks)}."
            )
        logits = []
        for chunk, branch, head in zip(chunks, self.branches, self.branch_heads):
            features = self.pool(branch(chunk)).flatten(1)
            logits.append(head(features))
        branch_logits = torch.stack(logits, dim=1)
        final_logits = aggregate_branch_logits(branch_logits, self.class_prior)
        return KEDOutput(final_logits=final_logits, branch_logits=branch_logits)


def temperature_kl(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    temperature: float,
) -> torch.Tensor:
    """KL(teacher || student), including the classical temperature-squared scale."""

    if temperature <= 0:
        raise ValueError("temperature must be positive.")
    if student_logits.shape != teacher_logits.shape:
        raise ValueError(
            "Teacher and student logits must have identical shapes; got "
            f"{tuple(teacher_logits.shape)} and {tuple(student_logits.shape)}."
        )
    teacher_logits = teacher_logits.detach()
    return F.kl_div(
        F.log_softmax(student_logits / temperature, dim=-1),
        F.softmax(teacher_logits / temperature, dim=-1),
        reduction="batchmean",
    ) * (temperature**2)


def classical_kd_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    targets: torch.Tensor,
    *,
    temperature: float = 10.0,
    teacher_weight: float = 0.7,
    class_weights: torch.Tensor | None = None,
) -> LossBreakdown:
    """Classical response-based KD using the paper's lambda convention."""

    if not 0 <= teacher_weight <= 1:
        raise ValueError("teacher_weight must be in [0, 1].")
    hard = F.cross_entropy(student_logits, targets, weight=class_weights)
    final_kd = temperature_kl(student_logits, teacher_logits, temperature)
    zero = hard.new_zeros(())
    total = (1 - teacher_weight) * hard + teacher_weight * final_kd
    return LossBreakdown(total=total, hard=hard, final_kd=final_kd, explanation=zero)


def ked_loss(
    student: KEDOutput,
    teacher: KEDOutput,
    targets: torch.Tensor,
    *,
    temperature: float = 10.0,
    explanation_temperature: float = 10.0,
    teacher_weight: float = 0.7,
    explanation_share: float = 0.7,
    class_weights: torch.Tensor | None = None,
) -> LossBreakdown:
    """Equation (9): hard labels + final prediction + branch explanations."""

    if not 0 <= teacher_weight <= 1:
        raise ValueError("teacher_weight must be in [0, 1].")
    if not 0 <= explanation_share <= 1:
        raise ValueError("explanation_share must be in [0, 1].")
    if student.branch_logits.shape != teacher.branch_logits.shape:
        raise ValueError(
            "KED requires corresponding teacher/student branch outputs; got "
            f"{tuple(teacher.branch_logits.shape)} and {tuple(student.branch_logits.shape)}."
        )

    hard = F.cross_entropy(student.final_logits, targets, weight=class_weights)
    final_kd = temperature_kl(
        student.final_logits,
        teacher.final_logits,
        temperature,
    )
    explanation = temperature_kl(
        student.branch_logits,
        teacher.branch_logits,
        explanation_temperature,
    ) / student.branch_logits.shape[1]
    total = (
        (1 - teacher_weight) * hard
        + teacher_weight * (1 - explanation_share) * final_kd
        + teacher_weight * explanation_share * explanation
    )
    return LossBreakdown(
        total=total,
        hard=hard,
        final_kd=final_kd,
        explanation=explanation,
    )


def freeze_module(module: nn.Module) -> nn.Module:
    """Freeze a teacher and put it in inference mode."""

    module.eval()
    for parameter in module.parameters():
        parameter.requires_grad_(False)
    return module


def count_parameters(module: nn.Module) -> int:
    return sum(parameter.numel() for parameter in module.parameters())
