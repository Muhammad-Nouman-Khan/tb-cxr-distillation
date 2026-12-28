"""Fast unit tests for the KED model, aggregation rule, and loss."""

from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import torch.nn.functional as F

from ked_tb_core import (
    KEDOutput,
    TypeMResNet,
    aggregate_branch_logits,
    build_ordinary_resnet,
    classical_kd_loss,
    count_parameters,
    freeze_module,
    ked_loss,
    temperature_kl,
)


class AggregationTests(unittest.TestCase):
    def test_matches_manual_product_prior_rule(self) -> None:
        logits = torch.tensor(
            [[[1.0, -0.5], [0.2, 0.8], [-0.4, 0.3], [0.7, -0.1]]]
        )
        prior = torch.tensor([0.7, 0.3])
        actual = aggregate_branch_logits(logits, prior).softmax(dim=-1)

        branch_probabilities = logits.softmax(dim=-1)
        unnormalised = branch_probabilities.prod(dim=1) / prior.pow(3)
        expected = unnormalised / unnormalised.sum(dim=-1, keepdim=True)
        torch.testing.assert_close(actual, expected)

    def test_uniform_prior_reduces_to_summed_logits(self) -> None:
        generator = torch.Generator().manual_seed(7)
        logits = torch.randn(5, 4, 2, generator=generator)
        actual = aggregate_branch_logits(logits, [0.5, 0.5]).softmax(dim=-1)
        expected = logits.sum(dim=1).softmax(dim=-1)
        torch.testing.assert_close(actual, expected)

    def test_all_distributions_are_normalised(self) -> None:
        logits = torch.randn(3, 4, 2)
        branch_probabilities = logits.softmax(dim=-1)
        final_probabilities = aggregate_branch_logits(
            logits, [0.45, 0.55]
        ).softmax(dim=-1)
        torch.testing.assert_close(
            branch_probabilities.sum(dim=-1), torch.ones(3, 4)
        )
        torch.testing.assert_close(final_probabilities.sum(dim=-1), torch.ones(3))

    def test_rejects_invalid_prior(self) -> None:
        logits = torch.zeros(2, 4, 2)
        with self.assertRaises(ValueError):
            aggregate_branch_logits(logits, [1.0, 0.0])

    def test_aggregation_is_invariant_to_branch_logit_offsets(self) -> None:
        """Only branch distributions, not arbitrary logit offsets, may matter."""
        logits = torch.randn(3, 4, 2)
        offsets = torch.randn(3, 4, 1) * 100
        original = aggregate_branch_logits(logits, [0.45, 0.55]).softmax(dim=-1)
        shifted = aggregate_branch_logits(logits + offsets, [0.45, 0.55]).softmax(dim=-1)
        torch.testing.assert_close(original, shifted)


class ArchitectureTests(unittest.TestCase):
    def test_type_m_shapes(self) -> None:
        model = TypeMResNet(
            "resnet18",
            num_superfeatures=4,
            branch_width=16,
            pretrained=False,
        ).eval()
        with torch.inference_mode():
            output = model(torch.randn(2, 3, 64, 64))
        self.assertEqual(tuple(output.final_logits.shape), (2, 2))
        self.assertEqual(tuple(output.branch_logits.shape), (2, 4, 2))

    def test_tb_widths_match_ordinary_model_sizes(self) -> None:
        expected = {
            "resnet18": (236, 11_177_538, 11_280_680),
            "resnet34": (248, 21_285_698, 21_973_000),
        }
        for architecture, (width, ordinary_count, type_m_count) in expected.items():
            with self.subTest(architecture=architecture):
                ordinary = build_ordinary_resnet(architecture, pretrained=False)
                type_m = TypeMResNet(
                    architecture,
                    branch_width=width,
                    pretrained=False,
                )
                self.assertEqual(count_parameters(ordinary), ordinary_count)
                self.assertEqual(count_parameters(type_m), type_m_count)
                self.assertLess(abs(type_m_count / ordinary_count - 1), 0.04)

    def test_branch_permutation_preserves_final_prediction(self) -> None:
        logits = torch.randn(3, 4, 2)
        permutation = torch.tensor([2, 0, 3, 1])
        original = aggregate_branch_logits(logits, [0.45, 0.55])
        permuted = aggregate_branch_logits(logits[:, permutation], [0.45, 0.55])
        torch.testing.assert_close(original, permuted)

    def test_checkpoint_round_trip_preserves_predictions(self) -> None:
        model = TypeMResNet(
            "resnet18",
            num_superfeatures=4,
            branch_width=8,
            pretrained=False,
        ).eval()
        x = torch.randn(2, 3, 32, 32)
        with torch.inference_mode():
            expected = model(x)

        with TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "type_m.pt"
            torch.save(model.state_dict(), checkpoint)
            restored = TypeMResNet(
                "resnet18",
                num_superfeatures=4,
                branch_width=8,
                pretrained=False,
            ).eval()
            restored.load_state_dict(torch.load(checkpoint, weights_only=True))
            with torch.inference_mode():
                actual = restored(x)

        torch.testing.assert_close(actual.final_logits, expected.final_logits)
        torch.testing.assert_close(actual.branch_logits, expected.branch_logits)


class LossTests(unittest.TestCase):
    def test_identical_logits_have_zero_kl(self) -> None:
        logits = torch.tensor([[1.0, -1.0], [0.5, 0.2]])
        # Floating-point KL can have a tiny positive residual after the T^2 scale.
        self.assertLess(abs(temperature_kl(logits, logits, 10.0).item()), 1e-5)

    def test_classical_kd_uses_paper_lambda_convention(self) -> None:
        student = torch.tensor([[0.4, -0.1], [-0.2, 0.7]])
        teacher = torch.tensor([[0.1, 0.6], [0.8, -0.3]])
        targets = torch.tensor([0, 1])
        weight = 0.7
        result = classical_kd_loss(
            student,
            teacher,
            targets,
            temperature=10.0,
            teacher_weight=weight,
        )
        expected = (1 - weight) * result.hard + weight * result.final_kd
        torch.testing.assert_close(result.total, expected)

    def test_explanation_branch_count_must_match(self) -> None:
        student = KEDOutput(torch.randn(2, 2), torch.randn(2, 4, 2))
        teacher = KEDOutput(torch.randn(2, 2), torch.randn(2, 3, 2))
        with self.assertRaises(ValueError):
            ked_loss(student, teacher, torch.tensor([0, 1]))

    def test_explanation_kl_is_mean_over_branches(self) -> None:
        student_branches = torch.tensor(
            [[[1.0, 0.0], [0.0, 1.0]], [[0.2, 0.8], [0.7, 0.3]]]
        )
        teacher_branches = torch.tensor(
            [[[0.0, 1.0], [1.0, 0.0]], [[0.9, 0.1], [0.1, 0.9]]]
        )
        student = KEDOutput(torch.zeros(2, 2), student_branches)
        teacher = KEDOutput(torch.zeros(2, 2), teacher_branches)
        breakdown = ked_loss(
            student,
            teacher,
            torch.tensor([0, 1]),
            teacher_weight=1.0,
            explanation_share=1.0,
        )
        per_branch = []
        for branch in range(2):
            per_branch.append(
                temperature_kl(
                    student_branches[:, branch],
                    teacher_branches[:, branch],
                    10.0,
                )
            )
        torch.testing.assert_close(breakdown.explanation, torch.stack(per_branch).mean())
        torch.testing.assert_close(breakdown.total, breakdown.explanation)

    def test_mu_zero_is_prediction_only(self) -> None:
        student_final = torch.tensor([[0.4, -0.1]], requires_grad=True)
        student_branches = torch.randn(1, 4, 2, requires_grad=True)
        student = KEDOutput(student_final, student_branches)
        teacher_a = KEDOutput(torch.tensor([[0.1, 0.6]]), torch.randn(1, 4, 2))
        teacher_b = KEDOutput(teacher_a.final_logits, torch.randn(1, 4, 2) * 50)
        target = torch.tensor([1])
        loss_a = ked_loss(student, teacher_a, target, explanation_share=0.0)
        loss_b = ked_loss(student, teacher_b, target, explanation_share=0.0)
        torch.testing.assert_close(loss_a.total, loss_b.total)

    def test_mu_one_is_explanation_only(self) -> None:
        student = KEDOutput(
            torch.randn(2, 2, requires_grad=True),
            torch.randn(2, 4, 2, requires_grad=True),
        )
        teacher_a = KEDOutput(torch.randn(2, 2), torch.randn(2, 4, 2))
        teacher_b = KEDOutput(torch.randn(2, 2) * 50, teacher_a.branch_logits)
        targets = torch.tensor([0, 1])
        loss_a = ked_loss(
            student,
            teacher_a,
            targets,
            teacher_weight=1.0,
            explanation_share=1.0,
        )
        loss_b = ked_loss(
            student,
            teacher_b,
            targets,
            teacher_weight=1.0,
            explanation_share=1.0,
        )
        torch.testing.assert_close(loss_a.total, loss_b.total)

    def test_hard_loss_responds_to_target(self) -> None:
        student = KEDOutput(
            torch.tensor([[8.0, -8.0]]),
            torch.zeros(1, 4, 2),
        )
        teacher = KEDOutput(torch.zeros(1, 2), torch.zeros(1, 4, 2))
        correct = ked_loss(student, teacher, torch.tensor([0]))
        incorrect = ked_loss(student, teacher, torch.tensor([1]))
        self.assertLess(correct.hard.item(), incorrect.hard.item())

    def test_extreme_logits_produce_finite_losses(self) -> None:
        student = KEDOutput(
            torch.tensor([[1e4, -1e4], [-1e4, 1e4]], requires_grad=True),
            torch.tensor(
                [[[1e4, -1e4]] * 4, [[-1e4, 1e4]] * 4],
                requires_grad=True,
            ),
        )
        teacher = KEDOutput(-student.final_logits.detach(), -student.branch_logits.detach())
        breakdown = ked_loss(student, teacher, torch.tensor([0, 1]))
        self.assertTrue(torch.isfinite(breakdown.total))
        self.assertTrue(torch.isfinite(breakdown.hard))
        self.assertTrue(torch.isfinite(breakdown.final_kd))
        self.assertTrue(torch.isfinite(breakdown.explanation))

    def test_teacher_is_detached_but_student_receives_gradients(self) -> None:
        student_final = torch.randn(2, 2, requires_grad=True)
        student_branches = torch.randn(2, 4, 2, requires_grad=True)
        teacher_final = torch.randn(2, 2, requires_grad=True)
        teacher_branches = torch.randn(2, 4, 2, requires_grad=True)
        loss = ked_loss(
            KEDOutput(student_final, student_branches),
            KEDOutput(teacher_final, teacher_branches),
            torch.tensor([0, 1]),
        )
        loss.total.backward()
        self.assertIsNotNone(student_final.grad)
        self.assertIsNotNone(student_branches.grad)
        self.assertIsNone(teacher_final.grad)
        self.assertIsNone(teacher_branches.grad)

    def test_freeze_module_sets_eval_and_disables_gradients(self) -> None:
        module = torch.nn.Sequential(torch.nn.Linear(2, 2), torch.nn.Dropout())
        freeze_module(module)
        self.assertFalse(module.training)
        self.assertTrue(all(not parameter.requires_grad for parameter in module.parameters()))


if __name__ == "__main__":
    unittest.main()
