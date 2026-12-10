"""Float64 derivative, invariance, SPD, and curriculum tests for discrete rods."""
from __future__ import annotations

from dataclasses import fields
import math
import unittest

import torch

from nedo.physics.rod import (
    DT_CHOICES,
    RodCurriculumSampler,
    RodSystem,
    bend_energy_grad_hessian,
    hinge_rest_geometry,
    rod_metrics,
    stretch_energy_grad_hessian,
    sym3_to_matrix,
    vertex_energy_grad_hessian,
)


def _finite_difference_gradient(function, x: torch.Tensor, eps: float = 1.0e-6) -> torch.Tensor:
    result = torch.zeros_like(x)
    for vertex in range(x.shape[0]):
        for axis in range(3):
            plus = x.clone()
            minus = x.clone()
            plus[vertex, axis] += eps
            minus[vertex, axis] -= eps
            result[vertex, axis] = (function(plus)[0] - function(minus)[0]) / (2.0 * eps)
    return result


def _finite_difference_diagonal(function, x: torch.Tensor, eps: float = 1.0e-5) -> torch.Tensor:
    result = torch.zeros((x.shape[0], 3, 3), dtype=x.dtype, device=x.device)
    for vertex in range(x.shape[0]):
        for axis in range(3):
            plus = x.clone()
            minus = x.clone()
            plus[vertex, axis] += eps
            minus[vertex, axis] -= eps
            gradient_plus = function(plus)[1][vertex]
            gradient_minus = function(minus)[1][vertex]
            result[vertex, :, axis] = (gradient_plus - gradient_minus) / (2.0 * eps)
    return result


def _rotation_matrix() -> torch.Tensor:
    axis = torch.tensor([0.3, -0.7, 0.5], dtype=torch.float64)
    axis /= axis.norm()
    angle = 0.83
    cross = torch.tensor(
        [[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]],
        dtype=torch.float64,
    )
    identity = torch.eye(3, dtype=torch.float64)
    return identity + math.sin(angle) * cross + (1.0 - math.cos(angle)) * (cross @ cross)


class TestRodDerivatives(unittest.TestCase):
    def setUp(self) -> None:
        self.rest = torch.tensor(
            [
                [0.0, 0.0, 0.0],
                [0.20, -0.03, 0.01],
                [0.45, -0.08, 0.00],
                [0.70, -0.04, -0.02],
                [1.00, 0.00, 0.00],
            ],
            dtype=torch.float64,
        )
        self.edges = torch.tensor([[0, 1], [1, 2], [2, 3], [3, 4]], dtype=torch.int64)
        self.hinges = torch.tensor([[0, 1, 2], [1, 2, 3], [2, 3, 4]], dtype=torch.int64)
        i, j = self.edges.unbind(dim=1)
        self.rest_lengths = torch.linalg.vector_norm(self.rest[j] - self.rest[i], dim=-1)
        self.hinge_lengths, self.rest_curvature = hinge_rest_geometry(self.rest, self.hinges)
        self.stretch_stiffness = torch.tensor([2.0, 3.5, 1.7, 4.2], dtype=torch.float64)
        self.bend_stiffness = torch.tensor([0.7, 1.1, 1.4], dtype=torch.float64)
        perturbation = torch.tensor(
            [
                [0.002, -0.001, 0.003],
                [-0.003, 0.004, 0.001],
                [0.001, 0.002, -0.004],
                [0.004, -0.003, 0.002],
                [-0.002, 0.001, 0.003],
            ],
            dtype=torch.float64,
        )
        # Scaling about the origin increases every edge length and hinge
        # curvature, so no SPD projection is active in the exact FD checks.
        self.x = 1.30 * self.rest + perturbation

    def _stretch(self, positions: torch.Tensor):
        return stretch_energy_grad_hessian(
            positions, self.edges, self.rest_lengths, self.stretch_stiffness
        )

    def _bend(self, positions: torch.Tensor):
        return bend_energy_grad_hessian(
            positions,
            self.hinges,
            self.hinge_lengths,
            self.bend_stiffness,
            rest_curvature=self.rest_curvature,
        )

    def test_stretch_gradient_full_coordinate_fd(self) -> None:
        _, gradient, _ = self._stretch(self.x)
        reference = _finite_difference_gradient(self._stretch, self.x)
        relative_error = (gradient - reference).norm() / reference.norm().clamp_min(1.0e-14)
        self.assertLess(float(relative_error), 1.0e-6)

    def test_bend_gradient_full_coordinate_fd(self) -> None:
        _, gradient, _ = self._bend(self.x)
        reference = _finite_difference_gradient(self._bend, self.x)
        relative_error = (gradient - reference).norm() / reference.norm().clamp_min(1.0e-14)
        self.assertLess(float(relative_error), 1.0e-6)

    def test_default_bending_matches_specified_squared_hinge(self) -> None:
        a, b, c = self.hinges.unbind(dim=1)
        lab, lbc = self.hinge_lengths.unbind(dim=1)
        q = (self.x[b] - self.x[a]) / lab[:, None] - (self.x[c] - self.x[b]) / lbc[:, None]
        expected = (0.5 * self.bend_stiffness / (0.5 * (lab + lbc)) * q.square().sum(dim=1)).sum()
        energy, _, _ = bend_energy_grad_hessian(
            self.x, self.hinges, self.hinge_lengths, self.bend_stiffness
        )
        torch.testing.assert_close(energy, expected, rtol=1.0e-13, atol=1.0e-13)

    def test_exact_diagonal_hessian_fd_at_well_conditioned_state(self) -> None:
        # Confirm that the test state is on the unprojected branch everywhere.
        i, j = self.edges.unbind(dim=1)
        current_lengths = torch.linalg.vector_norm(self.x[j] - self.x[i], dim=-1)
        self.assertTrue(bool((current_lengths > self.rest_lengths).all()))
        a, b, c = self.hinges.unbind(dim=1)
        lab, lbc = self.hinge_lengths.unbind(dim=1)
        q = (self.x[b] - self.x[a]) / lab[:, None] - (self.x[c] - self.x[b]) / lbc[:, None]
        self.assertTrue(bool((torch.linalg.vector_norm(q, dim=-1) > self.rest_curvature).all()))

        for name, function in (("stretch", self._stretch), ("bend", self._bend)):
            with self.subTest(term=name):
                _, _, hess6 = function(self.x)
                blocks = sym3_to_matrix(hess6)
                reference = _finite_difference_diagonal(function, self.x)
                relative_error = (blocks - reference).norm() / reference.norm().clamp_min(1.0e-14)
                self.assertLess(float(relative_error), 1.0e-5)
                self.assertTrue(bool((torch.linalg.eigvalsh(blocks) > 0.0).all()))

    def test_projected_hessian_strictly_spd_when_compressed_and_collapsed(self) -> None:
        rest = torch.zeros((7, 3), dtype=torch.float64)
        rest[:, 0] = torch.linspace(0.0, 1.8, 7, dtype=torch.float64)
        edges = torch.stack((torch.arange(6), torch.arange(1, 7)), dim=1)
        lengths = torch.full((6,), 0.3, dtype=torch.float64)
        x = 0.20 * rest
        x[1::2, 1] = 0.08
        x[::2, 2] = -0.04
        # Exact collapse exercises the defined zero subgradient and SPD floor.
        x[3] = x[2]
        energy, gradient, hess6 = stretch_energy_grad_hessian(x, edges, lengths, 3.0)
        self.assertTrue(torch.isfinite(energy))
        self.assertTrue(torch.isfinite(gradient).all())
        self.assertTrue(torch.isfinite(hess6).all())
        eigenvalues = torch.linalg.eigvalsh(sym3_to_matrix(hess6))
        self.assertGreater(float(eigenvalues.min()), 0.0)

    def test_se3_zero_rest_energy_and_gradient_and_equivariance(self) -> None:
        rotation = _rotation_matrix()
        translation = torch.tensor([1.2, -0.4, 2.3], dtype=torch.float64)

        for name, function in (("stretch", self._stretch), ("bend", self._bend)):
            with self.subTest(term=name, state="rest"):
                rest_energy, rest_gradient, _ = function(self.rest)
                moved_energy, moved_gradient, _ = function(self.rest @ rotation.T + translation)
                self.assertLess(abs(float(rest_energy)), 1.0e-24)
                self.assertLess(abs(float(moved_energy)), 1.0e-24)
                self.assertLess(float(rest_gradient.abs().max()), 1.0e-12)
                self.assertLess(float(moved_gradient.abs().max()), 1.0e-12)

            with self.subTest(term=name, state="deformed"):
                energy, gradient, _ = function(self.x)
                moved_energy, moved_gradient, _ = function(self.x @ rotation.T + translation)
                torch.testing.assert_close(moved_energy, energy, rtol=1.0e-12, atol=1.0e-12)
                torch.testing.assert_close(moved_gradient, gradient @ rotation.T, rtol=1.0e-11, atol=1.0e-11)

    def test_inertia_gravity_and_cubic_ground_fd(self) -> None:
        x = torch.tensor(
            [[0.1, -0.01, 0.2], [-0.2, -0.03, 0.1], [0.3, -0.02, -0.1]],
            dtype=torch.float64,
        )
        inertial = x + torch.tensor([0.02, 0.03, -0.01], dtype=torch.float64)
        mass = torch.tensor([0.4, 0.7, 1.1], dtype=torch.float64)

        def evaluate(positions):
            return vertex_energy_grad_hessian(
                positions,
                inertial,
                mass,
                1.0 / 60.0,
                gravity=9.81,
                ground_k=500.0,
                ground_y=0.0,
                ground_radius=0.005,
            )

        _, gradient, hess6 = evaluate(x)
        reference = _finite_difference_gradient(evaluate, x)
        relative_error = (gradient - reference).norm() / reference.norm().clamp_min(1.0e-14)
        self.assertLess(float(relative_error), 1.0e-6)
        self.assertTrue(bool((torch.linalg.eigvalsh(sym3_to_matrix(hess6)) > 0.0).all()))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
    def test_cpu_cuda_derivatives_agree(self) -> None:
        for name, function in (("stretch", self._stretch), ("bend", self._bend)):
            with self.subTest(term=name):
                cpu_result = function(self.x)
                if name == "stretch":
                    gpu_result = stretch_energy_grad_hessian(
                        self.x.cuda(),
                        self.edges.cuda(),
                        self.rest_lengths.cuda(),
                        self.stretch_stiffness.cuda(),
                    )
                else:
                    gpu_result = bend_energy_grad_hessian(
                        self.x.cuda(),
                        self.hinges.cuda(),
                        self.hinge_lengths.cuda(),
                        self.bend_stiffness.cuda(),
                        rest_curvature=self.rest_curvature.cuda(),
                    )
                for cpu, gpu in zip(cpu_result, gpu_result):
                    torch.testing.assert_close(gpu.cpu(), cpu, rtol=1.0e-9, atol=1.0e-9)


class TestRodCurriculum(unittest.TestCase):
    def test_all_regimes_generate_finite_valid_systems(self) -> None:
        sampler = RodCurriculumSampler(seed=123)
        for regime in sampler.regimes:
            for _ in range(2):
                with self.subTest(regime=regime):
                    sample = sampler.sample(dtype=torch.float64, regime=regime)
                    self.assertEqual(sample.regime, regime)
                    self.assertIn(sample.dt, DT_CHOICES)
                    self.assertGreaterEqual(sample.stiffness_ratio, 1.0e3)
                    self.assertLessEqual(sample.stiffness_ratio, 1.0e5)
                    self.assertGreater(len(sample.rest), 0)
                    self.assertGreater(len(sample.edges), 0)
                    self.assertGreater(len(sample.hinges), 0)
                    self.assertTrue(bool(sample.pinned.any()))
                    self.assertTrue(bool((sample.rest_lengths > 0.0).all()))
                    self.assertTrue(bool((sample.hinge_rest_lengths > 0.0).all()))
                    self.assertTrue(bool((sample.vertex_mass > 0.0).all()))
                    self.assertGreaterEqual(int(sample.edges.min()), 0)
                    self.assertLess(int(sample.edges.max()), len(sample.rest))
                    self.assertGreaterEqual(int(sample.hinges.min()), 0)
                    self.assertLess(int(sample.hinges.max()), len(sample.rest))

                    for field in fields(sample):
                        value = getattr(sample, field.name)
                        if isinstance(value, torch.Tensor) and value.is_floating_point():
                            self.assertTrue(torch.isfinite(value).all(), field.name)
                    self.assertTrue(math.isfinite(sample.ground_y))
                    self.assertTrue(math.isfinite(sample.ground_k))

                    system = RodSystem.from_sample(sample)
                    inertial = sample.initial_positions + sample.dt * sample.initial_velocity
                    energy, gradient, hess6 = system.eval_all(sample.initial_positions, inertial)
                    self.assertTrue(torch.isfinite(energy))
                    self.assertTrue(torch.isfinite(gradient).all())
                    self.assertTrue(torch.isfinite(hess6).all())
                    self.assertTrue(bool((torch.linalg.eigvalsh(sym3_to_matrix(hess6)) > 0.0).all()))

                    metrics = rod_metrics(sample.initial_positions, sample.edges, sample.rest_lengths)
                    self.assertEqual(set(metrics), {"stretch_p99", "max_stretch_err", "bend_energy"})
                    self.assertTrue(all(math.isfinite(value) for value in metrics.values()))

    def test_curved_sampler_rest_is_zero_elastic_energy(self) -> None:
        sampler = RodCurriculumSampler(seed=99)
        for regime in sampler.regimes:
            with self.subTest(regime=regime):
                sample = sampler.sample(dtype=torch.float64, regime=regime)
                stretch_energy, stretch_gradient, _ = stretch_energy_grad_hessian(
                    sample.rest, sample.edges, sample.rest_lengths, sample.stretch_stiffness
                )
                bend_energy, bend_gradient, _ = bend_energy_grad_hessian(
                    sample.rest,
                    sample.hinges,
                    sample.hinge_rest_lengths,
                    sample.bend_stiffness,
                    rest_curvature=sample.rest_curvature,
                )
                self.assertLess(abs(float(stretch_energy)), 1.0e-20)
                self.assertLess(abs(float(bend_energy)), 1.0e-20)
                self.assertLess(float(stretch_gradient.abs().max()), 1.0e-10)
                self.assertLess(float(bend_gradient.abs().max()), 1.0e-10)


if __name__ == "__main__":
    unittest.main()
