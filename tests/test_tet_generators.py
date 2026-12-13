"""Unit tests for the procedural tet mesh, material field, loading regime, and curriculum generators."""
import math
import os
import time
import unittest

import numpy as np
import pytest
import torch

from nedo.config import TetMaterial
from nedo.data.tet import (
    DEFAULT_DT_CHOICES,
    GEOMETRY_KINDS,
    LOADING_REGIMES,
    MATERIAL_PATTERNS,
    MeshGeometry,
    ProceduralTetSample,
    TetCurriculumSampler,
    apply_loading_regime,
    build_crucible_tet_benchmarks,
    cuboid_beam,
    deformed_ellipsoid_or_sphere,
    generate_tet_sample,
    hollow_shell_box,
    irregular_sliver_mesh,
    l_bracket,
    lame_parameters,
    material_field,
    orient_tets,
    tet_volumes,
    validate_mesh,
)
from nedo.data.tet import geometry as generators
from nedo.model import TetModelBuilder

SEEDS = range(8)
CANTILEVER = dict(variant="cantilever", cells=(12, 3, 3), cell=0.1)
ELLIPSOID_RADII = (0.2, 0.3, 0.25)


def _geometry(kind, seed=0, **kwargs):
    return generators._GEOMETRY_FUNCTIONS[kind](np.random.default_rng(seed), **kwargs)


def _assert_valid_mesh(test, rest, tets, max_verts=None):
    rest = np.asarray(rest, dtype=np.float64)
    tets = np.asarray(tets, dtype=np.int64)
    test.assertEqual(tets.ndim, 2)
    test.assertEqual(tets.shape[1], 4)
    test.assertGreater(len(tets), 0)
    volumes = tet_volumes(rest, tets)
    test.assertTrue(bool(np.all(np.isfinite(volumes))), "non-finite rest volume")
    test.assertGreater(volumes.min(), 0.0, f"non-positive rest volume {volumes.min()!r}")
    test.assertEqual(len(np.unique(tets)), len(rest), "orphan vertices")
    test.assertGreaterEqual(tets.min(), 0)
    test.assertLess(tets.max(), len(rest))
    if max_verts is not None:
        test.assertLessEqual(len(rest), max_verts)


def _assert_valid_sample(test, sample):
    test.assertIsInstance(sample, ProceduralTetSample)
    verts, tets = len(sample.rest), len(sample.tets)
    test.assertEqual(sample.rest.dtype, torch.float32)
    test.assertEqual(sample.initial_positions.dtype, torch.float32)
    test.assertEqual(sample.tets.dtype, torch.int64)
    test.assertEqual(sample.pin_mask.dtype, torch.bool)
    test.assertEqual(tuple(sample.rest.shape), (verts, 3))
    test.assertEqual(tuple(sample.initial_positions.shape), (verts, 3))
    test.assertEqual(tuple(sample.initial_velocity.shape), (verts, 3))
    test.assertEqual(tuple(sample.pin_mask.shape), (verts,))
    for field in (sample.tet_density, sample.tet_mu, sample.tet_lam):
        test.assertEqual(field.dtype, torch.float32)
        test.assertEqual(tuple(field.shape), (tets,))
        test.assertTrue(bool(torch.isfinite(field).all()))
        test.assertGreater(float(field.min()), 0.0)
    _assert_valid_mesh(test, sample.rest.double().numpy(), sample.tets.numpy())
    pinned = sample.num_pins
    if pinned == 0:
        test.assertIsNone(sample.pin_targets)
    else:
        test.assertEqual(tuple(sample.pin_targets.shape), (pinned, 3))
    test.assertTrue(bool(torch.isfinite(sample.initial_positions).all()))
    test.assertTrue(bool(torch.isfinite(sample.initial_velocity).all()))
    test.assertTrue(sample.poisson_ratio > 0.0 and sample.poisson_ratio < 0.5)
    test.assertGreaterEqual(sample.stiffness_ratio, 1.0)
    test.assertGreaterEqual(sample.mass_ratio, 1.0)
    test.assertGreater(sample.dt, 0.0)


def _face_multiplicities(tets, num_verts):
    boundary, adjacency, faces = generators._face_table(np.asarray(tets), num_verts)
    keys = np.sort((faces[:, 0] * num_verts + faces[:, 1]) * num_verts + faces[:, 2])
    runs = np.diff(np.concatenate(([0], np.flatnonzero(np.diff(keys)) + 1, [len(keys)])))
    return int(boundary.sum()), len(adjacency), int(runs.max())


class GeometryTests(unittest.TestCase):
    def test_every_generator_produces_valid_meshes(self):
        for kind in GEOMETRY_KINDS:
            for seed in SEEDS:
                with self.subTest(kind=kind, seed=seed):
                    mesh = _geometry(kind, seed, max_verts=1200)
                    _assert_valid_mesh(self, mesh.rest, mesh.tets, max_verts=1200)
                    self.assertEqual(mesh.kind, kind)
                    self.assertEqual(len(mesh.tets) % 6, 0, "six tets per cell")
                    self.assertEqual(tuple(mesh.pin_mask.shape), (len(mesh.rest),))
                    self.assertEqual(mesh.volumes.sum(), tet_volumes(mesh.rest, mesh.tets).sum())

    def test_meshes_are_conforming(self):
        """Every face is shared by exactly two tets or lies on the boundary (no hanging nodes)."""
        for kind in GEOMETRY_KINDS:
            for seed in (0, 1):
                mesh = _geometry(kind, seed)
                boundary, adjacency, _faces = generators._face_table(mesh.tets, len(mesh.rest))
                self.assertEqual(int(boundary.sum()) + 2 * len(adjacency), 4 * len(mesh.tets), kind)
                self.assertEqual(_face_multiplicities(mesh.tets, len(mesh.rest))[2], 2, kind)

    def test_cuboid_variants_and_pins(self):
        for variant in ("cantilever", "hanging", "free_block", "two_end"):
            mesh = cuboid_beam(cells=(6, 4, 3), cell=0.1, variant=variant, grading=0.0)
            _assert_valid_mesh(self, mesh.rest, mesh.tets)
            self.assertAlmostEqual(mesh.volumes.sum(), 6 * 4 * 3 * 1e-3)
            self.assertEqual(len(mesh.rest), 7 * 5 * 4)
            x, y = mesh.rest[:, 0], mesh.rest[:, 1]
            if variant == "cantilever":
                self.assertTrue(np.array_equal(mesh.pin_mask, x == 0.0))
                self.assertEqual((mesh.long_axis, mesh.pin_axis, mesh.pin_side), (0, 0, "min"))
            elif variant == "hanging":
                self.assertTrue(np.array_equal(mesh.pin_mask, y == y.max()))
                self.assertEqual((mesh.long_axis, mesh.pin_axis, mesh.pin_side), (1, 1, "max"))
            elif variant == "two_end":
                self.assertTrue(np.array_equal(mesh.pin_mask, (x == 0.0) | (x == x.max())))
            else:
                self.assertFalse(mesh.pin_mask.any())
        # Random grading along the long axis tapers the cells but keeps the volume positive per tet.
        mesh = cuboid_beam(np.random.default_rng(0), cells=(10, 3, 3), cell=0.1, variant="cantilever", grading=0.5)
        widths = np.diff(np.unique(np.round(mesh.rest[:, 0], 12)))
        self.assertTrue(np.all(np.diff(widths) > 0))
        _assert_valid_mesh(self, mesh.rest, mesh.tets)

    def test_cuboid_respects_vertex_budget(self):
        for seed in SEEDS:
            mesh = cuboid_beam(np.random.default_rng(seed), max_verts=400)
            self.assertLessEqual(len(mesh.rest), 400)

    def test_l_bracket_is_non_convex(self):
        nx, ny, nz, thickness, h = 8, 8, 2, 3, 0.1
        mesh = l_bracket(cells=(nx, ny, nz), thickness=thickness, cell=h, mount="wall")
        _assert_valid_mesh(self, mesh.rest, mesh.tets)
        expected_cells = (thickness * ny + (nx - thickness) * thickness) * nz
        self.assertAlmostEqual(mesh.volumes.sum(), expected_cells * h**3)
        lattice = np.floor(mesh.centroids / h).astype(int)
        removed = (lattice[:, 0] >= thickness) & (lattice[:, 1] >= thickness)
        self.assertFalse(removed.any(), "tets inside the carved-out quadrant")
        self.assertEqual(len(mesh.tets), 6 * expected_cells)
        self.assertTrue(np.array_equal(mesh.pin_mask, mesh.rest[:, 0] == 0.0), "wall mount pins the x-min face")
        self.assertEqual(mesh.long_axis, 0)
        corner = np.array([thickness * h, thickness * h, 0.0])
        self.assertTrue(np.isclose(np.linalg.norm(mesh.rest - corner, axis=1).min(), 0.0), "re-entrant corner vertex")
        boundary, _adjacency, _faces = generators._face_table(mesh.tets, len(mesh.rest))
        self.assertEqual(int(boundary.sum()), 2 * (2 * (thickness * ny + (nx - thickness) * thickness) + 2 * (nx + ny) * nz))
        top = l_bracket(cells=(nx, ny, nz), thickness=thickness, cell=h, mount="top")
        self.assertTrue(np.array_equal(top.pin_mask, top.rest[:, 1] == top.rest[:, 1].max()))
        foot = l_bracket(cells=(nx, ny, nz), thickness=thickness, cell=h, mount="foot")
        self.assertTrue(np.array_equal(foot.pin_mask, (foot.grid_index[:, 0] <= thickness) & (foot.grid_index[:, 1] == 0)))
        for seed in SEEDS:
            bracket = l_bracket(np.random.default_rng(seed))
            _assert_valid_mesh(self, bracket.rest, bracket.tets)
            self.assertGreater(bracket.pin_mask.sum(), 0)

    def test_hollow_box_has_thin_walls_and_cavity(self):
        h = 0.1
        box = hollow_shell_box(cells=(6, 6, 6), wall=1, cell=h, variant="closed_box")
        _assert_valid_mesh(self, box.rest, box.tets)
        self.assertAlmostEqual(box.volumes.sum(), (6**3 - 4**3) * h**3)
        self.assertTrue(np.array_equal(box.pin_mask, box.rest[:, 1] == 0.0), "boxes stand on their bottom face")
        lattice = np.floor(box.centroids / h).astype(int)
        cavity = np.all((lattice >= 1) & (lattice <= 4), axis=1)
        self.assertFalse(cavity.any(), "tets inside the cavity")
        self.assertEqual(_face_multiplicities(box.tets, len(box.rest))[0], 12 * (36 + 16), "outer and inner surfaces")

        tube = hollow_shell_box(cells=(12, 5, 5), wall=1, cell=h, variant="tube", axis=0)
        _assert_valid_mesh(self, tube.rest, tube.tets)
        self.assertAlmostEqual(tube.volumes.sum(), 12 * (25 - 9) * h**3)
        self.assertTrue(np.array_equal(tube.pin_mask, tube.rest[:, 0] == 0.0), "tube pinned at one rim")
        self.assertEqual((tube.long_axis, tube.pin_axis), (0, 0))

        cup = hollow_shell_box(cells=(6, 6, 6), wall=1, cell=h, variant="open_cup")
        _assert_valid_mesh(self, cup.rest, cup.tets)
        lattice = np.floor(cup.centroids / h).astype(int)
        self.assertFalse((np.all((lattice >= 1) & (lattice <= 4), axis=1)).any(), "cup cavity")
        self.assertTrue(np.all(lattice[lattice[:, 1] == 5][:, [0, 2]].min() == 0), "no lid: top layer only has walls")
        for seed in SEEDS:
            shell = hollow_shell_box(np.random.default_rng(seed))
            _assert_valid_mesh(self, shell.rest, shell.tets)
            self.assertGreater(shell.pin_mask.sum(), 0)

    def test_ellipsoid_mapping_is_smooth_conforming_and_well_shaped(self):
        radii = np.asarray(ELLIPSOID_RADII)
        exact_volume = 4.0 / 3.0 * math.pi * float(np.prod(radii))
        previous = 0.0
        for n in (2, 3, 5, 8, 12):
            mesh = deformed_ellipsoid_or_sphere(resolution=n, radii=radii, kind="ellipsoid")
            _assert_valid_mesh(self, mesh.rest, mesh.tets)
            self.assertEqual(len(mesh.rest), (n + 1) ** 3)
            # The cube surface maps exactly onto the ellipsoid surface.
            normalized = np.linalg.norm(mesh.rest / radii, axis=1)
            self.assertAlmostEqual(float(normalized.max()), 1.0, places=6)
            self.assertTrue(bool((normalized <= 1.0 + 1e-9).all()))
            # Conforming Kuhn split: 12 n^2 boundary triangles, all other faces shared by two tets.
            boundary, count = _face_multiplicities(mesh.tets, len(mesh.rest))[0], 12 * n * n
            self.assertEqual(boundary, count)
            # The Jacobian lower bound 1 / (3 sqrt 3) bounds every tet's share of a regular Kuhn tet.
            regular = float(np.prod(2.0 * radii / n)) / 6.0
            self.assertGreaterEqual(mesh.volumes.min() / regular, 0.19)
            # The inscribed-like mesh volume approaches the ellipsoid volume from below.
            total = mesh.volumes.sum()
            self.assertGreater(total, previous)
            self.assertLess(total, exact_volume)
            self.assertGreater(total, 0.75 * exact_volume)
            previous = total
        sphere = deformed_ellipsoid_or_sphere(resolution=6, kind="sphere")
        _assert_valid_mesh(self, sphere.rest, sphere.tets)
        self.assertAlmostEqual(float(np.ptp(sphere.rest, axis=0).min()), float(np.ptp(sphere.rest, axis=0).max()))
        for seed in SEEDS:
            ball = deformed_ellipsoid_or_sphere(np.random.default_rng(seed), max_verts=1000)
            _assert_valid_mesh(self, ball.rest, ball.tets, max_verts=1000)
        with self.assertRaises(ValueError):
            deformed_ellipsoid_or_sphere(resolution=13, max_verts=2500)

    def test_sliver_mesh_preserves_volume_pins_and_boundary(self):
        base_kwargs = dict(cells=(6, 4, 3), cell=0.1, variant="free_block")
        base = cuboid_beam(**base_kwargs)
        sliver = irregular_sliver_mesh(
            np.random.default_rng(3), base="cuboid_beam", base_kwargs=base_kwargs, jitter=0.4, aspect=5.0,
        )
        _assert_valid_mesh(self, sliver.rest, sliver.tets)
        self.assertEqual(sliver.kind, "irregular_sliver_mesh")
        self.assertAlmostEqual(sliver.volumes.sum(), base.volumes.sum() / 5.0, places=9)
        stretch = np.ptp(sliver.rest, axis=0) / np.ptp(base.rest, axis=0)
        self.assertAlmostEqual(float(stretch.min()), 0.2, msg="exactly one axis is compressed by the aspect")
        self.assertTrue(np.allclose(np.sort(stretch)[1:], 1.0))
        self.assertTrue(np.array_equal(sliver.tets, base.tets))

        base_kwargs = dict(cells=(8, 4, 4), cell=0.1, variant="cantilever")
        base = cuboid_beam(**base_kwargs)
        sliver = irregular_sliver_mesh(np.random.default_rng(1), base="cuboid_beam", base_kwargs=base_kwargs,
                                       jitter=0.4, aspect=3.0)
        self.assertTrue(np.array_equal(sliver.pin_mask, base.pin_mask), "pins are inherited")
        self.assertEqual((sliver.long_axis, sliver.pin_axis), (base.long_axis, base.pin_axis))
        boundary = generators._boundary_vertices(base.tets, len(base.rest))
        self.assertGreater(int((~boundary).sum()), 0)
        scaling = np.ptp(sliver.rest, axis=0) / np.ptp(base.rest, axis=0)
        restored = sliver.rest / scaling
        self.assertTrue(np.allclose(restored[boundary], base.rest[boundary]), "boundary vertices stay put")
        self.assertFalse(np.allclose(restored[~boundary], base.rest[~boundary]), "interior vertices are jittered")
        self.assertLess(sliver.volumes.min() / base.volumes.min() / scaling.prod(),
                        0.9, "jitter degrades the worst tet")
        for seed in SEEDS:
            mesh = irregular_sliver_mesh(np.random.default_rng(seed))
            _assert_valid_mesh(self, mesh.rest, mesh.tets)

    def test_helpers_orient_and_validate(self):
        rest = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 1.0, 1.0]])
        tets = np.array([[0, 2, 1, 3], [1, 2, 3, 4]])  # first tet inverted, second fine after a swap
        volumes = tet_volumes(rest, tets)
        self.assertLess(volumes[0], 0.0)
        self.assertGreater(volumes[1], 0.0)
        fixed = orient_tets(rest, tets)
        self.assertTrue(np.all(tet_volumes(rest, fixed) > 0.0))
        self.assertTrue(np.array_equal(fixed[0], [0, 1, 2, 3]))
        self.assertTrue(np.array_equal(fixed[1], tets[1]), "positively oriented tets are untouched")
        validate_mesh(rest, fixed)
        with self.assertRaises(ValueError):
            validate_mesh(rest, tets)
        with self.assertRaises(ValueError):
            validate_mesh(np.vstack([rest, [5.0, 5.0, 5.0]]), fixed)  # orphan vertex
        with self.assertRaises(ValueError):
            validate_mesh(np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 1.0, 0.0]]),
                          np.array([[0, 1, 2, 3]]))  # flat tet
        with self.assertRaises(ValueError):
            MeshGeometry(rest, np.zeros((0, 4), dtype=np.int64), np.zeros(5, dtype=bool), "cuboid_beam")
        for young, nu in ((1e5, 0.3), (1e4, 0.49), (3.5e6, 0.45)):
            mu, lam = lame_parameters(young, nu)
            reference = TetMaterial(young_modulus=young, poisson_ratio=nu, lame_shift=False)
            self.assertAlmostEqual(float(mu), reference.lame[0])
            self.assertAlmostEqual(float(lam), reference.lame[1])


class MaterialTests(unittest.TestCase):
    def _field(self, pattern, mesh, **kwargs):
        options = dict(young=1e5, nu=0.45, density=1000.0, stiffness_ratio=1.0, mass_ratio=1.0)
        options.update(kwargs)
        return material_field(mesh, pattern, rng=np.random.default_rng(0), **options)

    def test_uniform_field_is_constant(self):
        mesh = cuboid_beam(**CANTILEVER)
        field = self._field("uniform", mesh)
        self.assertEqual(np.unique(field.tet_young).size, 1)
        self.assertEqual(np.unique(field.tet_density).size, 1)
        self.assertEqual((field.poisson_ratio, field.stiffness_ratio, field.mass_ratio), (0.45, 1.0, 1.0))
        mu, lam = lame_parameters(1e5, 0.45)
        self.assertTrue(np.allclose(field.tet_mu, mu) and np.allclose(field.tet_lam, lam))
        with self.assertRaises(ValueError):
            self._field("uniform", mesh, stiffness_ratio=10.0)
        with self.assertRaises(ValueError):
            self._field("uniform", mesh, mass_ratio=10.0)
        with self.assertRaises(ValueError):
            self._field("uniform", mesh, nu=0.5)
        with self.assertRaises(ValueError):
            self._field("checkerboard", mesh)

    def test_patterns_reach_the_exact_ratios(self):
        mesh = cuboid_beam(**CANTILEVER)
        for pattern in ("layered_bands", "stiff_core_soft_skin", "random_blocks_or_smooth"):
            for ratio in (10.0, 1000.0, 10000.0):
                for mass in (1.0, 37.5):
                    with self.subTest(pattern=pattern, ratio=ratio, mass=mass):
                        field = self._field(pattern, mesh, stiffness_ratio=ratio, mass_ratio=mass)
                        self.assertAlmostEqual(field.tet_young.max() / field.tet_young.min(), ratio, delta=ratio * 1e-9)
                        self.assertAlmostEqual(field.tet_density.max() / field.tet_density.min(), mass, delta=mass * 1e-9)
                        self.assertAlmostEqual(field.stiffness_ratio, ratio, delta=ratio * 1e-9)
                        self.assertAlmostEqual(field.mass_ratio, mass, delta=mass * 1e-9)
                        self.assertAlmostEqual(float(field.tet_young.min()), 1e5)
                        self.assertAlmostEqual(float(field.tet_density.min()), 1000.0)
                        self.assertTrue(np.all((field.tet_young >= 1e5) & (field.tet_young <= 1e5 * ratio)))
                        mu, lam = lame_parameters(field.tet_young, field.tet_nu)
                        self.assertTrue(np.allclose(field.tet_mu, mu) and np.allclose(field.tet_lam, lam))

    def test_layered_bands_alternate_along_an_axis(self):
        mesh = cuboid_beam(**CANTILEVER)
        field = self._field("layered_bands", mesh, stiffness_ratio=100.0, mass_ratio=10.0, bands=6, band_axis=0)
        self.assertEqual(np.unique(field.tet_young).size, 2)
        stiff = field.tet_young > 1e5
        lattice = mesh.grid_index[mesh.tets].min(axis=1)
        self.assertTrue(np.array_equal(stiff, (lattice[:, 0] // 2) % 2 == 1), "every other two-cell band is stiff")
        self.assertTrue(np.array_equal(field.tet_density > 1000.0, stiff), "stiff bands are the heavy ones")
        self.assertEqual(int(stiff.sum()), 3 * 2 * 3 * 3 * 6, "three two-cell bands of 3x3 cells")
        field = self._field("layered_bands", mesh, stiffness_ratio=4.0, bands=4, band_axis=2)
        lattice = mesh.grid_index[mesh.tets].min(axis=1)
        self.assertTrue(np.array_equal(field.tet_young > 1e5, ((lattice[:, 2] * 4) // 3) % 2 == 1),
                        "bands are assigned per lattice cell, never splitting a cell's tets")
        thin = self._field("layered_bands", mesh, stiffness_ratio=4.0, bands=7, band_axis=2)
        self.assertTrue(all(np.unique(thin.tet_young[lattice[:, 2] == z]).size == 1 for z in range(3)))

    def test_stiff_core_is_interior_and_skin_touches_the_boundary(self):
        mesh = cuboid_beam(**CANTILEVER)
        depth = generators._tet_depth(mesh.tets, len(mesh.rest))
        self.assertEqual(np.bincount(depth).tolist(), [588, 60])
        field = self._field("stiff_core_soft_skin", mesh, stiffness_ratio=5000.0, skin_depth=1)
        self.assertTrue(np.array_equal(field.tet_young > 1e5, depth >= 1))
        self.assertAlmostEqual(field.stiffness_ratio, 5000.0)
        self.assertEqual(int((field.tet_young > 1e5).sum()), 60)
        box = hollow_shell_box(cells=(8, 8, 8), wall=2, cell=0.1, variant="closed_box")
        field = self._field("stiff_core_soft_skin", box, stiffness_ratio=100.0, mass_ratio=1.0, skin_depth=1)
        stiff = field.tet_young > 1e5
        self.assertEqual(int(stiff.sum()), 56 * 6)
        boundary, _adjacency, _faces = generators._face_table(box.tets, len(box.rest))
        surface_tets = np.repeat(np.arange(len(box.tets)), 4)[boundary]
        self.assertFalse(np.isin(surface_tets, np.flatnonzero(stiff)).any(), "skin tets touch the surface")
        # A one-cell wall has no interior: the field falls back to splitting the shell into two halves.
        thin = hollow_shell_box(cells=(6, 6, 6), wall=1, cell=0.1, variant="closed_box")
        field = self._field("stiff_core_soft_skin", thin, stiffness_ratio=100.0)
        stiff = field.tet_young > 1e5
        self.assertGreater(int(stiff.sum()), 0)
        self.assertLess(int(stiff.sum()), len(stiff))
        self.assertAlmostEqual(field.stiffness_ratio, 100.0)
        ball = deformed_ellipsoid_or_sphere(resolution=6)
        field = self._field("stiff_core_soft_skin", ball, stiffness_ratio=100.0, skin_depth=2)
        self.assertAlmostEqual(field.stiffness_ratio, 100.0)
        self.assertGreater(int((field.tet_young > 1e5).sum()), 0)

    def test_random_fields_and_spatial_poisson_ratio(self):
        mesh = l_bracket(cells=(8, 8, 3), thickness=3, cell=0.1)
        for variant in ("smooth", "blocks", "blend"):
            field = self._field("random_blocks_or_smooth", mesh, stiffness_ratio=1234.5, mass_ratio=50.0, variant=variant)
            self.assertAlmostEqual(field.stiffness_ratio, 1234.5, delta=1234.5 * 1e-9)
            self.assertAlmostEqual(field.mass_ratio, 50.0, delta=50.0 * 1e-9)
            levels = np.unique(np.round(field.tet_young, 6)).size
            if variant == "smooth":
                self.assertGreater(levels, 10, "sinusoidal field varies smoothly")
            elif variant == "blocks":
                self.assertLessEqual(levels, 4 * 4 * 4, "block-wise field is piecewise constant")
            else:
                self.assertGreater(levels, 4 * 4 * 4, "blend keeps the smooth variation")
            field = self._field("random_blocks_or_smooth", mesh, stiffness_ratio=10.0, variant=variant, vary_nu=True)
            self.assertAlmostEqual(float(field.tet_nu.min()), 0.15)
            self.assertAlmostEqual(float(field.tet_nu.max()), 0.45)
            self.assertEqual(field.poisson_ratio, 0.45, "the base nu is reported, not the mean")
            self.assertTrue(np.all((field.tet_nu >= 0.15) & (field.tet_nu <= 0.45)))
            self.assertEqual(np.unique(field.tet_density).size, 1, "no density variation unless requested")
        field = self._field("random_blocks_or_smooth", mesh, stiffness_ratio=10.0, variant="blocks", vary_nu=True, nu=0.49)
        self.assertAlmostEqual(float(field.tet_nu.max()), 0.49)
        blocks = self._field("random_blocks_or_smooth", mesh, stiffness_ratio=10.0, variant="blocks")
        self.assertLess(np.unique(blocks.tet_young).size, 64, "block-wise levels are piecewise constant")
        with self.assertRaises(ValueError):
            self._field("random_blocks_or_smooth", mesh, vary_nu=True, nu=0.1)
        with self.assertRaises(ValueError):
            self._field("random_blocks_or_smooth", mesh, variant="noise")

    def test_samples_carry_the_requested_material(self):
        for pattern in MATERIAL_PATTERNS:
            ratio = 1.0 if pattern == "uniform" else 250.0
            mass = 1.0 if pattern == "uniform" else 4.0
            sample = generate_tet_sample("cuboid_beam", pattern, "cantilever_gravity", rng=0, young=2e5, nu=0.47,
                                         stiffness_ratio=ratio, mass_ratio=mass, geometry_kwargs=CANTILEVER)
            _assert_valid_sample(self, sample)
            self.assertEqual(sample.material_pattern, pattern)
            self.assertEqual(sample.geometry, "cuboid_beam")
            self.assertAlmostEqual(sample.stiffness_ratio, ratio)
            self.assertAlmostEqual(sample.mass_ratio, mass)
            self.assertEqual(sample.poisson_ratio, 0.47)
            mu, lam = lame_parameters(2e5, 0.47)
            self.assertAlmostEqual(float(sample.tet_mu.min()), mu, delta=mu * 1e-6)
            self.assertAlmostEqual(float(sample.tet_lam.min()), lam, delta=lam * 1e-6)
            self.assertAlmostEqual(float(sample.tet_mu.max()) / float(sample.tet_mu.min()), ratio, delta=ratio * 1e-5)
            self.assertAlmostEqual(float(sample.tet_density.max()) / float(sample.tet_density.min()), mass,
                                   delta=mass * 1e-5)
            self.assertEqual(sample.dt, 1.0 / 60.0)
            self.assertEqual((sample.has_ground, sample.ground_y, sample.gravity, sample.regime),
                             (False, 0.0, 9.81, "cantilever_gravity"))


class RegimeTests(unittest.TestCase):
    def test_cantilever_gravity_pins_one_face(self):
        mesh = cuboid_beam(**CANTILEVER)
        state = apply_loading_regime(mesh, "cantilever_gravity", 0)
        self.assertTrue(np.array_equal(state.initial_positions, mesh.rest))
        self.assertTrue(np.array_equal(state.initial_velocity, mesh.rest * 0.0))
        self.assertTrue(np.array_equal(state.pin_mask, mesh.rest[:, 0] == 0.0))
        self.assertTrue(np.array_equal(state.pin_targets, mesh.rest[mesh.pin_mask]))
        self.assertFalse(state.has_ground)
        ball = deformed_ellipsoid_or_sphere(resolution=6)
        state = apply_loading_regime(ball, "cantilever_gravity", 0)
        top = ball.rest[:, 1] >= ball.rest[:, 1].max() - 0.12 * np.ptp(ball.rest[:, 1])
        self.assertTrue(np.array_equal(state.pin_mask, top), "unpinned shapes hang from the top cap")

    def test_drop_impact_is_a_rigid_motion_above_the_ground(self):
        mesh = cuboid_beam(cells=(6, 4, 3), cell=0.1, variant="free_block")
        state = apply_loading_regime(mesh, "drop_impact", np.random.default_rng(0), drop_height=0.5, impact_speed=3.0,
                                     angular_speed=0.0, tilt_degrees=20.0)
        self.assertAlmostEqual(float(state.initial_positions[:, 1].min()), 0.5)
        self.assertTrue(np.allclose(state.initial_velocity, [0.0, -3.0, 0.0]))
        self.assertTrue((state.has_ground, state.ground_y) == (True, 0.0))
        self.assertFalse(state.pin_mask.any())
        self.assertIsNone(state.pin_targets)
        radius = np.linalg.norm(mesh.rest - mesh.rest.mean(0), axis=1)
        moved = np.linalg.norm(state.initial_positions - state.initial_positions.mean(0), axis=1)
        self.assertTrue(np.allclose(radius, moved), "tilt is a rotation")
        self.assertFalse(np.allclose(state.initial_positions[:, [0, 2]], mesh.rest[:, [0, 2]]), "object was tilted")
        state = apply_loading_regime(mesh, "drop_impact", np.random.default_rng(1), angular_speed=2.0, impact_speed=1.0)
        speeds = np.linalg.norm(state.initial_velocity, axis=1)
        self.assertGreater(float(speeds.max() - speeds.min()), 0.1, "spin adds vertex-dependent velocity")
        self.assertLess(float(state.initial_velocity[:, 1].mean()), 0.0)

    def test_compression_and_twist_pin_two_faces(self):
        mesh = cuboid_beam(**CANTILEVER)
        for mode in ("compression", "stretch"):
            state = apply_loading_regime(mesh, "compression_or_twist", 0, mode=mode, load_amount=0.05)
            fixed = mesh.rest[:, 0] == 0.0
            loaded = mesh.rest[:, 0] == mesh.rest[:, 0].max()
            self.assertTrue(np.array_equal(state.pin_mask, fixed | loaded))
            self.assertTrue(np.array_equal(state.initial_positions, mesh.rest))
            self.assertFalse(state.has_ground)
            self.assertTrue(np.allclose(state.pin_targets[: fixed.sum()], mesh.rest[fixed]))
            expected = mesh.rest[loaded].copy()
            expected[:, 0] += (-0.05 if mode == "compression" else 0.05) * np.ptp(mesh.rest[:, 0])
            self.assertTrue(np.allclose(state.pin_targets[fixed.sum():], expected))
        fixed_count = int((mesh.rest[:, 0] == 0.0).sum())
        state = apply_loading_regime(mesh, "compression_or_twist", 0, mode="twist", twist_degrees=30.0)
        loaded = mesh.rest[:, 0] == mesh.rest[:, 0].max()
        targets = state.pin_targets[fixed_count:]
        center = mesh.rest[:, [1, 2]].mean(0)
        before = mesh.rest[loaded][:, [1, 2]] - center
        after = targets[:, [1, 2]] - center
        self.assertTrue(np.allclose(targets[:, 0], mesh.rest[loaded][:, 0]), "twist keeps the axial coordinate")
        self.assertTrue(np.allclose(np.linalg.norm(before, axis=1), np.linalg.norm(after, axis=1)))
        off_axis = np.linalg.norm(before, axis=1) > 1e-6
        angles = np.arctan2(before[off_axis, 0] * after[off_axis, 1] - before[off_axis, 1] * after[off_axis, 0],
                            (before[off_axis] * after[off_axis]).sum(1))
        self.assertTrue(np.allclose(np.abs(angles), math.radians(30.0)))
        with self.assertRaises(ValueError):
            apply_loading_regime(mesh, "compression_or_twist", 0, mode="bend")
        with self.assertRaises(ValueError):
            apply_loading_regime(mesh, "earthquake", 0)

    def test_collapse_recovery_starts_degenerate(self):
        mesh = cuboid_beam(cells=(6, 4, 3), cell=0.1, variant="free_block")
        flat = apply_loading_regime(mesh, "collapse_recovery", 0, mode="flat")
        self.assertTrue(np.all(flat.initial_positions[:, 1] == 0.0))
        self.assertTrue((flat.has_ground, flat.ground_y) == (True, 0.0))
        self.assertFalse(flat.pin_mask.any())
        self.assertIsNone(flat.pin_targets)
        squash = apply_loading_regime(mesh, "collapse_recovery", 0, mode="squash", squash=0.05)
        self.assertAlmostEqual(float(np.ptp(squash.initial_positions[:, 1])), 0.05 * np.ptp(mesh.rest[:, 1]))
        self.assertTrue(np.allclose(squash.initial_positions[:, 0], mesh.rest[:, 0]))
        self.assertTrue(squash.has_ground)
        random = apply_loading_regime(mesh, "collapse_recovery", np.random.default_rng(0), mode="random")
        self.assertTrue(np.all(random.initial_positions >= mesh.rest.min(0) - 1e-9))
        self.assertTrue(np.all(random.initial_positions <= mesh.rest.max(0) + 1e-9))
        self.assertFalse(random.has_ground)
        self.assertFalse(np.allclose(random.initial_positions, mesh.rest))
        with self.assertRaises(ValueError):
            apply_loading_regime(mesh, "collapse_recovery", 0, mode="tangle")

    def test_every_regime_on_every_geometry(self):
        for kind in GEOMETRY_KINDS:
            for regime in LOADING_REGIMES:
                for seed in (0, 1):
                    with self.subTest(kind=kind, regime=regime, seed=seed):
                        sample = generate_tet_sample(kind, "random_blocks_or_smooth", regime, rng=seed)
                        _assert_valid_sample(self, sample)
                        self.assertEqual(sample.regime, regime)
                        self.assertEqual(sample.name, f"{kind}:random_blocks_or_smooth:{regime}")
                        if regime in ("cantilever_gravity", "compression_or_twist"):
                            self.assertGreater(sample.num_pins, 0)
                            self.assertTrue(bool(torch.allclose(sample.initial_positions, sample.rest)))
                        else:
                            self.assertEqual(sample.num_pins, 0)
                        if regime == "drop_impact":
                            self.assertTrue(sample.has_ground, "drops always land on a ground")
                        if regime == "collapse_recovery":
                            self.assertFalse(bool(torch.allclose(sample.initial_positions, sample.rest)))


class SamplerTests(unittest.TestCase):
    def test_seeded_sampling_is_deterministic_and_order_independendent(self):
        first = TetCurriculumSampler(7)
        second = TetCurriculumSampler(7)
        forward = first.sample_many(16)
        backward = [second.sample(i) for i in reversed(range(16))][::-1]
        for a, b in zip(forward, backward):
            self.assertEqual(a.name, b.name)
            for field in ("rest", "initial_positions", "initial_velocity", "tets", "pin_mask", "pin_targets",
                          "tet_density", "tet_mu", "tet_lam"):
                x, y = getattr(a, field), getattr(b, field)
                self.assertEqual(x is None, y is None, field)
                if x is not None:
                    self.assertTrue(bool(torch.equal(x, y)), field)
            for field in ("poisson_ratio", "stiffness_ratio", "mass_ratio", "dt", "has_ground", "ground_y",
                          "gravity", "regime", "steps", "geometry", "material_pattern"):
                self.assertEqual(getattr(a, field), getattr(b, field), field)
        self.assertNotEqual(TetCurriculumSampler(8).sample(0).name, TetCurriculumSampler(8).sample(1).name)
        other = TetCurriculumSampler(8).sample(0)
        same = TetCurriculumSampler(7).sample(0)
        self.assertFalse(torch.equal(other.rest, same.rest) and torch.equal(other.tets, same.tets)
                         and torch.equal(other.tet_mu, same.tet_mu), "different seeds draw different samples")
        sequential = TetCurriculumSampler(3)
        first_draw, second_draw = sequential.sample(), sequential.sample()
        self.assertNotEqual(first_draw.name, second_draw.name)
        self.assertEqual(sequential.sample(1).name, TetCurriculumSampler(3).sample(1).name)

    def test_ranges_and_vertex_budget(self):
        sampler = TetCurriculumSampler(11, nu_range=(0.30, 0.495), young_range=(1e4, 1e6),
                                       stiffness_ratio_range=(1.0, 1000.0), mass_ratio_range=(1.0, 100.0), max_verts=600,
                                       difficulty=1.0)
        seen = {"geometry": set(), "material": set(), "regime": set(), "dt": set()}
        for index in range(80):
            sample = sampler.sample(index)
            _assert_valid_sample(self, sample)
            self.assertLessEqual(sample.num_verts, 600)
            self.assertTrue(0.30 - 1e-9 <= sample.poisson_ratio <= 0.495 + 1e-9)
            self.assertTrue(1.0 <= sample.stiffness_ratio <= 1000.0 * (1 + 1e-6))
            self.assertTrue(1.0 <= sample.mass_ratio <= 100.0 * (1 + 1e-6))
            self.assertIn(sample.dt, DEFAULT_DT_CHOICES)
            self.assertIn(sample.geometry, GEOMETRY_KINDS)
            self.assertIn(sample.material_pattern, MATERIAL_PATTERNS)
            self.assertIn(sample.regime, LOADING_REGIMES)
            seen["geometry"].add(sample.geometry)
            seen["material"].add(sample.material_pattern)
            seen["regime"].add(sample.regime)
            seen["dt"].add(sample.dt)
            if sample.material_pattern == "uniform":
                self.assertEqual((sample.stiffness_ratio, sample.mass_ratio), (1.0, 1.0))
            if sample.material_pattern in ("uniform", "layered_bands", "stiff_core_soft_skin"):
                young = float(sample.tet_mu.min()) * 2.0 * (1.0 + sample.poisson_ratio)
                self.assertTrue(1e4 * (1 - 1e-5) <= young <= 1e6 * (1 + 1e-5), young)
        self.assertEqual(seen["geometry"], set(GEOMETRY_KINDS))
        self.assertEqual(seen["material"], set(MATERIAL_PATTERNS))
        self.assertEqual(seen["regime"], set(LOADING_REGIMES))
        self.assertEqual(seen["dt"], set(DEFAULT_DT_CHOICES))

    def test_difficulty_narrows_the_curriculum(self):
        # vary_nu spreads per-tet nu below the base value, so the Young check uses fixed-nu patterns.
        easy = TetCurriculumSampler(5, difficulty=0.0, materials=("uniform", "layered_bands", "stiff_core_soft_skin"))
        for index in range(12):
            sample = easy.sample(index)
            self.assertEqual(sample.poisson_ratio, 0.30)
            self.assertEqual(sample.dt, DEFAULT_DT_CHOICES[0])
            self.assertEqual((sample.stiffness_ratio, sample.mass_ratio), (1.0, 1.0))
            young = float(sample.tet_mu.min()) * 2.0 * (1.0 + sample.poisson_ratio)
            self.assertAlmostEqual(young, 1e6, delta=1.0)
            self.assertTrue(bool(torch.allclose(sample.tet_mu, sample.tet_mu[0].expand_as(sample.tet_mu))))
        easy_random = TetCurriculumSampler(5, difficulty=0.0, materials=("random_blocks_or_smooth",),
                                           regimes=("drop_impact",)).sample_many(8)
        self.assertTrue(all(s.poisson_ratio == 0.30 for s in easy_random))
        hard = TetCurriculumSampler(5)
        parameters = [hard.draw_parameters(np.random.default_rng(i), 1.0) for i in range(64)]
        # Thresholds are loose enough that 64 log/uniform draws miss them with probability < 1e-6.
        self.assertTrue(any(p["nu"] > 0.45 for p in parameters))
        self.assertTrue(any(p["stiffness_ratio"] > 100.0 for p in parameters))
        self.assertTrue(any(p["mass_ratio"] > 30.0 for p in parameters))
        self.assertTrue(any(p["young"] < 5e4 for p in parameters))
        self.assertTrue(any(p["dt"] == DEFAULT_DT_CHOICES[-1] for p in parameters))
        easy_parameters = [hard.draw_parameters(np.random.default_rng(i), 0.0) for i in range(64)]
        self.assertTrue(all(p["nu"] == 0.30 and p["dt"] == DEFAULT_DT_CHOICES[0] and p["stiffness_ratio"] == 1.0
                            and p["mass_ratio"] == 1.0 and math.isclose(p["young"], 1e6) for p in easy_parameters))
        self.assertTrue(hard.sample(0).stiffness_ratio >= 1.0)

    def test_seed_types_and_overrides(self):
        from_int = TetCurriculumSampler(21).sample(4)
        from_numpy = TetCurriculumSampler(np.random.default_rng(21)).sample(4)
        self.assertEqual(from_int.name, from_numpy.name)
        generator = torch.Generator().manual_seed(21)
        from_torch = TetCurriculumSampler(generator).sample(4)
        self.assertIsInstance(TetCurriculumSampler(generator).sample(4).rest, torch.Tensor)
        self.assertEqual(TetCurriculumSampler(torch.Generator().manual_seed(21)).sample(4).name, from_torch.name)
        self.assertTrue(torch.equal(TetCurriculumSampler(torch.Generator().manual_seed(21)).sample(4).rest, from_torch.rest))
        sample = TetCurriculumSampler(0, dt_choices=(1 / 120, 1 / 30), nu_range=(0.4, 0.45)).sample(
            3, geometry="hollow_shell_box", material="layered_bands", regime="drop_impact", dt=1 / 30, nu=0.42,
            stiffness_ratio=8.0,
        )
        self.assertEqual((sample.geometry, sample.material_pattern, sample.regime), ("hollow_shell_box", "layered_bands", "drop_impact"))
        self.assertEqual((sample.dt, sample.poisson_ratio, sample.stiffness_ratio), (1 / 30, 0.42, 8.0))
        self.assertTrue(sample.name.startswith("hollow_shell_box:layered_bands:drop_impact:"))
        self.assertEqual(sample.num_pins, 0)
        pinned = TetCurriculumSampler(0, geometry_kwargs=CANTILEVER, regime_kwargs=dict(mode="flat")).sample(
            0, geometry="cuboid_beam", material="uniform", regime="collapse_recovery")
        self.assertEqual(pinned.geometry, "cuboid_beam")
        self.assertTrue(bool(torch.all(pinned.initial_positions[:, 1] == 0.0)))
        self.assertEqual(pinned.num_verts, 13 * 4 * 4)

    def test_invalid_configuration_is_rejected(self):
        with self.assertRaises(ValueError):
            TetCurriculumSampler(0, geometries=("dodecahedron",))
        with self.assertRaises(ValueError):
            TetCurriculumSampler(0, materials=())
        with self.assertRaises(ValueError):
            TetCurriculumSampler(0, regimes=("earthquake",))
        with self.assertRaises(ValueError):
            TetCurriculumSampler(0, nu_range=(0.3, 0.5))
        with self.assertRaises(ValueError):
            TetCurriculumSampler(0, young_range=(1e6, 1e4))
        with self.assertRaises(ValueError):
            TetCurriculumSampler(0, dt_choices=())
        with self.assertRaises(ValueError):
            TetCurriculumSampler(0, dt_choices=(1 / 60, 0.0))
        with self.assertRaises(TypeError):
            TetCurriculumSampler("not a seed")
        with self.assertRaises(ValueError):
            generate_tet_sample("dodecahedron", "uniform", "drop_impact")
        with self.assertRaises(ValueError):
            generate_tet_sample("cuboid_beam", "uniform", "earthquake")
        with self.assertRaises(ValueError):
            cuboid_beam(variant="truss")
        with self.assertRaises(ValueError):
            l_bracket(cells=(4, 4, 2), thickness=3)
        with self.assertRaises(ValueError):
            irregular_sliver_mesh(aspect=0.5)


class ModelCompatibilityTests(unittest.TestCase):
    def test_model_builder_accepts_every_combination(self):
        for kind in GEOMETRY_KINDS:
            for pattern in MATERIAL_PATTERNS:
                regime = LOADING_REGIMES[GEOMETRY_KINDS.index(kind) % len(LOADING_REGIMES)]
                ratio = 1.0 if pattern == "uniform" else 50.0
                mass = 1.0 if pattern == "uniform" else 3.0
                sample = generate_tet_sample(kind, pattern, regime, rng=0, stiffness_ratio=ratio, mass_ratio=mass)
                with self.subTest(kind=kind, pattern=pattern, regime=regime):
                    _assert_valid_sample(self, sample)
                    model = sample.model()
                    self.assertTrue(bool((model.tet_volume > 0).all()))
                    self.assertTrue(torch.allclose(model.tet_volume.double(), sample.volumes(), rtol=1e-5, atol=1e-12))
                    self.assertTrue(bool((model.vertex_mass > 0).all()))
                    self.assertEqual(int(model.pinned.sum()), sample.num_pins)
                    self.assertTrue(torch.equal(model.pinned, sample.pin_mask))
                    self.assertEqual(model.config.dt, sample.dt)
                    self.assertEqual(model.config.gravity, sample.gravity)
                    mu, lam = model.tet_material.lame
                    self.assertTrue(torch.allclose(model.tet_stiffness_scale * mu, sample.tet_mu, rtol=1e-5),
                                    "per-tet shear modulus")
                    self.assertTrue(torch.allclose(model.tet_stiffness_scale * lam, sample.lame()[1], rtol=1e-5),
                                    "per-tet second Lame parameter in the TetMaterial (lam + mu) convention")
                    self.assertTrue(torch.allclose(sample.lame(shift=False)[1], sample.tet_lam))
                    raw = sample.model(TetMaterial(young_modulus=1.0, poisson_ratio=sample.poisson_ratio, lame_shift=False))
                    self.assertTrue(torch.allclose(raw.tet_stiffness_scale * raw.tet_material.lame[1], sample.tet_lam,
                                                   rtol=1e-5), "textbook lam with an unshifted material")
                    expected_mass = sample.volumes().float() * sample.tet_density / 4.0
                    mass = torch.zeros_like(model.vertex_mass)
                    for corner in range(4):
                        mass.index_add_(0, sample.tets[:, corner], expected_mass)
                    self.assertTrue(torch.allclose(model.vertex_mass, mass, rtol=1e-4, atol=1e-7))
                    builder = sample.to_model_builder()
                    self.assertIsInstance(builder, TetModelBuilder)
                    if sample.num_pins:
                        self.assertTrue(bool(torch.allclose(model.rest[model.pinned], sample.rest[sample.pin_mask])))

    @pytest.mark.cuda
    def test_samples_build_on_cuda(self):
        benchmarks = build_crucible_tet_benchmarks("cuda")
        sample = benchmarks["hetero_stiff_10000x"]
        cpu = build_crucible_tet_benchmarks("cpu")["hetero_stiff_10000x"]
        self.assertEqual(sample.rest.device.type, "cuda")
        self.assertEqual(sample.volumes().device.type, "cuda")
        self.assertTrue(bool((sample.volumes() > 0).all()))
        self.assertTrue(torch.equal(sample.tets.cpu(), cpu.tets))
        self.assertTrue(torch.allclose(sample.rest.cpu(), cpu.rest))
        self.assertTrue(torch.allclose(sample.volumes().cpu(), cpu.volumes()))
        model = sample.model()
        self.assertEqual(model.tet_volume.device.type, "cuda")
        self.assertTrue(bool((model.tet_volume > 0).all()))

    def test_pins_at_ramps_from_rest_to_targets(self):
        sample = generate_tet_sample("cuboid_beam", "uniform", "compression_or_twist", rng=0, regime_kwargs=dict(mode="twist"),
                                     geometry_kwargs=dict(CANTILEVER, variant="two_end"))
        self.assertEqual(sample.num_pins, 2 * 4 * 4)
        self.assertTrue(torch.equal(sample.pins_at(0.0, ramp_time=1.0), sample.rest[sample.pin_mask]))
        self.assertTrue(torch.equal(sample.pins_at(1.0, ramp_time=1.0), sample.pin_targets))
        middle = sample.pins_at(0.25, ramp_time=1.0)
        self.assertTrue(torch.allclose(middle, torch.lerp(sample.rest[sample.pin_mask], sample.pin_targets, 0.25)))
        self.assertTrue(torch.equal(sample.pins_at(0.0), sample.pin_targets), "no ramp: fully loaded")
        self.assertFalse(torch.allclose(sample.pin_targets, sample.rest[sample.pin_mask]))
        free = generate_tet_sample("cuboid_beam", "uniform", "drop_impact", rng=0, geometry_kwargs=CANTILEVER)
        self.assertIsNone(free.pins_at(0.0))

    def test_crucible_benchmarks_are_fixed(self):
        benchmarks = build_crucible_tet_benchmarks("cpu")
        expected = {f"cantilever_{tag}_dt{rate}" for tag in ("nu40", "nu48", "nu495", "nu499") for rate in (60, 30)}
        expected |= {"hetero_stiff_1000x", "hetero_stiff_10000x", "hetero_mass_1000x", "hollow_box_nu495", "flat_recovery_nu45"}
        self.assertEqual(set(benchmarks), expected)
        for name, sample in benchmarks.items():
            _assert_valid_sample(self, sample)
            self.assertEqual(sample.name, name)
            self.assertGreater(sample.steps, 0)
            self.assertEqual(sample.dt, 1.0 / 30 if name.endswith("_dt30") else 1.0 / 60)
        for tag, nu in (("nu40", 0.40), ("nu48", 0.48), ("nu495", 0.495), ("nu499", 0.499)):
            for rate in (60, 30):
                sample = benchmarks[f"cantilever_{tag}_dt{rate}"]
                self.assertEqual(sample.poisson_ratio, nu)
                self.assertEqual((sample.geometry, sample.regime), ("cuboid_beam", "cantilever_gravity"))
                self.assertEqual(sample.num_pins, 4 * 4)
                self.assertEqual(sample.num_verts, 13 * 4 * 4)
        self.assertEqual(benchmarks["hetero_stiff_1000x"].stiffness_ratio, 1000.0)
        self.assertEqual(benchmarks["hetero_stiff_10000x"].stiffness_ratio, 10000.0)
        self.assertEqual(benchmarks["hetero_mass_1000x"].mass_ratio, 1000.0)
        self.assertEqual(benchmarks["hetero_mass_1000x"].stiffness_ratio, 1.0)
        self.assertEqual(benchmarks["hetero_stiff_1000x"].mass_ratio, 1.0)
        self.assertEqual(benchmarks["hollow_box_nu495"].poisson_ratio, 0.495)
        self.assertEqual(benchmarks["hollow_box_nu495"].geometry, "hollow_shell_box")
        self.assertEqual(benchmarks["hollow_box_nu495"].regime, "cantilever_gravity")
        flat = benchmarks["flat_recovery_nu45"]
        self.assertEqual((flat.poisson_ratio, flat.regime, flat.has_ground), (0.45, "collapse_recovery", True))
        self.assertTrue(bool(torch.all(flat.initial_positions[:, 1] == 0.0)), "squashed flat onto the ground")
        self.assertEqual(flat.num_pins, 0)
        again = build_crucible_tet_benchmarks("cpu")
        for name, sample in benchmarks.items():
            for field in ("rest", "initial_positions", "initial_velocity", "tets", "pin_mask", "pin_targets",
                          "tet_density", "tet_mu", "tet_lam"):
                x, y = getattr(sample, field), getattr(again[name], field)
                self.assertEqual(x is None, y is None, field)
                if x is not None:
                    self.assertTrue(torch.equal(x, y), f"{name}: {field}")


class PerformanceTests(unittest.TestCase):
    def test_generation_is_fast(self):
        cases = [(kind, {}, "stiff_core_soft_skin", "drop_impact") for kind in GEOMETRY_KINDS]
        cases += [
            ("deformed_ellipsoid_or_sphere", dict(resolution=12), "random_blocks_or_smooth", "compression_or_twist"),
            ("irregular_sliver_mesh", dict(base="deformed_ellipsoid_or_sphere", base_kwargs=dict(resolution=12)),
             "stiff_core_soft_skin", "drop_impact"),
            ("cuboid_beam", dict(cells=(28, 6, 6)), "layered_bands", "cantilever_gravity"),
        ]
        # Shared CI VMs and parallel pytest-xdist workers add 2-4x wall-clock CPU contention.
        budget = 0.080 if (os.environ.get("CI") or os.environ.get("PYTEST_XDIST_WORKER")) else 0.020
        for kind, geometry_kwargs, pattern, regime in cases:
            generate_tet_sample(kind, pattern, regime, rng=99, geometry_kwargs=geometry_kwargs)  # warm up
            durations = []
            for seed in range(7):
                start = time.perf_counter()
                sample = generate_tet_sample(kind, pattern, regime, rng=seed, geometry_kwargs=geometry_kwargs,
                                             stiffness_ratio=100.0, mass_ratio=10.0)
                durations.append(time.perf_counter() - start)
            with self.subTest(kind=kind, kwargs=geometry_kwargs):
                _assert_valid_sample(self, sample)
                self.assertLess(
                    np.median(durations),
                    budget,
                    f"{kind} {geometry_kwargs}: {np.median(durations) * 1e3:.1f} ms (budget {budget * 1e3:.0f} ms)",
                )


if __name__ == "__main__":
    unittest.main()
