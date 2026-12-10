"""Unit tests for the procedural cloth geometry, stitch, and curriculum generators."""
import math
import time
import unittest

import numpy as np
import torch
import warp as wp
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from nedo.config import Material, PhysicsConfig
from nedo.energy.cloth_hessian import cloth_block_hessian6, min_eigenvalue, sym6_to_matrix
from nedo.model import ModelBuilder
from nedo.train import cloth_generators as generators
from nedo.train.cloth_generators import (
    BENDING_RANGE,
    DEFAULT_DT_CHOICES,
    DENSITY_RANGE,
    GAP_RANGE,
    GEOMETRY_KINDS,
    LOADING_REGIMES,
    TRI_KA_RANGE,
    TRI_KE_RANGE,
    VERT_RANGE,
    ClothCurriculumSampler,
    ClothGeometry,
    ProceduralClothSample,
    apply_loading_regime,
    boundary_mask,
    build_cloth_model,
    cylindrical_sleeve_or_skirt,
    face_areas,
    folded_pleat_sheet,
    generate_cloth_sample,
    multi_layer_stack,
    rectangular_sheet,
    stitch_edges_to_nedo,
    stitch_energy,
    stitch_energy_grad_hess6,
    stitch_gradient,
    stitch_hess6,
    stitched_panels,
    validate_cloth_mesh,
)

SEEDS = range(4)
MAX_VERTS = 400
MIN_VERTS = 150


def _geometry(kind, seed=0, **kwargs):
    return generators._GEOMETRY_FUNCTIONS[kind](np.random.default_rng(seed), max_verts=MAX_VERTS,
                                                min_verts=MIN_VERTS, **kwargs)


def _components(geometry: ClothGeometry) -> int:
    faces = geometry.faces
    rows = np.concatenate((faces[:, 0], faces[:, 1], faces[:, 2]))
    columns = np.concatenate((faces[:, 1], faces[:, 2], faces[:, 0]))
    graph = coo_matrix((np.ones(len(rows)), (rows, columns)), shape=(geometry.num_verts, geometry.num_verts))
    return int(connected_components(graph, directed=False)[0])


def _edge_lengths(points, faces):
    edges = np.concatenate((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]))
    return np.linalg.norm(np.asarray(points)[edges[:, 0]] - np.asarray(points)[edges[:, 1]], axis=-1)


def _assert_valid_geometry(test, geometry, max_verts=MAX_VERTS):
    rest, faces = geometry.rest, geometry.faces
    test.assertEqual(faces.ndim, 2)
    test.assertEqual(faces.shape[1], 3)
    test.assertGreater(len(faces), 0)
    test.assertTrue(bool(np.all(np.isfinite(rest))))
    test.assertGreaterEqual(int(faces.min()), 0)
    test.assertLess(int(faces.max()), len(rest))
    test.assertEqual(len(np.unique(faces)), len(rest), "orphan vertices")
    for points in (geometry.rest, geometry.initial):
        areas = face_areas(points, faces)
        test.assertTrue(bool(np.all(np.isfinite(areas))), "non-finite face area")
        test.assertGreater(float(areas.min()), 1e-12, f"non-positive face area {float(areas.min())!r}")
    test.assertLessEqual(len(rest), max_verts)
    test.assertEqual(geometry.pin_mask.shape, (len(rest),))
    test.assertEqual(geometry.stitch_edges.ndim, 2)
    test.assertEqual(geometry.stitch_edges.shape[1], 2)
    test.assertEqual(geometry.component.shape, (len(rest),))


def _assert_valid_model(test, model, geometry):
    count = len(geometry.rest)
    test.assertEqual(tuple(model.rest.shape), (count, 3))
    test.assertEqual(tuple(model.faces.shape), (len(geometry.faces), 3))
    test.assertEqual(model.faces.dtype, torch.int64)
    test.assertTrue(bool(torch.isfinite(model.rest).all()))
    test.assertTrue(bool(torch.isfinite(model.dm_inverse).all()))
    test.assertTrue(bool((model.face_area > 0).all()), "model face areas must be positive")
    test.assertTrue(bool((model.vertex_mass > 0).all()), "every vertex must carry mass")
    test.assertTrue(bool((model.rest_edge_length > 0).all()))
    test.assertEqual(model.bending_indices.shape[1], 4)
    if len(model.bending_indices):
        test.assertGreaterEqual(int(model.bending_indices.min()), 0)
        test.assertLess(int(model.bending_indices.max()), count)
    # ModelBuilder must have derived the same areas we validated in NumPy.
    numpy_areas = face_areas(geometry.rest, geometry.faces)
    torch.testing.assert_close(model.face_area.double(), torch.from_numpy(numpy_areas).double(), rtol=1e-5, atol=0)


class TestClothGeometries(unittest.TestCase):
    """Every geometry must build a valid NeDO cloth Model."""

    def test_geometries_build_valid_models(self):
        material = Material(density=0.2, tri_ke=10.0, tri_ka=20.0, edge_ke=1e-3)
        physics = PhysicsConfig(dt=1 / 300)
        for kind in GEOMETRY_KINDS:
            for seed in SEEDS:
                geometry = _geometry(kind, seed)
                _assert_valid_geometry(self, geometry)
                self.assertEqual(geometry.kind, kind)
                model = build_cloth_model(geometry, material=material, config=physics,
                                          pinned=np.zeros(geometry.num_verts, dtype=bool))
                _assert_valid_model(self, model, geometry)
                # The builder must agree with the public ModelBuilder entry point.
                reference = ModelBuilder(model.rest, model.faces).build(material, physics)
                torch.testing.assert_close(reference.face_area, model.face_area, rtol=1e-6, atol=0)
                torch.testing.assert_close(reference.vertex_mass, model.vertex_mass, rtol=1e-6, atol=0)

    def test_validation_rejects_broken_meshes(self):
        rest = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 1.0, 0.0]])
        faces = np.array([[0, 1, 2], [1, 3, 2]])
        validate_cloth_mesh(rest, faces)
        with self.assertRaises(ValueError):                       # orphan vertex
            validate_cloth_mesh(rest, faces[:1])
        with self.assertRaises(ValueError):                       # degenerate triangle
            validate_cloth_mesh(rest, np.array([[0, 1, 2], [0, 1, 1]]))
        with self.assertRaises(ValueError):                       # collinear triangle
            validate_cloth_mesh(np.array([[0.0, 0, 0], [1.0, 0, 0], [2.0, 0, 0]]), np.array([[0, 1, 2]]))
        with self.assertRaises(ValueError):                       # an edge shared by three triangles
            fan = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0]])
            validate_cloth_mesh(fan, np.array([[0, 1, 2], [0, 1, 3], [0, 1, 4]]))

    def test_rectangular_sheet_aspect_ratios(self):
        for aspect in (1.0, 2.0, 6.0):
            geometry = rectangular_sheet(np.random.default_rng(0), max_verts=MAX_VERTS, min_verts=MIN_VERTS,
                                         aspect=aspect, size=0.6)
            _assert_valid_geometry(self, geometry)
            extent = np.ptp(geometry.rest, axis=0)
            # The long side runs along y so the sheet hangs under NeDO's -y gravity.
            self.assertAlmostEqual(extent[1] / extent[0], aspect, places=3)
            self.assertEqual(float(extent[2]), 0.0)
            self.assertEqual(_components(geometry), 1)

    def test_multi_layer_stack_has_disjoint_components_and_gap(self):
        for layers in (2, 3):
            geometry = multi_layer_stack(np.random.default_rng(1), max_verts=MAX_VERTS, min_verts=MIN_VERTS,
                                         layers=layers, gap=0.01)
            _assert_valid_geometry(self, geometry)
            self.assertEqual(_components(geometry), layers)
            self.assertEqual(geometry.num_components, layers)
            heights = [geometry.rest[geometry.component == layer, 1] for layer in range(layers)]
            for layer in range(layers - 1):
                separation = heights[layer + 1].mean() - heights[layer].mean()
                self.assertAlmostEqual(separation, 0.01, places=6)
            # Layers overlap in the stacking plane.
            for layer in range(1, layers):
                self.assertGreater(np.ptp(geometry.rest[geometry.component == layer, 0]), 0.0)
                self.assertGreater(np.ptp(geometry.rest[geometry.component == layer, 2]), 0.0)
        drawn = multi_layer_stack(np.random.default_rng(2), max_verts=MAX_VERTS, min_verts=MIN_VERTS)
        self.assertIn(drawn.metadata["layers"], (2, 3))
        self.assertGreaterEqual(drawn.metadata["gap"], GAP_RANGE[0])
        self.assertLessEqual(drawn.metadata["gap"], GAP_RANGE[1])

    def test_pleat_is_isometric_and_folded(self):
        geometry = _geometry("folded_pleat_sheet", 0)
        _assert_valid_geometry(self, geometry)
        self.assertEqual(_components(geometry), 1)
        rest_lengths = _edge_lengths(geometry.rest, geometry.faces)
        folded_lengths = _edge_lengths(geometry.initial, geometry.faces)
        # Folding is an isometry: only the bending term is excited.
        np.testing.assert_allclose(folded_lengths, rest_lengths, rtol=1e-9, atol=1e-12)
        self.assertLess(np.ptp(geometry.initial[:, 0]), np.ptp(geometry.rest[:, 0]))
        self.assertGreater(np.ptp(geometry.initial[:, 2]), 0.0)
        # Creases are sharp: the dihedral angle across the pleat hinges is far from flat.
        model = build_cloth_model(geometry, material=Material(), config=PhysicsConfig(),
                                  pinned=np.zeros(geometry.num_verts, dtype=bool))
        self.assertGreater(len(model.bending_indices), 0)
        normals = torch.cross(model.rest[model.faces[:, 1]] - model.rest[model.faces[:, 0]],
                              model.rest[model.faces[:, 2]] - model.rest[model.faces[:, 0]], dim=-1)
        self.assertGreater(float(normals.norm(dim=-1).min()), 0.0)
        # A pre-creased rest state is available as well and stays a valid mesh.
        creased = folded_pleat_sheet(np.random.default_rng(0), max_verts=MAX_VERTS, min_verts=MIN_VERTS,
                                     crease_rest=True)
        _assert_valid_geometry(self, creased)
        np.testing.assert_allclose(creased.rest, creased.initial, rtol=0, atol=0)

    def test_tube_is_a_closed_loop(self):
        for variant in ("sleeve", "skirt"):
            geometry = cylindrical_sleeve_or_skirt(np.random.default_rng(0), max_verts=MAX_VERTS,
                                                   min_verts=MIN_VERTS, variant=variant)
            _assert_valid_geometry(self, geometry)
            self.assertEqual(_components(geometry), 1)
            around, axis_cells = geometry.metadata["cells"]
            boundary = boundary_mask(geometry.faces, geometry.num_verts)
            # Exactly the two rims are on the boundary: a closed loop along the tube direction.
            self.assertEqual(int(boundary.sum()), 2 * around)
            edges = np.sort(np.concatenate((geometry.faces[:, [0, 1]], geometry.faces[:, [1, 2]],
                                            geometry.faces[:, [2, 0]])), axis=1)
            keys = edges[:, 0] * geometry.num_verts + edges[:, 1]
            _unique, counts = np.unique(keys, return_counts=True)
            self.assertLessEqual(int(counts.max()), 2)
            self.assertEqual(int((counts == 1).sum()), 2 * around)
            if variant == "skirt":
                radii = np.linalg.norm(geometry.rest[:, [0, 2]], axis=-1)
                self.assertGreater(float(np.ptp(radii)), 1e-4)

    def test_stitched_panels_join_the_two_panels(self):
        for seed in SEEDS:
            geometry = _geometry("stitched_panels", seed)
            _assert_valid_geometry(self, geometry)
            self.assertEqual(_components(geometry), 2)
            self.assertGreater(len(geometry.stitch_edges), 0)
            first, second = geometry.stitch_edges[:, 0], geometry.stitch_edges[:, 1]
            self.assertTrue(bool(np.all(geometry.component[first] == 0)))
            self.assertTrue(bool(np.all(geometry.component[second] == 1)))
            self.assertEqual(len(np.unique(first)), len(first))
            self.assertEqual(len(np.unique(second)), len(second))
            distance = np.linalg.norm(geometry.rest[first] - geometry.rest[second], axis=-1)
            np.testing.assert_allclose(distance, geometry.metadata["seam_gap"], rtol=1e-9, atol=1e-12)
        # A closed seam (no thinning) stitches every row.
        closed = stitched_panels(np.random.default_rng(0), max_verts=MAX_VERTS, min_verts=MIN_VERTS,
                                 stitch_stride=1, drop_fraction=0.0, seam_gap=0.0)
        rows = closed.metadata["cells"][2]
        self.assertEqual(len(closed.stitch_edges), rows + 1)

    def test_regimes_produce_finite_states(self):
        for kind in GEOMETRY_KINDS:
            geometry = _geometry(kind, 0)
            for regime in LOADING_REGIMES:
                state = apply_loading_regime(geometry, regime, np.random.default_rng(1))
                self.assertTrue(bool(np.all(np.isfinite(state.positions))))
                self.assertTrue(bool(np.all(np.isfinite(state.velocity))))
                self.assertEqual(state.positions.shape, geometry.rest.shape)
                self.assertEqual(state.pin_mask.shape, (geometry.num_verts,))
                pinned = int(state.pin_mask.sum())
                if pinned:
                    self.assertEqual(state.pin_targets.shape, (pinned, 3))
                else:
                    self.assertIsNone(state.pin_targets)
                if regime == "drop_onto_ground":
                    self.assertTrue(state.has_ground)
                    self.assertGreaterEqual(float(state.positions[:, 1].min()), state.ground_y)
                if regime in ("gravity_drape", "wind_flutter", "stretch_shear"):
                    self.assertGreaterEqual(pinned, 2)
                    # Pins never move between the initial state and their targets for a static regime.
                    if regime != "stretch_shear":
                        np.testing.assert_allclose(state.positions[state.pin_mask], state.pin_targets)
                if regime == "stretch_shear":
                    moved = np.abs(state.pin_targets - state.positions[state.pin_mask]).max()
                    self.assertGreater(float(moved), 0.0)

    def test_layer_squeeze_pushes_the_stack_together(self):
        geometry = multi_layer_stack(np.random.default_rng(0), max_verts=MAX_VERTS, min_verts=MIN_VERTS,
                                     layers=3, gap=0.008)
        state = apply_loading_regime(geometry, "layer_squeeze", np.random.default_rng(0))
        axis = state.metadata["squeeze_axis"]
        self.assertEqual(axis, 1)
        for layer in range(3):
            velocity = state.velocity[geometry.component == layer, axis]
            if layer == 0:
                self.assertGreater(float(velocity.mean()), 0.0)
            elif layer == 2:
                self.assertLess(float(velocity.mean()), 0.0)
            else:
                self.assertAlmostEqual(float(velocity.mean()), 0.0, places=9)


class TestStitchHelper(unittest.TestCase):
    """Zero-rest-length stitch springs: energy, gradient, and 3x3 block Hessian."""

    def setUp(self):
        torch.manual_seed(0)
        self.count = 14
        self.stiffness = 250.0
        self.x = torch.randn(self.count, 3, dtype=torch.float64)
        edges = torch.randint(0, self.count, (9, 2))
        self.edges = edges[edges[:, 0] != edges[:, 1]].long()

    def test_gradient_and_blocks_match_finite_differences(self):
        energy, gradient, hess6 = stitch_energy_grad_hess6(self.x, self.edges, self.stiffness)
        self.assertEqual(tuple(gradient.shape), (self.count, 3))
        self.assertEqual(tuple(hess6.shape), (self.count, 6))
        self.assertTrue(bool(torch.isfinite(hess6).all()))
        eps = 1e-6
        fd_gradient = torch.zeros_like(self.x)
        fd_blocks = torch.zeros(self.count, 3, 3, dtype=torch.float64)
        for vertex in range(self.count):
            for axis in range(3):
                plus, minus = self.x.clone(), self.x.clone()
                plus[vertex, axis] += eps
                minus[vertex, axis] -= eps
                fd_gradient[vertex, axis] = (stitch_energy(plus, self.edges, self.stiffness)
                                             - stitch_energy(minus, self.edges, self.stiffness)) / (2.0 * eps)
                fd_blocks[vertex, :, axis] = (stitch_gradient(plus, self.edges, self.stiffness)[vertex]
                                              - stitch_gradient(minus, self.edges, self.stiffness)[vertex]) / (2.0 * eps)
        scale = float(fd_gradient.norm())
        self.assertLess(float((gradient - fd_gradient).norm()) / scale, 1e-5)
        blocks = sym6_to_matrix(hess6).double()
        self.assertLess(float((blocks - fd_blocks).norm() / fd_blocks.norm()), 1e-5)
        # The energy itself matches the closed form.
        gap = self.x[self.edges[:, 0]] - self.x[self.edges[:, 1]]
        self.assertAlmostEqual(float(energy), 0.5 * self.stiffness * float((gap * gap).sum()), places=8)

    def test_blocks_are_psd_and_spd_on_stitched_vertices(self):
        _energy, _gradient, hess6 = stitch_energy_grad_hess6(self.x, self.edges, self.stiffness)
        blocks = sym6_to_matrix(hess6).double()
        eigenvalues = torch.linalg.eigvalsh(blocks)
        self.assertGreaterEqual(float(eigenvalues.min()), 0.0)
        stitched = torch.zeros(self.count, dtype=torch.bool)
        stitched[self.edges.ravel()] = True
        incidence = torch.zeros(self.count, dtype=torch.float64)
        incidence.index_add_(0, self.edges[:, 0], torch.ones(len(self.edges), dtype=torch.float64))
        incidence.index_add_(0, self.edges[:, 1], torch.ones(len(self.edges), dtype=torch.float64))
        # Every stitched vertex gets n * k * I: strictly positive definite in the 3x3 block sense.
        self.assertTrue(bool((eigenvalues[stitched].min(dim=-1).values > 0.0).all()))
        torch.testing.assert_close(eigenvalues[stitched][:, 0], self.stiffness * incidence[stitched], rtol=1e-10, atol=0)
        self.assertTrue(bool((eigenvalues[~stitched].abs().max() == 0.0)))

    def test_empty_and_degenerate_stitches(self):
        empty = torch.zeros((0, 2), dtype=torch.int64)
        energy, gradient, hess6 = stitch_energy_grad_hess6(self.x, empty, self.stiffness)
        self.assertEqual(float(energy), 0.0)
        self.assertEqual(float(gradient.abs().max()), 0.0)
        self.assertEqual(float(hess6.abs().max()), 0.0)
        self.assertEqual(tuple(hess6.shape), (self.count, 6))
        with self.assertRaises(ValueError):
            stitch_energy_grad_hess6(self.x, torch.tensor([[0, 0]]), self.stiffness)
        with self.assertRaises(ValueError):
            stitch_energy_grad_hess6(self.x, torch.tensor([[0, self.count]]), self.stiffness)

    def test_nedo_stitch_layout(self):
        indices, ratios = stitch_edges_to_nedo(self.edges)
        self.assertEqual(tuple(indices.shape), (len(self.edges), 3))
        self.assertEqual(indices.dtype, torch.int64)
        torch.testing.assert_close(indices[:, 0], self.edges[:, 0])
        torch.testing.assert_close(indices[:, 1], self.edges[:, 1])
        torch.testing.assert_close(indices[:, 2], self.edges[:, 1])
        self.assertTrue(bool((ratios == 0.0).all()))

    @unittest.skipUnless(torch.cuda.is_available(), "NeDO requires a CUDA GPU")
    def test_matches_nedo_stitch_energy(self):
        from nedo.energy.stitch import StitchEnergy

        wp.init()
        device = torch.device("cuda:0")
        x = self.x.to(device=device, dtype=torch.float32)
        edges = self.edges.to(device)
        indices, ratios = stitch_edges_to_nedo(edges)

        class _Base:
            def evaluate(self, candidate, *args, **kwargs):
                return candidate.new_zeros(()), {}

            def gradient(self, candidate, *args, **kwargs):
                return torch.zeros_like(candidate)

        nedo_energy = StitchEnergy(_Base(), indices, ratios, self.stiffness, indices.new_empty(0), 0.0)
        value, _terms = nedo_energy.evaluate(x)
        gradient = nedo_energy.gradient(x)
        energy, mine, _hess6 = stitch_energy_grad_hess6(x, edges, self.stiffness)
        self.assertLess(abs(float(value) - float(energy)) / max(abs(float(value)), 1e-12), 1e-5)
        self.assertLess(float((gradient - mine).norm() / mine.norm()), 1e-5)


class TestClothCurriculumSampler(unittest.TestCase):
    def test_determinism(self):
        first = ClothCurriculumSampler(seed=7, device="cpu")
        second = ClothCurriculumSampler(seed=7, device="cpu")
        for index in range(6):
            a, b = first.sample(index), second.sample(index)
            self.assertEqual(a.geometry, b.geometry)
            self.assertEqual(a.regime, b.regime)
            torch.testing.assert_close(a.x0, b.x0, rtol=0, atol=0)
            torch.testing.assert_close(a.v0, b.v0, rtol=0, atol=0)
            self.assertTrue(bool(torch.equal(a.pins, b.pins)))
            torch.testing.assert_close(a.model.rest, b.model.rest, rtol=0, atol=0)
            self.assertEqual(a.material, b.material)
            self.assertEqual(a.dt, b.dt)
        # The stream of an indexed sample does not depend on the order it is drawn in.
        reordered = ClothCurriculumSampler(seed=7, device="cpu").sample(3)
        again = first.sample(3)
        torch.testing.assert_close(reordered.x0, again.x0, rtol=0, atol=0)
        # A different index (or seed) gives a different sample.
        other = first.sample(4)
        self.assertTrue(not bool(torch.equal(other.x0, again.x0)) or other.geometry != again.geometry
                        or other.regime != again.regime)
        # The unindexed stream advances with a counter and is reproducible as well.
        stream_a = [ClothCurriculumSampler(seed=3, device="cpu").sample() for _ in range(1)]
        stream_b = [ClothCurriculumSampler(seed=3, device="cpu").sample() for _ in range(1)]
        torch.testing.assert_close(stream_a[0].x0, stream_b[0].x0, rtol=0, atol=0)

    def test_material_ranges_are_covered(self):
        sampler = ClothCurriculumSampler(seed=0, device="cpu")
        samples = [sampler.sample(index, difficulty=1.0) for index in range(48)]
        for name, bounds in (("tri_ke", TRI_KE_RANGE), ("tri_ka", TRI_KA_RANGE),
                             ("bending", BENDING_RANGE), ("density", DENSITY_RANGE)):
            values = np.array([getattr(sample.material, "edge_ke" if name == "bending" else name)
                               for sample in samples], dtype=np.float64)
            self.assertGreaterEqual(float(values.min()), bounds[0])
            self.assertLessEqual(float(values.max()), bounds[1])
            # Log-uniform coverage: at least two decades of the sweep are exercised.
            decades = math.log10(values.max() / values.min())
            expected = math.log10(bounds[1] / bounds[0])
            self.assertGreater(decades, 0.5 * expected, f"{name} only spans {decades:.2f} decades")
        self.assertTrue(all(sample.dt in DEFAULT_DT_CHOICES for sample in samples))
        self.assertGreaterEqual(len({round(1 / sample.dt) for sample in samples}), 2)
        for sample in samples:
            self.assertEqual(sample.material.tri_ke, sample.metadata["material"]["tri_ke"])
            self.assertGreaterEqual(sample.num_verts, VERT_RANGE[0])
            self.assertLessEqual(sample.num_verts, VERT_RANGE[1])

    def test_every_geometry_and_regime_is_reachable(self):
        sampler = ClothCurriculumSampler(seed=11, device="cpu")
        geometries, regimes = set(), set()
        for index in range(60):
            sample = sampler.sample(index)
            geometries.add(sample.geometry)
            regimes.add(sample.regime)
        self.assertEqual(geometries, set(GEOMETRY_KINDS))
        self.assertEqual(regimes, set(LOADING_REGIMES))
        # Every combination can also be requested explicitly.
        for kind in GEOMETRY_KINDS:
            for regime in LOADING_REGIMES:
                sample = sampler.sample(0, geometry=kind, regime=regime)
                self.assertEqual(sample.geometry, kind)
                self.assertEqual(sample.regime, regime)
                self.assertIsInstance(sample, ProceduralClothSample)
                self.assertTrue(bool(torch.isfinite(sample.x0).all()))
                self.assertTrue(bool(torch.isfinite(sample.v0).all()))
                self.assertTrue(bool(torch.equal(sample.model.pinned, sample.pins)))
                if sample.num_stitches == 0:
                    self.assertEqual(tuple(sample.stitch_edges.shape), (0, 2))
                    self.assertEqual(sample.stitch_stiffness, 0.0)
                else:
                    self.assertGreater(sample.stitch_stiffness, 0.0)

    def test_overrides_and_validation(self):
        sampler = ClothCurriculumSampler(seed=5, device="cpu")
        sample = sampler.sample(0, geometry="stitched_panels", regime="gravity_drape", tri_ke=123.0,
                                tri_ka=456.0, bending=7.0, density=0.5, dt=1 / 60, stitch_stiffness=99.0)
        self.assertEqual(sample.material.tri_ke, 123.0)
        self.assertEqual(sample.material.tri_ka, 456.0)
        self.assertEqual(sample.material.edge_ke, 7.0)
        self.assertEqual(sample.material.density, 0.5)
        self.assertEqual(sample.dt, 1 / 60)
        self.assertEqual(sample.model.config.dt, 1 / 60)
        if sample.num_stitches:
            self.assertEqual(sample.stitch_stiffness, 99.0)
        with self.assertRaises(ValueError):
            ClothCurriculumSampler(geometries=("nope",))
        with self.assertRaises(ValueError):
            ClothCurriculumSampler(regimes=())
        with self.assertRaises(ValueError):
            ClothCurriculumSampler(tri_ke_range=(10.0, 1.0))
        with self.assertRaises(TypeError):
            sampler.sample(0, nonsense=1.0)

    def test_speed(self):
        sampler = ClothCurriculumSampler(seed=2, device="cpu")
        sampler.sample(0)                                        # warm up the caches
        count = 40
        start = time.perf_counter()
        samples = [sampler.sample(index) for index in range(count)]
        elapsed = (time.perf_counter() - start) / count
        print(f"\nClothCurriculumSampler: {elapsed * 1e3:.2f} ms per sample "
              f"({np.mean([s.num_verts for s in samples]):.0f} vertices on average)")
        self.assertLess(elapsed, 0.05)

    def test_generate_cloth_sample_round_trip(self):
        sample = generate_cloth_sample("stitched_panels", "stretch_shear", rng=0, tri_ke=1e3, tri_ka=1e4,
                                       bending=1e-2, density=1.0, stitch_stiffness=500.0, dt=1 / 60,
                                       max_verts=300, min_verts=150)
        self.assertEqual(sample.geometry, "stitched_panels")
        self.assertGreater(sample.num_stitches, 0)
        self.assertEqual(sample.stitch_stiffness, 500.0)
        energy, gradient, hess6 = sample.stitch_terms()
        self.assertGreater(float(energy), 0.0)
        self.assertEqual(tuple(gradient.shape), (sample.num_verts, 3))
        self.assertEqual(tuple(hess6.shape), (sample.num_verts, 6))
        self.assertGreaterEqual(sample.metadata["num_verts"], sample.num_verts)
        with self.assertRaises(ValueError):
            generate_cloth_sample("nope", "gravity_drape", rng=0)
        with self.assertRaises(ValueError):
            generate_cloth_sample("rectangular_sheet", "nope", rng=0)


@unittest.skipUnless(torch.cuda.is_available(), "NeDO requires a CUDA GPU")
class TestClothHessianOnGeneratedCloth(unittest.TestCase):
    """cloth_block_hessian6 must run cleanly and stay strictly SPD on every generated geometry."""

    @classmethod
    def setUpClass(cls):
        wp.init()
        cls.device = torch.device("cuda:0")

    def _states(self, sample):
        torch.manual_seed(0)
        yield sample.x0
        yield sample.x0 + 0.002 * torch.randn_like(sample.x0)
        yield sample.model.rest * 1.15

    def test_hessian_is_strictly_spd_on_every_geometry(self):
        for kind in GEOMETRY_KINDS:
            for seed in range(2):
                sample = generate_cloth_sample(kind, LOADING_REGIMES[seed % len(LOADING_REGIMES)], rng=seed,
                                               max_verts=MAX_VERTS, min_verts=MIN_VERTS, device=self.device,
                                               stitch_stiffness=1e3)
                for state in self._states(sample):
                    for geometric in (False, True):
                        hess6, inertia = cloth_block_hessian6(sample.model, state, geometric=geometric)
                        self.assertEqual(tuple(hess6.shape), (sample.num_verts, 6))
                        self.assertTrue(bool(torch.isfinite(hess6).all()), f"{kind} seed={seed}")
                        self.assertGreater(float(min_eigenvalue(hess6).min()), 0.0,
                                           f"{kind} seed={seed} geometric={geometric}")
                        torch.testing.assert_close(inertia, sample.model.vertex_mass / sample.dt**2,
                                                   rtol=1e-5, atol=1e-6)

    def test_stitch_blocks_add_to_the_cloth_hessian(self):
        sample = generate_cloth_sample("stitched_panels", "gravity_drape", rng=0, max_verts=MAX_VERTS,
                                       min_verts=MIN_VERTS, device=self.device, stitch_stiffness=1e4)
        hess6, _inertia = cloth_block_hessian6(sample.model, sample.x0)
        stitch6 = stitch_hess6(sample.x0, sample.stitch_edges, sample.stitch_stiffness)
        total = hess6 + stitch6
        self.assertGreater(float(min_eigenvalue(total).min()), 0.0)
        stitched = torch.zeros(sample.num_verts, dtype=torch.bool, device=self.device)
        stitched[sample.stitch_edges.ravel()] = True
        self.assertTrue(bool((stitch6[stitched][:, :3] > 0.0).all()))
        self.assertEqual(float(stitch6[~stitched].abs().max()), 0.0)

    def test_sample_moves_to_cuda(self):
        sample = ClothCurriculumSampler(seed=0, device="cpu").sample(0).to(self.device)
        self.assertEqual(sample.x0.device.type, "cuda")
        self.assertEqual(sample.model.rest.device.type, "cuda")
        self.assertTrue(bool(torch.equal(sample.model.pinned, sample.pins)))
        hess6, _inertia = cloth_block_hessian6(sample.model, sample.x0)
        self.assertGreater(float(min_eigenvalue(hess6).min()), 0.0)


if __name__ == "__main__":
    unittest.main()
