"""Diagnostic reductions for the pinned trainer. Import only in its isolated worker."""

import torch
import warp as wp

from nedo.energy.kernels import EnergyTrajectory, trajectory_gradient, trajectory_total_energy
from nedo.train.batch import _TOTAL_ENERGY_BINS, BatchedEnergy, _physical_gradient_batch, _physical_total_energy_batch
from nedo.warp_utils import from_torch, warp_stream

# The release train/batch.py disables FMA. A unique module otherwise restores
# Warp defaults, changing the analytical terms before the reduction even runs.
_MATH = ("enable_backward", "fuse_fp", "fast_math")
_ORIGINAL = _physical_gradient_batch.module.options
if any(_physical_total_energy_batch.module.options[k] != _ORIGINAL[k] for k in _MATH):
    raise RuntimeError("gradient and energy no longer share arithmetic options")

# Per thread, at most one vertex + three triangle + four bending + four contact contributions.
_OPTIONS = {
    **{k: _ORIGINAL[k] for k in _MATH},
    "deterministic": wp.DeterministicMode.RUN_TO_RUN,
    "deterministic_max_records": 12,
}


@wp.kernel(module="unique", module_options=_OPTIONS)
def _gradient(t: EnergyTrajectory):
    trajectory_gradient(wp.tid(), t)


@wp.kernel(module="unique", module_options=_OPTIONS)
def _total(t: EnergyTrajectory):
    trajectory_total_energy(wp.tid(), t)


class CheckedEnergy(BatchedEnergy):
    """Expose one trajectory at a time to Warp. Keep the original analytical functions."""

    errors = []
    step = 0
    arithmetic = {k: _OPTIONS[k] for k in _MATH}

    @torch.no_grad()
    def _reduce(self, candidate, inertial, current, rows=None, out=None, values=None):
        gradient = torch.zeros_like(candidate) if out is None else out.zero_()
        offset = 0
        with wp.ScopedStream(warp_stream(candidate.device), sync_enter=False, sync_exit=False):
            for row, (episode, n) in enumerate(zip(self.episodes, self.sizes, strict=True)):
                span = slice(offset, offset + n)
                offset += n
                if rows is not None and row not in rows:
                    continue
                state = episode.state
                traj = episode.solver.energy.build_trajectory(
                    state.body_contact,
                    state.collision_snapshot.contacts,
                    self.body_stiffness,
                    self.cloth_stiffness if episode.cloth_contact else 0.0,
                )
                if traj.count != self.counts[row]:
                    raise ValueError("cached and rebuilt trajectory lengths differ")
                traj.x = from_torch(candidate[span], dtype=wp.vec3)
                traj.inertial = from_torch(state.inertial if inertial is None else inertial[span], dtype=wp.vec3)
                traj.current = from_torch(state.positions if current is None else current[span], dtype=wp.vec3)
                traj.summed_gradient = from_torch(gradient[span], dtype=wp.vec3)
                if values is not None:
                    traj.values = from_torch(values[row : row + 1])
                wp.launch(_total if values is not None else _gradient, traj.count, inputs=[traj])
        return gradient

    def _check(self, field, native, fixed):
        a, b = native.double(), fixed.double()
        error = float((a - b).norm() / a.norm().clamp_min(1e-12))
        if not error <= 1e-5:
            diff = (a - b).abs()
            diff = diff if diff.ndim == 1 else torch.stack([row.norm() for row in diff.split(self.sizes)])
            row = int(diff.argmax())
            episode = self.episodes[row]
            raise ValueError(
                f"same-input parity failed at step {self.step}, {field}, relative error {error}, "
                f"largest residual at row {row}, garment {episode.sequence.garment}, frame {episode.state.frame}"
            )
        self.errors.append(error)

    def gradient(self, candidate, inertial=None, current=None, rows=None, out=None):
        native = super().gradient(candidate, inertial, current, rows)
        fixed = self._reduce(candidate, inertial, current, rows, out)
        self._check("gradient", native, fixed)
        return fixed

    def total_and_gradient(self, candidate, inertial=None, current=None):
        native_total, native_grad = super().total_and_gradient(candidate, inertial, current)
        values = candidate.new_zeros((len(self.sizes), _TOTAL_ENERGY_BINS))
        gradient = self._reduce(candidate, inertial, current, values=values)
        total = values.sum(-1)
        self._check("energy", native_total, total)
        self._check("proposal_gradient", native_grad, gradient)
        return total, gradient
