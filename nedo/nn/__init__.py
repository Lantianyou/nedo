from .fused import FusedOptimizer
from .network import LearnedOptimizer, MeshGraph


def build_optimizer(
    width: int = 96,
    depth: int = 1,
    initial_scale: float = 1e-4,
    *,
    multigrid: bool = False,
    **kwargs,
):
    if multigrid:
        from .multigrid import MultigridOptimizer

        return MultigridOptimizer(width=width, depth=depth, initial_scale=initial_scale, **kwargs)
    return LearnedOptimizer(width=width, depth=depth, initial_scale=initial_scale)


def fused_backend(network, graph=None):
    if FusedOptimizer.supports(network):
        return FusedOptimizer
    if getattr(network, "multigrid", False):
        from .fused_multigrid import FusedMultigridOptimizer

        if FusedMultigridOptimizer.supports(network, graph):
            return FusedMultigridOptimizer
        from .fused_multigrid_v2 import FusedMultigridOptimizerV2

        if FusedMultigridOptimizerV2.supports(network, graph):
            return FusedMultigridOptimizerV2
    return None


__all__ = ["FusedOptimizer", "LearnedOptimizer", "MeshGraph", "build_optimizer", "fused_backend"]
