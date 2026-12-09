from .fused import FusedOptimizer
from .network import LearnedOptimizer, MeshGraph


def build_optimizer(
    width: int = 96, depth: int = 1, initial_scale: float = 1e-4, *, multigrid: bool = False,
):
    if multigrid:
        from .multigrid import MultigridOptimizer

        return MultigridOptimizer(width=width, depth=depth, initial_scale=initial_scale)
    return LearnedOptimizer(width=width, depth=depth, initial_scale=initial_scale)


def fused_backend(network, graph=None):
    if FusedOptimizer.supports(network):
        return FusedOptimizer
    if getattr(network, "multigrid", False):
        from .fused_multigrid import FusedMultigridOptimizer

        if FusedMultigridOptimizer.supports(network, graph):
            return FusedMultigridOptimizer
    return None


__all__ = ["FusedOptimizer", "LearnedOptimizer", "MeshGraph", "build_optimizer", "fused_backend"]
