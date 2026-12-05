"""Value Iteration implementation belongs to Member 2."""

from ..environment import TransitionModel
from ..training import TrainingResult


def train(
    model: TransitionModel, *, discount: float, tolerance: float, max_sweeps: int
) -> TrainingResult:
    """Plan from a model and record a Bellman residual for each sweep."""
    raise NotImplementedError("Member 2: implement Value Iteration and policy extraction")
