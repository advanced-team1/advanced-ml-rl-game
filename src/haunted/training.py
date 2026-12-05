"""Shared training outputs. Member 3 will add the experiment runner."""

from dataclasses import dataclass

from .agents import Policy


@dataclass(frozen=True, slots=True)
class ConvergencePoint:
    index: int
    value: float


@dataclass(frozen=True, slots=True)
class TrainingResult:
    policy: Policy
    convergence_metric: str
    convergence: tuple[ConvergencePoint, ...]
    training_seconds: float
