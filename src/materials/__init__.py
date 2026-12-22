"""Material optimization benchmark and inference package.

Kept intentionally lightweight so CPU unit tests and GUI discovery do not
import Sionna RT, Mitsuba, or Dr.Jit unless ray-tracing is actually executed.
"""

from __future__ import annotations

MATERIAL_METHODS: tuple[str, ...] = (
    "bo",
    "adam",
    "lbfgsb",
    "pso",
    "pso_adam",
    "bo_categorical",
)

CONTINUOUS_METHODS: tuple[str, ...] = (
    "bo",
    "adam",
    "lbfgsb",
    "pso",
    "pso_adam",
)

__all__ = ["MATERIAL_METHODS", "CONTINUOUS_METHODS"]
