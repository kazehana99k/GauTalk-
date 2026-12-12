"""Head-Motion Plan S design-stage interfaces.

The package is deliberately renderer-free.  It wraps frozen Round294/295
artifacts and exposes small, testable contracts for memory, hazard scoring,
sampling, execution adaptation, style probing, metrics, and controls.
"""

from .controls import ClipSlice, ControlResult, make_control
from .executor_adapter import FrozenTGExecutorAdapter
from .hazard import CausalityAudit, FrozenHazard
from .memory_builder import MotionMemory, load_existing_macron_memory
from .sampler import LambdaTemperatureSampler

__all__ = [
    "CausalityAudit",
    "ClipSlice",
    "ControlResult",
    "FrozenHazard",
    "FrozenTGExecutorAdapter",
    "LambdaTemperatureSampler",
    "MotionMemory",
    "load_existing_macron_memory",
    "make_control",
]
