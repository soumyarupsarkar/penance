"""Built-in model adapters and the adapter registration API."""

from .generic import GenericHFAdapter
from .inkling2 import Inkling2LoopAdapter
from .registry import ModelAdapter, detect_model_adapter, get_model_adapter, register_model_adapter

register_model_adapter(GenericHFAdapter.name, GenericHFAdapter)
register_model_adapter(Inkling2LoopAdapter.name, Inkling2LoopAdapter)

__all__ = [
    "GenericHFAdapter",
    "Inkling2LoopAdapter",
    "ModelAdapter",
    "detect_model_adapter",
    "get_model_adapter",
    "register_model_adapter",
]
