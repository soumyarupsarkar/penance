"""Built-in model adapters and the adapter registration API."""

from .generic import GenericHFAdapter
from .inkling2 import Inkling2LoopAdapter
from .qwen4 import Qwen4MoeAdapter
from .registry import ModelAdapter, detect_model_adapter, get_model_adapter, register_model_adapter

register_model_adapter(GenericHFAdapter.name, GenericHFAdapter)
register_model_adapter(Inkling2LoopAdapter.name, Inkling2LoopAdapter)
register_model_adapter(Qwen4MoeAdapter.name, Qwen4MoeAdapter)
register_model_adapter("qwen4_moe_text", Qwen4MoeAdapter)

__all__ = [
    "GenericHFAdapter",
    "Inkling2LoopAdapter",
    "ModelAdapter",
    "Qwen4MoeAdapter",
    "detect_model_adapter",
    "get_model_adapter",
    "register_model_adapter",
]
