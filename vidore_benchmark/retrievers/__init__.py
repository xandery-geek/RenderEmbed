from importlib import import_module

from .base_vision_retriever import BaseVisionRetriever
from .bm25_retriever import BM25Retriever

__all__ = [
    "BaseVisionRetriever",
    "BM25Retriever",
    "RenderQwen2_5Retriever",
]


def __getattr__(name: str):
    modules = {
        "RenderQwen2_5Retriever": ".renderqwen2_5_retriever",
    }
    if name not in modules:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(modules[name], __name__), name)
    globals()[name] = value
    return value
