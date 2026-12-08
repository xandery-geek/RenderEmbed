from . import retrievers

__all__ = retrievers.__all__


def __getattr__(name: str):
    value = getattr(retrievers, name)
    globals()[name] = value
    return value
