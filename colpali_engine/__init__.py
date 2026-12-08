from . import models

__all__ = models.__all__


def __getattr__(name: str):
    value = getattr(models, name)
    globals()[name] = value
    return value
