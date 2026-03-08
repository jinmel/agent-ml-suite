"""Model registry for Timeboost bid prediction models.

Use the ``@register_model`` decorator to register a model class::

    from models import register_model
    from model import Model

    @register_model("my_model")
    class MyModel(Model):
        ...

Then use ``get_all_models()`` or ``get_model(name)`` to retrieve them.
"""

from __future__ import annotations

import importlib
import pkgutil
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from model import Model

MODEL_REGISTRY: dict[str, type[Model]] = {}


def register_model(name: str):
    """Decorator to register a Model subclass in the global registry."""

    def decorator(cls):
        cls.name = name
        MODEL_REGISTRY[name] = cls
        return cls

    return decorator


def get_all_models() -> dict[str, type[Model]]:
    """Import all modules in the models/ package and return the registry.

    Each module is imported to trigger ``@register_model`` decorators.
    """
    import models as models_pkg

    for _, mod_name, _ in pkgutil.iter_modules(models_pkg.__path__):
        importlib.import_module(f"models.{mod_name}")
    return dict(MODEL_REGISTRY)


def get_model(name: str) -> type[Model]:
    """Get a specific registered model class by name."""
    get_all_models()
    if name not in MODEL_REGISTRY:
        raise KeyError(
            f"Model {name!r} not found. Available: {list(MODEL_REGISTRY.keys())}"
        )
    return MODEL_REGISTRY[name]
