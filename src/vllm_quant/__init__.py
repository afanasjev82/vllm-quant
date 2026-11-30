"""Recipe-driven quantization of Hugging Face models into compressed-tensors checkpoints for vLLM."""

from __future__ import annotations

from .errors import VllmQuantError
from .recipes import Recipe, load_recipe, load_recipes
from .schemes import SCHEMES, Scheme, resolve_scheme

__all__ = [
    "SCHEMES",
    "VllmQuantError",
    "Recipe",
    "Scheme",
    "load_recipe",
    "load_recipes",
    "resolve_scheme",
]

__version__ = "0.1.0"
