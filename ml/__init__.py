"""MedJEPA ML restoration package with lazy heavy-model re-exports."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ml.enhancer import IJepaEnhancer
    from ml.noise import apply_medical_noise

__all__ = ["IJepaEnhancer", "apply_medical_noise"]


def __getattr__(name: str) -> Any:
    """Lazily expose package-level symbols without eagerly importing transformers/peft."""
    if name == "IJepaEnhancer":
        from ml.enhancer import IJepaEnhancer

        return IJepaEnhancer
    if name == "apply_medical_noise":
        from ml.noise import apply_medical_noise

        return apply_medical_noise
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
