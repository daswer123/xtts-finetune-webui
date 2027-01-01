"""PyTorch 2.6+ compatibility helpers for loading XTTS checkpoints.

PyTorch 2.6 changed ``torch.load`` default from ``weights_only=False`` to
``weights_only=True``, which breaks loading Coqui XTTS / DVAE / speaker
checkpoints containing custom config objects.
"""

from __future__ import annotations

import inspect
from functools import wraps
from typing import Any

_PATCHED = False


def _supports_weights_only(fn: Any) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    return "weights_only" in sig.parameters


def patch_torch_load(torch_module: Any | None = None) -> bool:
    """Idempotently default ``torch.load(..., weights_only=False)`` when omitted.

    Returns ``True`` if a patch was applied, ``False`` if already patched or
    if ``torch.load`` does not accept ``weights_only``.
    """
    global _PATCHED
    if torch_module is None:
        import torch as torch_module

    orig_load = torch_module.load
    if getattr(orig_load, "_xtts_weights_only_patched", False):
        _PATCHED = True
        return False

    if not _supports_weights_only(orig_load):
        return False

    @wraps(orig_load)
    def _patched_load(*args: Any, **kwargs: Any) -> Any:
        kwargs.setdefault("weights_only", False)
        return orig_load(*args, **kwargs)

    _patched_load._xtts_weights_only_patched = True  # type: ignore[attr-defined]
    _patched_load._xtts_orig_load = orig_load  # type: ignore[attr-defined]
    torch_module.load = _patched_load
    _PATCHED = True
    return True


def safe_torch_load(path: Any, map_location: Any = "cpu", weights_only: bool = False, torch_module: Any | None = None) -> Any:
    """Load a checkpoint across both PyTorch <2.6 and PyTorch >=2.6."""
    if torch_module is None:
        import torch as torch_module

    kwargs: dict[str, Any] = {"map_location": map_location}
    if _supports_weights_only(torch_module.load):
        kwargs["weights_only"] = weights_only
    return torch_module.load(path, **kwargs)
