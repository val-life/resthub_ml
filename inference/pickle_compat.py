"""Register the old neighbor class path needed by the packaged pickle file."""

from __future__ import annotations

import sys
import types

from . import neighbors


def register_legacy_pickle_modules() -> None:
    """Map the saved ``stage2.neighbors`` path to the inference implementation.

    The deployed source has no stage-named packages. The existing joblib file
    records the old path, so expose a small in-memory module alias while loading
    it instead of retaining obsolete source folders or rewriting the artifact.
    """
    legacy_package = sys.modules.get("stage2")
    if legacy_package is None:
        legacy_package = types.ModuleType("stage2")
        legacy_package.__path__ = []  # type: ignore[attr-defined]
        sys.modules["stage2"] = legacy_package
    elif not hasattr(legacy_package, "__path__"):
        raise RuntimeError(
            "Cannot load the model bundle because module name 'stage2' is already in use."
        )

    sys.modules["stage2.neighbors"] = neighbors
    legacy_package.neighbors = neighbors
