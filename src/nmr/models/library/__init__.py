"""Hand-built models, kept in the repository.

`src/nmr/models/experiments/` is where the agent loop writes what the
researcher invents, and it is gitignored: that code lives only on the machine
that ran it. Models written by hand go here instead, so they are versioned,
tested and reviewable.
"""

from __future__ import annotations

from . import peakformer  # noqa: F401  (registers the model)
from . import pooled  # noqa: F401

__all__ = ["peakformer", "pooled"]
