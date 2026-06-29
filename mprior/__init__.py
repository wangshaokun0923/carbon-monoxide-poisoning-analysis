"""M_prior: cross-hospital DNS risk prediction with adaptive multi-source fusion.

Reference implementation accompanying the paper. The public API exposes a
single orchestrator class; see ``unified_framework.UnifiedCrossHospitalFramework``
and the top-level ``scripts/`` entry points for details.
"""

from __future__ import annotations

__version__ = "1.0.0"

from .unified_framework import UnifiedCrossHospitalFramework

__all__ = ["UnifiedCrossHospitalFramework"]
