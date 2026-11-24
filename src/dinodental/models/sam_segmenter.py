"""Backward-compatibility shim for SamToothSegmenter.

Canonical location: `dinodental.models.sam.segmenter`
"""

from __future__ import annotations

from .sam.segmenter import SamToothSegmenter, load_ultralytics_sam

__all__ = ["SamToothSegmenter", "load_ultralytics_sam"]
