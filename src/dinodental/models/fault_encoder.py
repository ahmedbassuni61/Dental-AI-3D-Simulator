"""Backward-compatibility shim for fault_encoder.

Canonical location: `dinodental.models.caries.fault_encoder`
"""
from __future__ import annotations

from .caries.fault_encoder import (
    assign_detected_faults_to_teeth,
    attach_faults_to_instances,
)

__all__ = [
    "assign_detected_faults_to_teeth",
    "attach_faults_to_instances",
]
