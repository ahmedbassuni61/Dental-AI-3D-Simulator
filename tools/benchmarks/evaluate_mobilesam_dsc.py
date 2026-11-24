#!/usr/bin/env python3
"""Backward-compatibility forwarding shim for MobileSAM DSC evaluation.

Canonical implementation: `dinodental.models.sam.evaluate_dsc`
"""
from dinodental.models.sam.evaluate_dsc import *

if __name__ == "__main__":
    from dinodental.models.sam.evaluate_dsc import main
    main()
