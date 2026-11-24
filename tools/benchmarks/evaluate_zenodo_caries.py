#!/usr/bin/env python3
"""Backward-compatibility forwarding shim for evaluate_zenodo_caries.

Canonical implementation: `dinodental.models.caries.evaluate_zenodo`
"""
from dinodental.models.caries.evaluate_zenodo import *

if __name__ == "__main__":
    from dinodental.models.caries.evaluate_zenodo import main
    main()
