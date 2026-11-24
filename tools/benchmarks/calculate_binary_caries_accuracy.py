#!/usr/bin/env python3
"""Backward-compatibility forwarding shim for calculate_binary_caries_accuracy.

Canonical implementation: `dinodental.models.caries.calculate_accuracy`
"""
from dinodental.models.caries.calculate_accuracy import *

if __name__ == "__main__":
    from dinodental.models.caries.calculate_accuracy import main
    main()
