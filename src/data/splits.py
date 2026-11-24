"""Patient-disjoint split management to avoid data leakage."""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path


@dataclass
class SplitAllocation:
    train_patients: list[str]
    val_patients: list[str]
    test_patients: list[str]

    def get_split_name(self, patient_key: str) -> str:
        if patient_key in self.train_patients:
            return "train"
        if patient_key in self.val_patients:
            return "val"
        if patient_key in self.test_patients:
            return "test"
        return "train"  # fallback default


def create_patient_splits(
    patient_keys: list[str],
    seed: int = 42,
    n_train: int | None = None,
    n_val: int | None = None,
    n_test: int | None = None,
    train_ratio: float = 0.80,
    val_ratio: float = 0.10,
    test_ratio: float = 0.10,
) -> SplitAllocation:
    """Create deterministic patient-disjoint splits.
    
    Supports explicit patient counts (e.g. 800/100/100 or 700/200/100) or
    proportional ratios (defaults to 80% Train, 10% Val, 10% Test).
    """
    keys = sorted(list(set(patient_keys)))
    rng = random.Random(seed)
    rng.shuffle(keys)

    total = len(keys)
    if n_train is not None and n_val is not None and n_test is not None and (n_train + n_val + n_test <= total):
        train = keys[:n_train]
        val = keys[n_train:n_train + n_val]
        test = keys[n_train + n_val:n_train + n_val + n_test]
    else:
        # Use proportional ratios (default: 80% train / 10% val / 10% test)
        tot_ratio = train_ratio + val_ratio + test_ratio
        tr_norm = train_ratio / tot_ratio
        val_norm = val_ratio / tot_ratio

        n_t = max(1, int(round(total * tr_norm)))
        n_v = max(1, int(round(total * val_norm))) if total >= 3 else 0
        # Ensure test gets remainder
        train = keys[:n_t]
        val = keys[n_t:n_t + n_v]
        test = keys[n_t + n_v:]
        if not test and len(train) > 1:
            test = [train.pop()]

    return SplitAllocation(
        train_patients=sorted(train),
        val_patients=sorted(val),
        test_patients=sorted(test),
    )

