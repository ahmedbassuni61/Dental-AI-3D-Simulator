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
    n_train: int | None = 700,
    n_val: int | None = 200,
    n_test: int | None = 100,
) -> SplitAllocation:
    """Create deterministic patient-disjoint splits."""
    keys = sorted(list(set(patient_keys)))
    rng = random.Random(seed)
    rng.shuffle(keys)

    total = len(keys)
    if n_train and n_val and n_test and (n_train + n_val + n_test <= total):
        train = keys[:n_train]
        val = keys[n_train:n_train + n_val]
        test = keys[n_train + n_val:n_train + n_val + n_test]
    else:
        # Relative ratio fallback (70% train / 20% val / 10% test)
        n_t = max(1, int(round(total * 0.70)))
        n_v = max(1, int(round(total * 0.20))) if total >= 3 else 0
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
