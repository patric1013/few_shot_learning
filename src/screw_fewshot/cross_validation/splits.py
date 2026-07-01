from __future__ import annotations

import numpy as np
from sklearn.model_selection import StratifiedShuffleSplit


def _split_classifier_validation(records, val_fraction: float, seed: int):
    if val_fraction <= 0:
        return records, None
    if val_fraction >= 1:
        raise ValueError("validation fraction must be less than 1.0")

    labels = np.array([record.label_idx for record in records], dtype=np.int64)
    splitter = StratifiedShuffleSplit(n_splits=1, test_size=val_fraction, random_state=seed)
    train_idx, val_idx = next(splitter.split(np.zeros(len(labels)), labels))
    train_records = [records[int(index)] for index in train_idx]
    val_records = [records[int(index)] for index in val_idx]
    return train_records, val_records
