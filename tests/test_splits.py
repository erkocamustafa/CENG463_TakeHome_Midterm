import numpy as np
import pytest

import config
import coupon_data
import splits


def test_partitions_disjoint_and_group_free():
    frame, _ = coupon_data.load_clean_coupon()
    parts = {part: splits.load_split("coupon", part) for part in ["train", "val"]}
    assert not set(parts["train"]) & set(parts["val"])
    groups = frame.respondent_id.to_numpy()
    assert not set(groups[parts["train"]]) & set(groups[parts["val"]])
    assert len(splits.load_split("coupon", "dev")) == len(parts["train"]) + len(parts["val"])


def test_tuning_folds_cover_train_without_group_overlap():
    _, _, groups = coupon_data.load_coupon_partition("train")
    folds = coupon_data.load_tuning_folds()
    held_out = np.concatenate([validation for _, validation in folds])
    assert sorted(held_out) == list(range(len(groups)))
    for train, validation in folds:
        assert not set(groups[train]) & set(groups[validation])


def test_test_partition_is_guarded():
    with pytest.raises(PermissionError):
        splits.load_split("coupon", "test")
    if not config.CLASSIFICATION_FROZEN.exists():
        with pytest.raises(PermissionError):
            splits.load_split("coupon", "test", allow_test=True)
