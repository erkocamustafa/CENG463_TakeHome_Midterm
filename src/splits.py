"""Saved split indices and the test-set access guard."""
import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

import config

FROZEN_CONFIG_BY_SPLIT = {"coupon": config.CLASSIFICATION_FROZEN, "supercon": config.REGRESSION_FROZEN}


def split_path(name: str) -> Path:
    """Return data/splits/<name>.json."""
    return config.DATA_SPLITS / f"{name}.json"


def save_split(name: str, parts: dict[str, np.ndarray], metadata: dict) -> None:
    """Save partition indices plus metadata; asserts that partitions do not overlap."""
    seen = set()
    for indices in parts.values():
        assert seen.isdisjoint(indices), "Partitions overlap"
        seen.update(int(index) for index in indices)
    config.DATA_SPLITS.mkdir(parents=True, exist_ok=True)
    payload = {"metadata": metadata, "parts": {key: sorted(int(index) for index in value) for key, value in parts.items()}}
    split_path(name).write_text(json.dumps(payload, indent=1), encoding="utf-8")


def save_folds(name: str, folds: list[tuple[np.ndarray, np.ndarray]], metadata: dict) -> None:
    """Save CV folds as positions inside a partition."""
    payload = {"metadata": metadata, "folds": [{"train": [int(i) for i in train], "validation": [int(i) for i in validation]}
                                              for train, validation in folds]}
    split_path(name).write_text(json.dumps(payload), encoding="utf-8")


def load_folds(name: str) -> list[tuple[np.ndarray, np.ndarray]]:
    """Load CV folds saved by save_folds."""
    payload = json.loads(split_path(name).read_text(encoding="utf-8"))
    return [(np.array(fold["train"]), np.array(fold["validation"])) for fold in payload["folds"]]


def split_metadata(name: str) -> dict:
    """Return the metadata block of a saved split."""
    return json.loads(split_path(name).read_text(encoding="utf-8"))["metadata"]


def sha256_of(path: Path) -> str:
    """Return the SHA-256 of a file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_split(name: str, part: str, allow_test: bool = False) -> np.ndarray:
    """Return row indices of train/val/dev/test; test is guarded by the frozen-config rule."""
    parts = json.loads(split_path(name).read_text(encoding="utf-8"))["parts"]
    if part == "dev":
        return np.array(sorted(parts["train"] + parts["val"]))
    if part == "test":
        frozen_path = FROZEN_CONFIG_BY_SPLIT[name]
        if not allow_test:
            raise PermissionError("Test partition requested without allow_test=True")
        if not frozen_path.exists():
            raise PermissionError(f"Test access refused: {frozen_path} does not exist yet")
        caller = Path(sys.argv[0]).name
        log_line = f"{datetime.now().isoformat(timespec='seconds')}\tsplit={name}\tscript={caller}\tfrozen_sha256={sha256_of(frozen_path)}\n"
        with open(config.TEST_ACCESS_LOG, "a", encoding="utf-8") as handle:
            handle.write(log_line)
    return np.array(parts[part])


def final_evaluation_guard(marker: Path, force: bool) -> None:
    """Refuse a second final test evaluation unless forced; forced runs are logged."""
    if marker.exists() and not force:
        raise SystemExit(f"Final test evaluation already done ({marker}). Use --force to re-run (it will be logged).")
    if marker.exists() and force:
        with open(config.TEST_ACCESS_LOG, "a", encoding="utf-8") as handle:
            handle.write(f"{datetime.now().isoformat(timespec='seconds')}\tFORCED re-run of {marker.parent.parent.name} final evaluation\n")


def all_split_hashes() -> dict[str, str]:
    """SHA-256 of every split file, for the frozen configuration."""
    return {path.name: sha256_of(path) for path in sorted(config.DATA_SPLITS.glob("*.json"))}
