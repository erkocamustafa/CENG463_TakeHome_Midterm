"""Compare every CSV table and the summary of two results folders (reproducibility check)."""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

TIMING_WORDS = ("time", "_ms", "seconds", "fit_s", "score_s", "inference")
TEST_FILES = ("test_results", "test_per_class", "test_confusion_selected", "val_vs_test")


def compare_tables(first: Path, second: Path, tolerance: float) -> tuple[list[str], list[str], int]:
    """Return (differences, missing files, number of compared files), ignoring timing columns."""
    differences, missing, compared = [], [], 0
    for path in sorted(first.rglob("*.csv")):
        relative = path.relative_to(first)
        if relative.name == "runtime.csv" or relative.stem in TEST_FILES:
            continue
        other = second / relative
        if not other.exists():
            missing.append(str(relative))
            continue
        left, right = pd.read_csv(path), pd.read_csv(other)
        compared += 1
        if left.shape != right.shape or list(left.columns) != list(right.columns):
            differences.append(f"{relative}: shape/columns differ {left.shape} vs {right.shape}")
            continue
        for column in left.columns:
            if any(word in column.lower() for word in TIMING_WORDS):
                continue
            if pd.api.types.is_numeric_dtype(left[column]) and pd.api.types.is_numeric_dtype(right[column]):
                gaps = np.abs(left[column].to_numpy(float) - right[column].to_numpy(float))
                gap = float(np.nanmax(gaps)) if np.isfinite(gaps).any() else 0.0
                if gap > tolerance or not np.array_equal(left[column].isna(), right[column].isna()):
                    differences.append(f"{relative}: column '{column}' max |diff| = {gap:.3e}")
            elif not left[column].astype(str).equals(right[column].astype(str)):
                differences.append(f"{relative}: column '{column}' text differs")
    return differences, missing, compared


def summary_lines(path: Path) -> list[str]:
    """Summary lines without timing or test lines."""
    skip = ("TEST", "Final test", "Frozen", "Val vs Test", "fit ", "Timing")
    return [line for line in path.read_text(encoding="utf-8").splitlines() if not any(word in line for word in skip)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first", type=Path)
    parser.add_argument("second", type=Path)
    parser.add_argument("--tolerance", type=float, default=1e-9)
    arguments = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    differences, missing, compared = compare_tables(arguments.first, arguments.second, arguments.tolerance)
    first_summary = summary_lines(arguments.first / "summary_for_report.md")
    second_summary = set(summary_lines(arguments.second / "summary_for_report.md"))
    summary_differences = [line for line in first_summary if line not in second_summary]
    print(f"Compared {compared} CSV tables (timing columns and test tables excluded), tolerance {arguments.tolerance}")
    print(f"Tables with differences: {len(differences)}")
    print("\n".join(differences))
    print(f"Missing in second run: {missing}")
    print(f"Summary lines that differ: {len(summary_differences)}")
    print("\n".join(summary_differences))


if __name__ == "__main__":
    main()
