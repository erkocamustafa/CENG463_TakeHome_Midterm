"""Copy every table, figure and TikZ file used by report/main.tex from results/ into report/assets/ (flat names such as
q1_class_distribution.tex), so the report stays fixed when the experiments are rerun. Run it only to update the report."""
import re
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REPORT = ROOT / "report"
ASSETS = REPORT / "assets"


def used_files(text: str) -> list[Path]:
    """Relative paths (under results/) of every table, figure and TikZ file referenced in main.tex."""
    files = [Path(question, "tables", f"{name}.tex") for question, name in re.findall(r"\\tab\{(q\d)\}\{([\w]+)\}", text)]
    files += [Path(question, "figures", f"{name}.pdf") for question, name in re.findall(r"\\fig(?:\[[\d.]+\])?\{(q\d)\}\{([\w]+)\}", text)]
    files += [Path(question, "figures", f"{name}.tex") for question, name in re.findall(r"\\input\{assets/(q\d)_([\w]+)\.tex\}", text)]
    return sorted(set(files))


def main() -> None:
    files = used_files((REPORT / "main.tex").read_text(encoding="utf-8"))
    missing = [str(path) for path in files if not (ROOT / "results" / path).exists()]
    if missing:
        raise SystemExit(f"Missing files: {missing}")
    shutil.rmtree(ASSETS, ignore_errors=True)
    ASSETS.mkdir()
    for path in files:
        shutil.copy2(ROOT / "results" / path, ASSETS / f"{path.parts[0]}_{path.name}")
    print(f"Copied {len(files)} files into {ASSETS}")


if __name__ == "__main__":
    main()
