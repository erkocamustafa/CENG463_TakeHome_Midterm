"""Build report/overleaf_report.zip: main.tex plus only the tables and figures it uses, all flat at the top level
(names prefixed with the question, e.g. q1_class_distribution.tex), so any Overleaf upload method works."""
import re
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REPORT = ROOT / "report"


def used_files(text: str) -> list[Path]:
    """Relative paths (under results/) of every table, figure and TikZ file referenced in main.tex."""
    files = [Path(question, "tables", f"{name}.tex") for question, name in re.findall(r"\\tab\{(q\d)\}\{([\w]+)\}", text)]
    files += [Path(question, "figures", f"{name}.pdf") for question, name in re.findall(r"\\fig(?:\[[\d.]+\])?\{(q\d)\}\{([\w]+)\}", text)]
    files += [Path(path) for path in re.findall(r"\\input\{\\results/([\w/]+\.tex)\}", text)]
    return files


def main() -> None:
    text = (REPORT / "main.tex").read_text(encoding="utf-8")
    files = used_files(text)
    missing = [str(path) for path in files if not (ROOT / "results" / path).exists()]
    if missing:
        raise SystemExit(f"Missing files: {missing}")
    replacements = [
        (r"\newcommand{\tab}[2]{\input{\results/#1/tables/#2.tex}}", r"\newcommand{\tab}[2]{\input{#1_#2.tex}}"),
        (r"\includegraphics[width=#1\textwidth]{\results/#2/figures/#3.pdf}", r"\includegraphics[width=#1\textwidth]{#2_#3.pdf}"),
        (r"\input{\results/q1/figures/protocol_diagram.tex}", r"\input{q1_protocol_diagram.tex}"),
    ]
    for old, new in replacements:
        if text.count(old) != 1:
            raise SystemExit(f"Expected exactly one occurrence of {old}")
        text = text.replace(old, new)
    archive_path = REPORT / "overleaf_report.zip"
    with zipfile.ZipFile(archive_path, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("main.tex", text)
        for path in sorted(set(files)):
            archive.write(ROOT / "results" / path, f"{path.parts[0]}_{path.name}")
    print(f"Wrote {archive_path} with main.tex and {len(set(files))} files, all at the top level")


if __name__ == "__main__":
    main()
