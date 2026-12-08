"""Output helpers: tables (CSV + LaTeX), summary sections, runtime and change logs."""
import json
import re
import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

import config
from table_captions import CAPTIONS


def question_directory(question: str, kind: str) -> Path:
    """Return results/<question>/<kind>/ and create it if needed."""
    directory = config.RESULTS / question / kind
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def save_table(table: pd.DataFrame, question: str, name: str, index: bool = False) -> None:
    """Save a table as full-precision CSV and as a booktabs LaTeX table with 3 decimals."""
    directory = question_directory(question, "tables")
    table.to_csv(directory / f"{name}.csv", index=index)
    write_latex(table.reset_index() if index else table, question, name)


HEADER_WORDS = {"cv": "CV", "val": "Val", "roc": "ROC", "auc": "AUC", "pr": "PR", "f1": "F1", "rmse": "RMSE", "mae": "MAE",
                "r2": "R2", "oob": "OOB", "mdi": "MDI", "tc": "Tc", "vif": "VIF", "ms": "ms", "pp": "pp", "fnr": "FNR", "fpr": "FPR"}
HEADER_PHRASES = {"macro F1": "Macro-F1", "ROC AUC": "ROC-AUC", "PR AUC": "PR-AUC", "per 1k": "per 1,000 rows"}
MODEL_NAMES = {"dummy": "Dummy", "dummy_most_frequent": "Dummy (majority)", "dummy_stratified": "Dummy (stratified)",
               "logistic_regression": "Logistic Regression", "naive_bayes": "Naive Bayes", "knn": "k-NN",
               "decision_tree": "Decision Tree", "random_forest": "Random Forest", "adaboost": "AdaBoost",
               "gradient_boosting": "Gradient Boosting", "ols": "OLS", "ridge": "Ridge", "lasso": "Lasso",
               "hist_gradient_boosting": "Hist. Gradient Boosting"}
DROPPED_LATEX_COLUMNS = {"n_fold_scores"}
WRAP_LENGTH = 40


def readable_header(column: str) -> str:
    """'cv_macro_f1_mean' -> 'CV Macro-F1 mean'."""
    words = [HEADER_WORDS.get(word, word) for word in str(column).split("_")]
    header = " ".join(words)
    for phrase, replacement in HEADER_PHRASES.items():
        header = header.replace(phrase, replacement)
    return header[:1].upper() + header[1:]


def merge_mean_std(table: pd.DataFrame) -> pd.DataFrame:
    """Replace every '<x>_mean' / '<x>_std' float pair by one '<x>' column formatted 'mean ± std'."""
    merged = table.copy()
    for column in list(merged.columns):
        if column.endswith("_mean") and column[:-5] + "_std" in merged.columns:
            base, standard = column[:-5], column[:-5] + "_std"
            if pd.api.types.is_float_dtype(merged[column]) and pd.api.types.is_float_dtype(merged[standard]):
                text = [("" if pd.isna(mean) else f"{mean:.3f} ± {deviation:.3f}") for mean, deviation in zip(merged[column], merged[standard])]
                position = merged.columns.get_loc(column)
                merged = merged.drop(columns=[column, standard])
                merged.insert(position, base, text)
    return merged


def write_latex(table: pd.DataFrame, question: str, name: str) -> None:
    """Booktabs LaTeX table: readable headers and model names, mean ± std merged, 3 decimals, long text wrapped."""
    latex_table = merge_mean_std(table.drop(columns=[column for column in table.columns if column in DROPPED_LATEX_COLUMNS]))
    alignment = ""
    for column in latex_table.columns:
        values = latex_table[column]
        numeric = pd.api.types.is_numeric_dtype(values) and not pd.api.types.is_bool_dtype(values)
        if pd.api.types.is_float_dtype(values):
            latex_table[column] = values.map(lambda value: "" if pd.isna(value) else f"{value:.3f}")
        else:
            latex_table[column] = values.map(lambda value: "" if pd.isna(value) else MODEL_NAMES.get(value, value) if isinstance(value, str) else f"{value:g}" if isinstance(value, float) else value)
        longest = latex_table[column].astype(str).str.len().max()
        if numeric or " ± " in str(latex_table[column].iloc[0]):
            alignment += "r"
        elif longest > WRAP_LENGTH:
            alignment += r">{\raggedright\arraybackslash}p{" + ("6.5" if longest > 80 else "4.8") + "cm}"
        else:
            alignment += "l"
    latex_table.columns = [readable_header(column) for column in latex_table.columns]
    caption = CAPTIONS.get(f"{question}/{name}", f"TODO caption ({name.replace('_', ' ')})").replace("%", r"\%").replace("&", r"\&").replace("_", r"\_")
    latex_text = latex_table.to_latex(index=False, escape=True, column_format=alignment, caption=caption,
                                      label=f"tab:{question}_{name}", position="htbp")
    latex_text = latex_text.replace("\\begin{tabular}", "\\begin{adjustbox}{max width=\\textwidth}\n\\begin{tabular}")
    latex_text = latex_text.replace("\\end{tabular}", "\\end{tabular}\n\\end{adjustbox}")
    (question_directory(question, "tables") / f"{name}.tex").write_text(latex_text, encoding="utf-8")


def save_json(payload: dict, question: str, name: str) -> Path:
    """Save a dictionary as JSON in results/<question>/artifacts/."""
    path = question_directory(question, "artifacts") / f"{name}.json"
    path.write_text(json.dumps(payload, indent=2, default=json_default), encoding="utf-8")
    return path


def json_default(value):
    """Convert numpy types for json.dumps."""
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    return str(value)


def keep_student_column(table: pd.DataFrame, path: Path, column: str, key_columns: list[str]) -> pd.DataFrame:
    """Copy entries the student already wrote into a saved table, so a rerun does not erase them."""
    if not path.exists():
        return table
    saved = pd.read_csv(path)
    if column not in saved.columns:
        return table
    text = saved[column].fillna("").astype(str).str.strip()
    filled = saved[(text != "") & ~text.str.startswith("TODO")]
    written = dict(zip(map(tuple, filled[key_columns].astype(str).values), filled[column]))
    table = table.copy()
    table[column] = [written.get(key, current) for key, current in zip(map(tuple, table[key_columns].astype(str).values), table[column])]
    return table


def update_summary(question: str, lines: list[str]) -> None:
    """Replace this question's section in summary_for_report.md with the given lines."""
    config.RESULTS.mkdir(parents=True, exist_ok=True)
    existing = config.SUMMARY_FILE.read_text(encoding="utf-8") if config.SUMMARY_FILE.exists() else "# Summary for report\n"
    heading = f"## {question.upper()}"
    pattern = re.compile(rf"^{re.escape(heading)}\n.*?(?=^## |\Z)", re.S | re.M)
    section = heading + "\n" + "\n".join(lines) + "\n\n"
    if pattern.search(existing):
        updated = pattern.sub(lambda match: section, existing)
    else:
        updated = existing.rstrip("\n") + "\n\n" + section
    sections = re.split(r"(?=^## )", updated, flags=re.M)
    header, bodies = sections[0], sorted(sections[1:], key=lambda text: text.splitlines()[0])
    config.SUMMARY_FILE.write_text(header + "".join(bodies), encoding="utf-8")


def log_change(message: str) -> None:
    """Append a dated line to CHANGES.md unless it is already there."""
    existing = config.CHANGES_FILE.read_text(encoding="utf-8") if config.CHANGES_FILE.exists() else "# Changes and deviations\n\n"
    if message not in existing:
        config.CHANGES_FILE.write_text(existing + f"- {message}\n", encoding="utf-8")


@contextmanager
def runtime_logger(script_name: str):
    """Measure a script's wall time and store it in runtime.csv."""
    start = time.perf_counter()
    yield
    seconds = time.perf_counter() - start
    row = pd.DataFrame([{"script": script_name, "seconds": round(seconds, 2), "finished": datetime.now().isoformat(timespec="seconds")}])
    if config.RUNTIME_FILE.exists():
        previous = pd.read_csv(config.RUNTIME_FILE)
        row = pd.concat([previous[previous.script != script_name], row], ignore_index=True)
    row.to_csv(config.RUNTIME_FILE, index=False)
    print(f"{script_name} finished in {seconds:.1f} s")


FRESH_RUN = {"enabled": False}


def add_checkpoint_argument(parser) -> None:
    """Add --fresh, which ignores saved checkpoints and recomputes every stage."""
    parser.add_argument("--fresh", action="store_true", help="ignore saved checkpoints and recompute every stage")


def set_fresh_run(enabled: bool) -> None:
    """Switch checkpoint reuse off for this run."""
    FRESH_RUN["enabled"] = enabled


def checkpoint(question: str, name: str, compute):
    """Return the saved result of a stage if present; otherwise compute it, save it and return it."""
    path = question_directory(question, "artifacts") / "checkpoints" / f"{name}.joblib"
    if path.exists() and not FRESH_RUN["enabled"]:
        print(f"[checkpoint] {question}/{name}: loaded")
        return joblib.load(path)
    start = time.perf_counter()
    value = compute()
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(value, path, compress=3)
    print(f"[checkpoint] {question}/{name}: computed in {time.perf_counter() - start:.1f} s and saved")
    return value


def format_mean_std(mean: float, standard_deviation: float) -> str:
    """Return 'mean ± std' with 3 decimals."""
    return f"{mean:.3f} ± {standard_deviation:.3f}"
