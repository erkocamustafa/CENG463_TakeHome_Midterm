# LLM usage notes (raw material for the report's LLM Usage Disclosure)

**Tool:** Claude Code (Anthropic, model Claude Opus 5.5), used inside the Claude desktop app, December 2026.

**Permitted use only: coding, debugging and environment setup.** The student wrote the task specification
(`docs/CENG463_Midterm_ClaudeCode_Prompt.md`), chose the datasets and design rules, reviewed each phase and ran the long jobs.

## What the LLM generated
- Environment setup: virtual environment, `requirements.txt`, `requirements-lock.txt`, `src/env_info.py`.
- Data access: `src/download_data.py`, `src/coupon_data.py`, `src/supercon_data.py`, `src/splits.py` (split files and the test-set guard).
- Shared code: `src/config.py`, `src/preprocessing.py`, `src/models.py`, `src/evaluation.py`, `src/plotting.py`, `src/reporting.py` (tables, summary, checkpoints).
- Experiment scripts: `src/q1_data_leakage.py` … `src/q5_selection.py`, `src/compare_runs.py`.
- Tests: `tests/test_preprocessing.py`, `tests/test_splits.py`.
- Run and packaging scripts: `scripts/` (run_all, reproduce_check, make_submission), `README.md`.
- Report skeleton `report/main.tex`: document structure, placement of tables/figures, factual table/figure captions
  (`src/table_captions.py`) and factual descriptions of the implemented methods, settings and environment.
  All interpretation/discussion places are red "STUDENT" boxes to be written by the student.

## Debugging done with the LLM (all recorded in `results/CHANGES.md` where it changed behaviour)
- Very slow Lasso fits on collinear features: fixed with `precompute=True` (same objective and tolerance; CV results identical to 1e-11 K).
- Checkpointing added after an interrupted multi-hour run.
- Bugs fixed: pandas set-valued lookup key (Q3 residual table), duplicated row index in the boosting best-iteration table (Q4),
  wrong "bagging" label for `max_features=1` (Q4), unshuffled `learning_curve` subsets (Q3), `$` signs rendered as math in figure labels,
  missing output folders in a clean run, unescaped underscores in LaTeX captions, inconsistent line colours in the RF curves (Q4),
  calibration plot without bin counts (Q2; bins with < 30 rows are now hollow and counts are saved).

## What the LLM did NOT do
- No result, metric, table or figure was written by hand or invented: every number comes from the scripts.
- No scientific interpretation or discussion was written by the LLM. Every place needing interpretation is marked
  `TODO(student): interpret` in `results/summary_for_report.md`.
- MCDA weights and rubric scores in `src/config.py` were placeholder defaults from the student's specification; the student justifies them.

TODO(student): add the prompts used (the specification file plus the follow-up instructions) to the disclosure section.
