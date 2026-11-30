# Contributing

Thanks for helping. This is a small research tool, so changes should stay small and testable.

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements-dev.lock
.venv/bin/pip install --no-deps -e .
```

## Before opening a pull request

```bash
.venv/bin/ruff check .
.venv/bin/ruff format --check .
.venv/bin/mypy
.venv/bin/pytest
```

All four must pass. CI runs the same commands.

## Rules for changes

* **No look-ahead.** Anything computed for bar `t` may read bars `0..t` only, and orders decided on bar `t` execute at bar `t+1`. New indicators need a prefix test (prefix result equals full result sliced). New engine behaviour needs a test in the style of the perturbation test in `tests/test_backtest.py`.
* **No network in tests**, no broker integrations, no order placement.
* **File access stays sandboxed.** Anything that reads files must go through `DataSandbox`, with tests for traversal and symlink escapes.
* Do not add claims about profitability to docs, examples or tool output. Sample data must stay synthetic.
* Document formulas in the module docstring and README when you add or change an indicator.
* If you change the dependency set, regenerate `requirements.lock` / `requirements-dev.lock` from a clean venv (`pip freeze --exclude-editable`) and say which Python and OS you used.

## Reporting issues

Include the tool call, the input (or a minimal version of it), the output you got and what you expected.
