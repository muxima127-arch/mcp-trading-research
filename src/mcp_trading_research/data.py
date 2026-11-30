"""Sandboxed CSV loading.

CSV files are only readable inside one explicitly configured directory (``--data-dir`` or the
``MCP_TRADING_DATA_DIR`` environment variable). Paths are resolved with symlinks followed
(``Path.resolve``) and must end up inside the resolved root, so ``..`` traversal, absolute paths
elsewhere and symlinks pointing outside the root are all rejected.
"""

from __future__ import annotations

import csv
import os
from pathlib import Path
from typing import Any

ENV_VAR = "MCP_TRADING_DATA_DIR"
MAX_FILE_BYTES = 10 * 1024 * 1024
MAX_ROWS = 200_000


class DataAccessError(ValueError):
    """Raised when a CSV path is not allowed or the file cannot be used."""


class DataSandbox:
    def __init__(self, root: str | os.PathLike[str] | None) -> None:
        self.root: Path | None = None
        if root is not None:
            resolved = Path(root).expanduser().resolve()
            if not resolved.is_dir():
                raise DataAccessError(f"data directory does not exist: {resolved}")
            self.root = resolved

    @classmethod
    def from_env(cls) -> DataSandbox:
        value = os.environ.get(ENV_VAR)
        return cls(value if value else None)

    def resolve(self, user_path: str) -> Path:
        if self.root is None:
            raise DataAccessError(
                f"CSV loading is disabled: configure a data directory with --data-dir or {ENV_VAR}"
            )
        if not isinstance(user_path, str) or not user_path or "\x00" in user_path:
            raise DataAccessError("invalid csv_path")
        candidate = (self.root / user_path).resolve()  # absolute user_path replaces root here
        if not candidate.is_relative_to(self.root):
            raise DataAccessError("csv_path is outside the configured data directory")
        if candidate.suffix.lower() != ".csv":
            raise DataAccessError("only .csv files are allowed")
        if not candidate.is_file():
            raise DataAccessError("csv_path does not exist or is not a regular file")
        if candidate.stat().st_size > MAX_FILE_BYTES:
            raise DataAccessError(f"file larger than {MAX_FILE_BYTES} bytes")
        return candidate

    def load_rows(self, user_path: str) -> list[dict[str, Any]]:
        path = self.resolve(user_path)
        rows: list[dict[str, Any]] = []
        with path.open(newline="", encoding="utf-8-sig") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames is None:
                raise DataAccessError("CSV has no header row")
            reader.fieldnames = [name.strip().lower() for name in reader.fieldnames]
            for row in reader:
                if len(rows) >= MAX_ROWS:
                    raise DataAccessError(f"more than {MAX_ROWS} rows")
                rows.append({k: v for k, v in row.items() if k is not None})
        return rows
