from __future__ import annotations

from pathlib import Path

import pytest

from mcp_trading_research.data import ENV_VAR, DataAccessError, DataSandbox

CSV = "timestamp,open,high,low,close,volume\n2024-01-01,10,11,9,10.5,100\n"


@pytest.fixture
def layout(tmp_path: Path) -> tuple[Path, Path]:
    root = tmp_path / "allowed"
    root.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (root / "ok.csv").write_text(CSV)
    (outside / "secret.csv").write_text(CSV)
    return root, outside


def test_loads_file_inside_root(layout: tuple[Path, Path]) -> None:
    root, _ = layout
    rows = DataSandbox(root).load_rows("ok.csv")
    assert rows == [
        {
            "timestamp": "2024-01-01",
            "open": "10",
            "high": "11",
            "low": "9",
            "close": "10.5",
            "volume": "100",
        }
    ]


def test_loading_disabled_without_configured_dir() -> None:
    with pytest.raises(DataAccessError, match="disabled"):
        DataSandbox(None).load_rows("ok.csv")


def test_env_var_configures_root(
    layout: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    root, _ = layout
    monkeypatch.setenv(ENV_VAR, str(root))
    assert DataSandbox.from_env().load_rows("ok.csv")
    monkeypatch.delenv(ENV_VAR)
    assert DataSandbox.from_env().root is None


def test_parent_traversal_rejected(layout: tuple[Path, Path]) -> None:
    root, _ = layout
    with pytest.raises(DataAccessError, match="outside"):
        DataSandbox(root).load_rows("../outside/secret.csv")


def test_absolute_path_outside_rejected(layout: tuple[Path, Path]) -> None:
    root, outside = layout
    with pytest.raises(DataAccessError, match="outside"):
        DataSandbox(root).load_rows(str(outside / "secret.csv"))


def test_absolute_path_inside_root_is_allowed(layout: tuple[Path, Path]) -> None:
    root, _ = layout
    assert DataSandbox(root).load_rows(str((root / "ok.csv").resolve()))


def test_symlinked_file_escaping_root_rejected(layout: tuple[Path, Path]) -> None:
    root, outside = layout
    (root / "link.csv").symlink_to(outside / "secret.csv")
    with pytest.raises(DataAccessError, match="outside"):
        DataSandbox(root).load_rows("link.csv")


def test_symlinked_directory_escaping_root_rejected(layout: tuple[Path, Path]) -> None:
    root, outside = layout
    (root / "linkdir").symlink_to(outside, target_is_directory=True)
    with pytest.raises(DataAccessError, match="outside"):
        DataSandbox(root).load_rows("linkdir/secret.csv")


def test_symlink_inside_root_is_allowed(layout: tuple[Path, Path]) -> None:
    root, _ = layout
    (root / "alias.csv").symlink_to(root / "ok.csv")
    assert DataSandbox(root).load_rows("alias.csv")


def test_non_csv_missing_and_directory_rejected(layout: tuple[Path, Path]) -> None:
    root, _ = layout
    (root / "notes.txt").write_text("x")
    (root / "dir.csv").mkdir()
    box = DataSandbox(root)
    for name in ("notes.txt", "missing.csv", "dir.csv", "", "a\x00.csv"):
        with pytest.raises(DataAccessError):
            box.load_rows(name)


def test_missing_root_directory_rejected(tmp_path: Path) -> None:
    with pytest.raises(DataAccessError, match="does not exist"):
        DataSandbox(tmp_path / "nope")


def test_sample_data_ships_and_is_valid() -> None:
    from mcp_trading_research.validation import validate_rows

    data_dir = Path(__file__).resolve().parent.parent / "data"
    result = validate_rows(DataSandbox(data_dir).load_rows("sample_ohlcv.csv"))
    assert result.valid and result.row_count == 250
