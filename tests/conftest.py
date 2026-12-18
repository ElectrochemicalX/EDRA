import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: runs the full analysis (about 10 minutes)")
    # things pandas will refuse in its next major version are errors here already
    import pandas.errors
    if hasattr(pandas.errors, "Pandas4Warning"):
        config.addinivalue_line("filterwarnings", "error::pandas.errors.Pandas4Warning")


import pytest  # noqa: E402


@pytest.fixture(autouse=True)
def _own_recent_folders(tmp_path, monkeypatch):
    """The page tests open folders. Those must not end up in the list of
    recent folders of whoever runs the tests (results/_app_state.json)."""
    from edra.ui import common
    monkeypatch.setattr(common, "STATE_FILE", tmp_path / "_app_state.json")
