import runpy
from pathlib import Path


def test_documented_nexus_quickstart(tmp_path, monkeypatch):
    script = (
        Path(__file__).resolve().parents[1]
        / "docs/user-guide/custom_nexus/examples/write_tiny_nexus.py"
    )
    monkeypatch.chdir(tmp_path)
    runpy.run_path(str(script), run_name="__main__")
    assert (tmp_path / "tiny-events.nxs").is_file()
