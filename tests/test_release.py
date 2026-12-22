import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_cli_python_minimum_matches_diffusers():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    assert project["requires-python"] == ">=3.11"
    assert "Python 3.11 or later" in (ROOT / "docs/cli.md").read_text()


def test_reviewed_moss_source_keeps_its_line_endings():
    assert "tests/fixtures/pipeline_moss_image.py text eol=lf" in (ROOT / ".gitattributes").read_text().splitlines()
