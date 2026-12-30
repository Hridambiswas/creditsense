"""Check that the published results still come out, and that the README shows them."""

import json
import re
from pathlib import Path

import pytest

pytest.importorskip("pandas")
pytest.importorskip("matplotlib")

from evaluate import evaluate

ROOT = Path(__file__).parents[1]
PUBLISHED = json.loads((ROOT / "results/evaluation.json").read_text())


def test_published_results_come_out_again(monkeypatch):
    """Another version of scikit-learn may change the last digits."""
    monkeypatch.chdir(ROOT)
    out, curves = evaluate()
    for key in ("rows", "test_rows", "default_rate", "accuracy_always_no_default"):
        assert out[key] == PUBLISHED[key]
    assert out["models"].keys() == curves.keys() == PUBLISHED["models"].keys()
    for name, numbers in PUBLISHED["models"].items():
        assert out["models"][name] == pytest.approx(numbers, abs=0.01), name


def test_readme_shows_the_published_numbers():
    readme = (ROOT / "README.md").read_text().replace("**", "")
    for name, numbers in PUBLISHED["models"].items():
        row = re.search(rf"^\| {name} \|(.*)\|$", readme, re.M).group(1)
        shown = [float(cell) for cell in row.split("|")]
        expected = [numbers["auc"], numbers["accuracy"], numbers["f1_default"]]
        assert shown == pytest.approx(expected, abs=0.00051), name
