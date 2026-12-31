"""Tests for the Streamlit page. They run it without a browser."""

import pytest

pytest.importorskip("streamlit")
pytest.importorskip("seaborn")

from streamlit.testing.v1 import AppTest


@pytest.fixture
def page():
    page = AppTest.from_file("../frontend_app.py", default_timeout=120).run()
    assert not page.exception
    return page


def _text(page):
    return "\n".join(element.value for element in page.markdown)


def test_the_score_does_not_claim_to_come_from_a_model(page):
    page.button[0].click().run()
    assert not page.exception
    text = _text(page)
    # 780 - 180 * 15000 / 65000, for the values the form starts with
    assert "739</p>" in text
    assert "Fixed formula" in text
    assert "Random Forest CV" not in text


def test_the_comparison_says_that_its_data_is_made_up(page):
    assert any("made up" in note.value for note in page.info)
    assert "optimally balances" not in _text(page)
    assert "README" in _text(page)
