"""
Tests for the API.

They need the packages in requirements.txt, httpx, and the model:
python train_model.py
"""

from pathlib import Path

import pytest

pytest.importorskip("fastapi")
if not (Path(__file__).parents[1] / "model.pkl").exists():
    pytest.skip("run python train_model.py first", allow_module_level=True)

from fastapi.testclient import TestClient

from main import app, get_risk_level

client = TestClient(app, raise_server_exceptions=False)
APPLICANT = {"age": 32, "monthly_income": 4500, "debt_ratio": 0.38}


def test_the_service_answers():
    assert client.get("/").json()["status"] == "ok"


def test_the_example_from_the_readme():
    response = client.post("/predict", json=APPLICANT)
    assert response.status_code == 200
    answer = response.json()
    assert 0 <= answer["credit_score"] <= 100
    assert answer["risk_level"] and answer["summary"]
    assert {f["name"] for f in answer["factors"]} == {"Monthly Income", "Debt Ratio", "Age"}
    impacts = [f["impact"] for f in answer["factors"]]
    assert impacts == sorted(impacts, reverse=True)


def test_a_stronger_applicant_scores_higher():
    def score(**values):
        return client.post("/predict", json=APPLICANT | values).json()["credit_score"]

    assert score(monthly_income=12000, debt_ratio=0.05, age=60) >= 75
    assert score(monthly_income=1500, debt_ratio=0.9, age=25) < 30


@pytest.mark.parametrize("values", [
    {"age": 17}, {"age": 101}, {"age": "old"}, {"monthly_income": -1},
    {"debt_ratio": -0.1}, {"debt_ratio": 1.1}, {"debt_ratio": None},
])
def test_wrong_inputs_are_refused(values):
    response = client.post("/predict", json=APPLICANT | values)
    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"] == ["body", *values]


@pytest.mark.parametrize("field", ["monthly_income", "debt_ratio"])
@pytest.mark.parametrize("number", ["Infinity", "-Infinity", "NaN"])
def test_numbers_that_are_not_finite_are_refused(field, number):
    """Python reads these words in JSON as numbers."""
    fields = {**APPLICANT, field: number}
    body = "{" + ", ".join(f'"{k}": {v}' for k, v in fields.items()) + "}"
    response = client.post("/predict", content=body)
    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"] == ["body", field]


@pytest.mark.parametrize("score, level", [
    (100, "Low Risk"), (75, "Low Risk"), (74, "Moderate Risk"), (50, "Moderate Risk"),
    (49, "High Risk"), (30, "High Risk"), (29, "Very High Risk"), (0, "Very High Risk"),
])
def test_risk_levels(score, level):
    assert get_risk_level(score)[0] == level
