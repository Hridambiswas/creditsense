# CreditSense

Predicting which loans will default, plus a small FastAPI service that returns a credit score.

![ROC curves on held-out loans for four models](results/roc.png)

| Model | ROC AUC | Accuracy | F1 on defaults |
|---|---:|---:|---:|
| Logistic regression | 0.868 | 0.869 | 0.655 |
| **Random forest** | **0.929** | **0.933** | **0.825** |
| Gradient boosting | 0.925 | 0.929 | 0.813 |
| Soft vote of all three | 0.924 | 0.930 | 0.817 |

Measured on 6,484 held-out loans from 32,416 unique records in [`credit_risk_dataset.csv`](credit_risk_dataset.csv), a public credit risk dataset. 21.9% of loans default, so always predicting "no default" already scores 0.781 accuracy. AUC and F1 are the numbers to look at. Voting does not beat the random forest alone. Raw output: [`results/evaluation.json`](results/evaluation.json).

## The API is a separate demo

The service in [`main.py`](main.py) takes only age, monthly income and debt ratio. Its model is trained by [`train_model.py`](train_model.py) on **synthetic** data, so it shows how the service works and says nothing about real creditworthiness. The results above do not apply to it.

```
POST /predict   {"age": 32, "monthly_income": 4500, "debt_ratio": 0.38}
```

It returns `credit_score` (0 to 100), `risk_level`, `summary` and the `factors` behind it.

[`frontend_app.py`](frontend_app.py) is a demo page. It doesn't call the service: its score comes from a fixed formula, and its model comparison uses made up applicants.

## Run it

```bash
git clone https://github.com/Hridambiswas/creditsense.git
cd creditsense

# the evaluation
pip install pandas scikit-learn matplotlib
python evaluate.py

# the API, with docs at http://localhost:8000/docs
pip install -r requirements.txt
python train_model.py
uvicorn main:app --reload

# the tests, for both
pip install pandas matplotlib pytest httpx
pytest
```

The demo page needs its own environment, because Streamlit and the service want different versions of Starlette:

```bash
pip install streamlit pandas scikit-learn matplotlib seaborn pytest
streamlit run frontend_app.py
pytest tests/test_frontend.py
```

[`render.yaml`](render.yaml) holds the settings for deploying the API on Render.

## License

[MIT](LICENSE)
