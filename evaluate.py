"""Held-out evaluation on credit_risk_dataset.csv.

Drops duplicate rows, keeps 20% aside, fits preprocessing on the training part
only. Writes results/evaluation.json and results/roc.png.
Run: python evaluate.py
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier, VotingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def evaluate():
    """Return the summary, and the ROC curve of each model."""
    df = pd.read_csv("credit_risk_dataset.csv").drop_duplicates()
    X, y = df.drop(columns="loan_status"), df["loan_status"]
    num = X.select_dtypes("number").columns.tolist()
    cat = [c for c in X.columns if c not in num]
    Xa, Xb, ya, yb = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    base = {
        "Logistic regression": LogisticRegression(max_iter=1000),
        "Random forest": RandomForestClassifier(n_estimators=100, random_state=42),
        "Gradient boosting": GradientBoostingClassifier(random_state=42),
    }
    models = dict(base, **{"Soft vote of all three": VotingClassifier(list(base.items()), voting="soft")})

    out = {"rows": len(df), "test_rows": len(yb), "default_rate": round(float(y.mean()), 4),
           "accuracy_always_no_default": round(float(1 - yb.mean()), 4), "models": {}}
    curves = {}
    for name, model in models.items():
        prep = ColumnTransformer([
            ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), num),
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat)])
        p = make_pipeline(prep, model).fit(Xa, ya).predict_proba(Xb)[:, 1]
        out["models"][name] = {"auc": round(roc_auc_score(yb, p), 4),
                               "accuracy": round(accuracy_score(yb, p > 0.5), 4),
                               "f1_default": round(f1_score(yb, p > 0.5), 4)}
        fpr, tpr, _ = roc_curve(yb, p)
        curves[name] = fpr, tpr
    return out, curves


def main():
    out, curves = evaluate()
    os.makedirs("results", exist_ok=True)
    with open("results/evaluation.json", "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))

    fig, ax = plt.subplots(figsize=(5.4, 4.6))
    colors = ["#8c959f", "#b8730a", "#0a5fbd", "#1f2328"]
    for (name, (fpr, tpr)), color in zip(curves.items(), colors):
        ax.plot(fpr, tpr, color=color, lw=1.8, label=f"{name} ({out['models'][name]['auc']:.3f})")
    ax.plot([0, 1], [0, 1], color="#d1d9e0", lw=1)
    ax.set(xlabel="False positive rate", ylabel="True positive rate")
    ax.set_title("ROC on held-out loans (AUC)", loc="left", fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="lower right", fontsize=9)
    fig.tight_layout()
    fig.savefig("results/roc.png", dpi=170)


if __name__ == "__main__":
    main()
