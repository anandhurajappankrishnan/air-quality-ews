import os
import time
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split

FEATURES = ["PM2.5", "PM10", "NO2", "SO2", "Temperature", "Humidity"]

def _ensure_dirs(figures_dir, tables_dir):
    os.makedirs(figures_dir, exist_ok=True)
    os.makedirs(tables_dir, exist_ok=True)

def _load_delhi(delhi_csv):
    df = pd.read_csv(delhi_csv)

    if "Temp" in df.columns and "Temperature" not in df.columns:
        df.rename(columns={"Temp": "Temperature"}, inplace=True)
    if "Hum" in df.columns and "Humidity" not in df.columns:
        df.rename(columns={"Hum": "Humidity"}, inplace=True)

    df["y"] = (df["AQI"] >= 201).astype(int)
    X = df[[c for c in FEATURES if c in df.columns]]
    y = df["y"]

    return train_test_split(X, y, test_size=0.2, shuffle=False)

def run_rq3(delhi_csv, figures_dir="Figures", tables_dir="Tables"):
    _ensure_dirs(figures_dir, tables_dir)
    X_train, X_test, y_train, y_test = _load_delhi(delhi_csv)

    models = {
        "Logistic Regression": LogisticRegression(max_iter=300, solver="liblinear"),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42)
    }

    results = []

    for name, model in models.items():
        pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", model)
        ])

        start = time.time()
        pipe.fit(X_train, y_train)
        train_time = time.time() - start

        preds = pipe.predict(X_test)
        probs = pipe.predict_proba(X_test)[:, 1]

        acc = accuracy_score(y_test, preds)
        f1 = f1_score(y_test, preds)
        auc = roc_auc_score(y_test, probs)

        memory_mb = sys.getsizeof(pipe) / (1024 * 1024)

        results.append([name, acc, f1, auc, train_time, memory_mb])

    # -------- Table 5 --------
    t5 = pd.DataFrame(results, columns=[
        "Model", "Accuracy", "F1-Score", "AUC", "Training Time (s)", "Peak Memory (MB)"
    ])

    t5_path = os.path.join(tables_dir, "RQ3_Table5.xlsx")
    t5.to_excel(t5_path, index=False)

    # -------- Figure 5 --------
    plt.figure()
    plt.scatter(t5["Training Time (s)"], t5["Accuracy"])
    for i, row in t5.iterrows():
        plt.text(row["Training Time (s)"], row["Accuracy"], row["Model"])
    plt.xlabel("Training Time (s)")
    plt.ylabel("Accuracy")
    plt.title("Accuracy vs Training Time trade-off")
    plt.tight_layout()
    fig5_path = os.path.join(figures_dir, "RQ3_Fig5.pdf")
    plt.savefig(fig5_path)
    plt.close()

    # -------- Table 6 --------
    t6 = t5[["Model", "Peak Memory (MB)"]]
    t6_path = os.path.join(tables_dir, "RQ3_Table6.xlsx")
    t6.to_excel(t6_path, index=False)

    # -------- Figure 6 --------
    plt.figure()
    plt.scatter(t5["Peak Memory (MB)"], t5["Accuracy"])
    for i, row in t5.iterrows():
        plt.text(row["Peak Memory (MB)"], row["Accuracy"], row["Model"])
    plt.xlabel("Memory Usage (MB)")
    plt.ylabel("Accuracy")
    plt.title("Model selection frontier")
    plt.tight_layout()
    fig6_path = os.path.join(figures_dir, "RQ3_Fig6.pdf")
    plt.savefig(fig6_path)
    plt.close()

    print("✅ RQ3 outputs saved:")
    print(" ", t5_path)
    print(" ", t6_path)
    print(" ", fig5_path)
    print(" ", fig6_path)
