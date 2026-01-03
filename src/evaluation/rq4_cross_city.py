import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

FEATURES = ["PM2.5", "PM10", "NO2", "SO2"]

def _ensure_dirs(figures_dir, tables_dir):
    os.makedirs(figures_dir, exist_ok=True)
    os.makedirs(tables_dir, exist_ok=True)

def _load_delhi(delhi_csv):
    df = pd.read_csv(delhi_csv)
    df["y"] = (df["AQI"] >= 201).astype(int)
    X = df[[c for c in FEATURES if c in df.columns]]
    y = df["y"]
    return X, y

def _load_beijing(beijing_csv):
    df = pd.read_csv(beijing_csv)
    df["y"] = (df["PM2.5"] >= 150).astype(int)
    X = df[[c for c in FEATURES if c in df.columns]]
    y = df["y"]
    return X, y

def _fit_eval(X_train, y_train, X_test, y_test):
    pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(max_iter=300, solver="liblinear"))
    ])
    pipe.fit(X_train, y_train)
    preds = pipe.predict(X_test)
    return (
        accuracy_score(y_test, preds),
        f1_score(y_test, preds),
        pipe
    )

def run_rq4(delhi_csv, beijing_daily_csv, figures_dir="Figures", tables_dir="Tables"):
    _ensure_dirs(figures_dir, tables_dir)

    Xd, yd = _load_delhi(delhi_csv)
    Xb, yb = _load_beijing(beijing_daily_csv)

    acc_dd, f1_dd, pipe_dd = _fit_eval(Xd, yd, Xd, yd)
    acc_db, f1_db, _       = _fit_eval(Xd, yd, Xb, yb)
    acc_bb, f1_bb, pipe_bb = _fit_eval(Xb, yb, Xb, yb)
    acc_bd, f1_bd, _       = _fit_eval(Xb, yb, Xd, yd)

    # -------- Table 7 --------
    t7 = pd.DataFrame({
        "Training City": ["Delhi", "Delhi", "Beijing", "Beijing"],
        "Testing City":  ["Delhi", "Beijing", "Beijing", "Delhi"],
        "Accuracy":      [acc_dd, acc_db, acc_bb, acc_bd],
        "F1-Score":      [f1_dd, f1_db, f1_bb, f1_bd]
    })

    t7_path = os.path.join(tables_dir, "RQ4_Table7.xlsx")
    t7.to_excel(t7_path, index=False)

    # -------- Figure 7 --------
    plt.figure()
    x = np.arange(len(t7))
    plt.bar(x, t7["Accuracy"])
    plt.xticks(x, t7["Training City"] + "→" + t7["Testing City"],
               rotation=25, ha="right")
    plt.ylabel("Accuracy")
    plt.title("Performance degradation across cities")
    plt.tight_layout()
    fig7_path = os.path.join(figures_dir, "RQ4_Fig7.pdf")
    plt.savefig(fig7_path)
    plt.close()

    # -------- Table 8 --------
    coef_d = np.abs(pipe_dd.named_steps["model"].coef_[0])
    coef_b = np.abs(pipe_bb.named_steps["model"].coef_[0])

    imp_d = pd.Series(coef_d, index=Xd.columns).sort_values(ascending=False)
    imp_b = pd.Series(coef_b, index=Xb.columns).sort_values(ascending=False)

    consistency = []
    for f in imp_d.index:
        if f in imp_d.head(2).index and f in imp_b.head(2).index:
            consistency.append("High")
        elif f in imp_d.head(2).index or f in imp_b.head(2).index:
            consistency.append("Medium")
        else:
            consistency.append("Low")

    t8 = pd.DataFrame({
        "Feature": imp_d.index,
        "Delhi Importance": imp_d.values,
        "Beijing Importance": imp_b.reindex(imp_d.index).values,
        "Consistency": consistency
    })

    t8_path = os.path.join(tables_dir, "RQ4_Table8.xlsx")
    t8.to_excel(t8_path, index=False)

    # -------- Figure 8 --------
    plt.figure()
    x = np.arange(len(imp_d))
    plt.bar(x - 0.2, imp_d.values, width=0.4, label="Delhi")
    plt.bar(x + 0.2, imp_b.reindex(imp_d.index).values, width=0.4, label="Beijing")
    plt.xticks(x, imp_d.index, rotation=25, ha="right")
    plt.ylabel("|Coefficient|")
    plt.title("Cross-city feature robustness")
    plt.legend()
    plt.tight_layout()
    fig8_path = os.path.join(figures_dir, "RQ4_Fig8.pdf")
    plt.savefig(fig8_path)
    plt.close()

    print("✅ RQ4 outputs saved:")
    print(" ", t7_path)
    print(" ", t8_path)
    print(" ", fig7_path)
    print(" ", fig8_path)
