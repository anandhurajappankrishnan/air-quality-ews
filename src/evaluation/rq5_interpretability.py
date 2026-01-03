import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

FEATURES = ["PM2.5", "PM10", "NO2", "SO2", "Temperature", "Humidity"]

def run_rq5(delhi_csv, figures_dir="Figures", tables_dir="Tables"):
    os.makedirs(figures_dir, exist_ok=True)
    os.makedirs(tables_dir, exist_ok=True)

    df = pd.read_csv(delhi_csv)
    df["y"] = (df["AQI"] >= 201).astype(int)

    X = df[[c for c in FEATURES if c in df.columns]]
    y = df["y"]

    pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(max_iter=300, solver="liblinear"))
    ])

    pipe.fit(X, y)

    coef = np.abs(pipe.named_steps["model"].coef_[0])
    imp = pd.Series(coef, index=X.columns).sort_values(ascending=False)

    # -------- Table 9 --------
    t9 = pd.DataFrame({
        "Feature": imp.index,
        "Mean SHAP (proxy)": imp.values
    })

    t9_path = os.path.join(tables_dir, "RQ5_Table9.xlsx")
    t9.to_excel(t9_path, index=False)

    # -------- Figure 9 --------
    plt.figure()
    plt.barh(imp.index[::-1], imp.values[::-1])
    plt.xlabel("Importance (|coef|)")
    plt.title("Feature influence for hazardous AQI predictions")
    plt.tight_layout()
    fig9_path = os.path.join(figures_dir, "RQ5_Fig9.pdf")
    plt.savefig(fig9_path)
    plt.close()

    print("✅ RQ5 outputs saved:")
    print(" ", t9_path)
    print(" ", fig9_path)
