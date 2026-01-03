import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

BASE_FEATURES = ["PM2.5", "PM10", "NO2", "SO2", "Temperature", "Humidity"]

def _ensure_dirs(figures_dir, tables_dir):
    os.makedirs(figures_dir, exist_ok=True)
    os.makedirs(tables_dir, exist_ok=True)

def _load_delhi(delhi_csv):
    df = pd.read_csv(delhi_csv)

    if "Temp" in df.columns and "Temperature" not in df.columns:
        df.rename(columns={"Temp": "Temperature"}, inplace=True)
    if "Hum" in df.columns and "Humidity" not in df.columns:
        df.rename(columns={"Hum": "Humidity"}, inplace=True)

    if set(["Year","Month","Date"]).issubset(df.columns):
        df["date"] = pd.to_datetime(df[["Year","Month","Date"]].rename(
            columns={"Year":"year","Month":"month","Date":"day"}))
    else:
        df["date"] = pd.RangeIndex(len(df))

    df["y"] = (df["AQI"] >= 201).astype(int)
    return df.sort_values("date").reset_index(drop=True)

def _make_temporal_features(df):
    df = df.copy()

    # Lag features
    df["PM2.5_lag1"] = df["PM2.5"].shift(1)
    df["PM2.5_lag2"] = df["PM2.5"].shift(2)

    # Rolling window
    df["PM2.5_roll3"] = df["PM2.5"].rolling(window=3).mean()

    # Cyclical time encoding
    df["month_sin"] = np.sin(2 * np.pi * df["date"].dt.month / 12)
    df["month_cos"] = np.cos(2 * np.pi * df["date"].dt.month / 12)

    return df.dropna().reset_index(drop=True)

def _eval_model(df, features):
    X = df[features]
    y = df["y"]

    split = int(len(df) * 0.8)
    X_train, X_test = X.iloc[:split], X.iloc[split:]
    y_train, y_test = y.iloc[:split], y.iloc[split:]

    pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(max_iter=300, solver="liblinear"))
    ])

    pipe.fit(X_train, y_train)
    preds = pipe.predict(X_test)

    return {
        "Accuracy": accuracy_score(y_test, preds),
        "Precision": precision_score(y_test, preds),
        "Recall": recall_score(y_test, preds),
        "F1-Score": f1_score(y_test, preds),
        "model": pipe
    }

def run_rq2(delhi_csv, figures_dir="Figures", tables_dir="Tables"):
    _ensure_dirs(figures_dir, tables_dir)
    df = _load_delhi(delhi_csv)

    # Feature sets
    raw_features = [f for f in BASE_FEATURES if f in df.columns]

    df_temp = _make_temporal_features(df)
    temporal_features = raw_features + [
        "PM2.5_lag1", "PM2.5_lag2", "PM2.5_roll3",
        "month_sin", "month_cos"
    ]

    # Evaluate
    results = []
    r_raw = _eval_model(df, raw_features)
    results.append(["Raw features", r_raw])

    r_temp = _eval_model(df_temp, temporal_features)
    results.append(["Full temporal set", r_temp])

    # -------- Table 3 --------
    t3 = pd.DataFrame([
        {
            "Feature Set": name,
            "Accuracy": round(res["Accuracy"], 3),
            "Precision": round(res["Precision"], 3),
            "Recall": round(res["Recall"], 3),
            "F1-Score": round(res["F1-Score"], 3)
        }
        for name, res in results
    ])

    t3_path = os.path.join(tables_dir, "RQ2_Table3.xlsx")
    t3.to_excel(t3_path, index=False)

    # -------- Figure 3 --------
    plt.figure()
    plt.bar(t3["Feature Set"], t3["Accuracy"])
    plt.ylabel("Accuracy")
    plt.title("Accuracy improvement with temporal features")
    plt.tight_layout()
    fig3_path = os.path.join(figures_dir, "RQ2_Fig3.pdf")
    plt.savefig(fig3_path)
    plt.close()

    # -------- Table 4 (importance proxy) --------
    coef = np.abs(r_temp["model"].named_steps["model"].coef_[0])
    imp = pd.Series(coef, index=temporal_features).sort_values(ascending=False).head(6)

    t4 = pd.DataFrame({
        "Feature": imp.index,
        "Importance (|coef|)": imp.values
    })

    t4_path = os.path.join(tables_dir, "RQ2_Table4.xlsx")
    t4.to_excel(t4_path, index=False)

    # -------- Figure 4 --------
    plt.figure()
    plt.barh(imp.index[::-1], imp.values[::-1])
    plt.xlabel("Importance (|coef|)")
    plt.title("Temporal feature importance (proxy)")
    plt.tight_layout()
    fig4_path = os.path.join(figures_dir, "RQ2_Fig4.pdf")
    plt.savefig(fig4_path)
    plt.close()

    print("✅ RQ2 outputs saved:")
    print(" ", t3_path)
    print(" ", t4_path)
    print(" ", fig3_path)
    print(" ", fig4_path)
