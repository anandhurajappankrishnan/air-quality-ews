import os
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import recall_score

FEATURES = ["PM2.5", "PM10", "NO2", "SO2", "Temperature", "Humidity"]

def run_rq6(delhi_csv, figures_dir="Figures", tables_dir="Tables"):
    os.makedirs(figures_dir, exist_ok=True)
    os.makedirs(tables_dir, exist_ok=True)

    df = pd.read_csv(delhi_csv)
    df["y"] = (df["AQI"] >= 201).astype(int)

    X = df[[c for c in FEATURES if c in df.columns]]
    y = df["y"]

    split = int(len(df) * 0.8)
    X_train, X_test = X.iloc[:split], X.iloc[split:]
    y_train, y_test = y.iloc[:split], y.iloc[split:]

    models = {
        "Logistic Regression": LogisticRegression(max_iter=300, solver="liblinear"),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42)
    }

    rows = []
    for name, model in models.items():
        pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", model)
        ])
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)
        recall = recall_score(y_test, preds)
        rows.append([name, recall])

    # -------- Table 11 --------
    t11 = pd.DataFrame(rows, columns=["Model", "Recall (Hazardous)"])
    t11_path = os.path.join(tables_dir, "RQ6_Table11.xlsx")
    t11.to_excel(t11_path, index=False)

    # -------- Figure 11 --------
    plt.figure()
    plt.bar(t11["Model"], t11["Recall (Hazardous)"])
    plt.ylabel("Recall")
    plt.title("Detection performance for extreme AQI events")
    plt.tight_layout()
    fig11_path = os.path.join(figures_dir, "RQ6_Fig11.pdf")
    plt.savefig(fig11_path)
    plt.close()

    print("✅ RQ6 outputs saved:")
    print(" ", t11_path)
    print(" ", fig11_path)
