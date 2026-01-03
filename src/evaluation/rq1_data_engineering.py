import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

FEATURES = ["PM2.5", "PM10", "NO2", "SO2", "Temperature", "Humidity"]

def _ensure_dirs(figures_dir, tables_dir):
    os.makedirs(figures_dir, exist_ok=True)
    os.makedirs(tables_dir, exist_ok=True)

def _load_delhi(delhi_csv):
    df = pd.read_csv(delhi_csv)
    # unify column names if needed
    if "Temp" in df.columns and "Temperature" not in df.columns:
        df.rename(columns={"Temp": "Temperature"}, inplace=True)
    if "Hum" in df.columns and "Humidity" not in df.columns:
        df.rename(columns={"Hum": "Humidity"}, inplace=True)

    # Create date if available
    if set(["Year","Month","Date"]).issubset(df.columns):
        df["date"] = pd.to_datetime(df[["Year","Month","Date"]].rename(
            columns={"Year":"year","Month":"month","Date":"day"}))
    elif "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"])
    else:
        df["date"] = pd.RangeIndex(len(df))

    # Binary label for stability test: Dangerous if AQI >= 201
    if "AQI" in df.columns:
        df["y"] = (df["AQI"] >= 201).astype(int)
    else:
        # fallback if AQI not present
        df["y"] = (df["PM2.5"] >= 150).astype(int)

    return df

def _missing_percent(df, cols):
    return (df[cols].isna().mean() * 100).round(2)

def _iqr_outliers(series):
    s = series.dropna()
    q1 = s.quantile(0.25)
    q3 = s.quantile(0.75)
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    mask = (series < lower) | (series > upper)
    return mask.fillna(False), lower, upper

def _domain_aware_clean(df, cols):
    dfc = df.copy()
    outlier_removed_counts = {}

    # Outlier handling with IQR per feature: replace outliers with NaN
    for c in cols:
        mask, _, _ = _iqr_outliers(dfc[c])
        outlier_removed_counts[c] = int(mask.sum())
        dfc.loc[mask, c] = np.nan

    # Missing value imputation (time-aware): forward fill then median
    dfc = dfc.sort_values("date")
    dfc[cols] = dfc[cols].ffill()
    for c in cols:
        dfc[c] = dfc[c].fillna(dfc[c].median())

    return dfc, outlier_removed_counts

def _basic_interpolation(df, cols):
    dfc = df.copy().sort_values("date")
    dfc[cols] = dfc[cols].interpolate(limit_direction="both")
    for c in cols:
        dfc[c] = dfc[c].fillna(dfc[c].median())
    return dfc

def _model_pipeline():
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(max_iter=300, solver="liblinear"))
    ])

def _time_splits(df, n_splits=5):
    df = df.sort_values("date").reset_index(drop=True)
    N = len(df)
    fold = N // (n_splits + 1)
    splits = []
    for i in range(1, n_splits + 1):
        train_end = fold * i
        test_end = fold * (i + 1)
        train_idx = list(range(0, train_end))
        test_idx = list(range(train_end, min(test_end, N)))
        if len(test_idx) > 0 and len(train_idx) > 50:
            splits.append((train_idx, test_idx))
    return splits

def _eval_stability(df, cols, n_splits=5):
    splits = _time_splits(df, n_splits=n_splits)
    accs, f1s = [], []
    pipe = _model_pipeline()

    X = df[cols]
    y = df["y"]

    for tr, te in splits:
        pipe.fit(X.iloc[tr], y.iloc[tr])
        pred = pipe.predict(X.iloc[te])
        accs.append(accuracy_score(y.iloc[te], pred))
        f1s.append(f1_score(y.iloc[te], pred))

    return np.std(accs), np.std(f1s), accs

def run_rq1(delhi_csv, figures_dir="Figures", tables_dir="Tables"):
    _ensure_dirs(figures_dir, tables_dir)

    df = _load_delhi(delhi_csv)

    # choose available features only
    cols = [c for c in FEATURES if c in df.columns]
    if len(cols) < 4:
        raise ValueError(f"Not enough required columns found. Found: {cols}")

    # Before stats
    miss_before = _missing_percent(df, cols)
    var_before = df[cols].var(skipna=True)

    # After domain-aware cleaning
    df_clean, out_counts = _domain_aware_clean(df, cols)
    miss_after = _missing_percent(df_clean, cols)
    var_after = df_clean[cols].var(skipna=True)

    variance_retained = (var_after / var_before * 100).replace([np.inf, -np.inf], np.nan).fillna(0).round(1)

    # -------- Table 1 --------
    t1 = pd.DataFrame({
        "Feature": cols,
        "Missing (%) Before": miss_before.reindex(cols).values,
        "Missing (%) After": miss_after.reindex(cols).values,
        "Outliers Removed": [out_counts.get(c, 0) for c in cols],
        "Variance Retained (%)": variance_retained.reindex(cols).values
    })

    t1_path = os.path.join(tables_dir, "RQ1_Table1.xlsx")
    t1.to_excel(t1_path, index=False)

    # -------- Figure 1 --------
    plt.figure()
    x = np.arange(len(cols))
    plt.bar(x - 0.2, miss_before.reindex(cols).values, width=0.4, label="Before")
    plt.bar(x + 0.2, miss_after.reindex(cols).values, width=0.4, label="After")
    plt.xticks(x, cols, rotation=25, ha="right")
    plt.ylabel("Missing (%)")
    plt.title("Missing data reduction across variables")
    plt.legend()
    plt.tight_layout()
    fig1_path = os.path.join(figures_dir, "RQ1_Fig1.pdf")
    plt.savefig(fig1_path)
    plt.close()

    # -------- Table 2 + Figure 2 --------
    # 3 strategies:
    # (a) No cleaning (raw)
    # (b) Basic interpolation
    # (c) Domain-aware cleaning
    df_raw = df.copy().sort_values("date")
    df_basic = _basic_interpolation(df, cols)
    df_domain = df_clean.copy()

    std_acc_raw, std_f1_raw, accs_raw = _eval_stability(df_raw, cols)
    std_acc_basic, std_f1_basic, accs_basic = _eval_stability(df_basic, cols)
    std_acc_domain, std_f1_domain, accs_domain = _eval_stability(df_domain, cols)

    t2 = pd.DataFrame({
        "Cleaning Strategy": ["No cleaning", "Basic interpolation", "Domain-aware cleaning"],
        "Accuracy Std. Dev.": [round(std_acc_raw, 3), round(std_acc_basic, 3), round(std_acc_domain, 3)],
        "F1 Std. Dev.": [round(std_f1_raw, 3), round(std_f1_basic, 3), round(std_f1_domain, 3)]
    })

    t2_path = os.path.join(tables_dir, "RQ1_Table2.xlsx")
    t2.to_excel(t2_path, index=False)

    # Figure 2: plot accuracy per split
    plt.figure()
    xs = np.arange(1, len(accs_raw) + 1)
    plt.plot(xs, accs_raw, marker="o", label="No cleaning")
    plt.plot(xs, accs_basic, marker="o", label="Basic interpolation")
    plt.plot(xs, accs_domain, marker="o", label="Domain-aware cleaning")
    plt.xlabel("Time split index")
    plt.ylabel("Accuracy")
    plt.title("Model performance consistency across time splits")
    plt.legend()
    plt.tight_layout()
    fig2_path = os.path.join(figures_dir, "RQ1_Fig2.pdf")
    plt.savefig(fig2_path)
    plt.close()

    print("✅ RQ1 outputs saved:")
    print(" ", t1_path)
    print(" ", t2_path)
    print(" ", fig1_path)
    print(" ", fig2_path)
