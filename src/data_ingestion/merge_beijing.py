import pandas as pd
import glob
import os

FEATURES = ["PM2.5", "PM10", "SO2", "NO2", "CO", "O3"]

def merge_beijing_daily(beijing_folder: str, output_csv: str):
    files = glob.glob(os.path.join(beijing_folder, "PRSA_Data_*_20130301-20170228.csv"))

    if not files:
        raise FileNotFoundError("No Beijing PRSA files found.")

    frames = []

    for f in files:
        df = pd.read_csv(
            f,
            usecols=["year", "month", "day", "hour"] + FEATURES
        )
        df["datetime"] = pd.to_datetime(df[["year", "month", "day", "hour"]])
        frames.append(df[["datetime"] + FEATURES])

    all_data = pd.concat(frames, ignore_index=True)

    daily = (
        all_data
        .groupby(all_data["datetime"].dt.floor("D"))[FEATURES]
        .mean()
        .reset_index()
        .rename(columns={"datetime": "date"})
    )

    daily.to_csv(output_csv, index=False)
    print(f"✅ Beijing daily dataset saved to: {output_csv}")
