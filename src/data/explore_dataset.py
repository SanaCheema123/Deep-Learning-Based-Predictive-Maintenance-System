
import pandas as pd
from pathlib import Path

DATA_DIR = Path("data/raw")

columns = (
    ["engine_id", "cycle"]
    + [f"setting_{i}" for i in range(1, 4)]
    + [f"sensor_{i}" for i in range(1, 22)]
)

train_path = DATA_DIR / "train_FD001.txt"

df = pd.read_csv(
    train_path,
    sep=r"\s+",
    header=None,
    names=columns
)

print("\n========== DATASET OVERVIEW ==========")
print("Shape:", df.shape)

print("\nFirst 5 rows:")
print(df.head())

print("\nUnique engines:", df["engine_id"].nunique())

print("\nSensor statistics:")
print(df.iloc[:, 5:].describe().round(2))

print("\nMissing values:")
print(df.isnull().sum().sum())

print("\n========== EXPLORATION COMPLETE ==========")
