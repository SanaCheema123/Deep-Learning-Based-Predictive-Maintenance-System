
import pandas as pd
from pathlib import Path

DATA_DIR = Path("data/raw")
OUTPUT_DIR = Path("data/processed")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

columns = (
    ["engine_id", "cycle"]
    + [f"setting_{i}" for i in range(1, 4)]
    + [f"sensor_{i}" for i in range(1, 22)]
)

# Load FD001 training data
df = pd.read_csv(
    DATA_DIR / "train_FD001.txt",
    sep=r"\s+",
    header=None,
    names=columns
)

# Calculate maximum cycle for each engine
max_cycles = df.groupby("engine_id")["cycle"].max()

# Calculate RUL
df["RUL"] = df["engine_id"].map(max_cycles) - df["cycle"]

# Identify constant sensors
sensor_columns = [f"sensor_{i}" for i in range(1, 22)]

constant_sensors = [
    col for col in sensor_columns
    if df[col].nunique() <= 1
]

# Save processed dataset
output_path = OUTPUT_DIR / "train_FD001_RUL.csv"
df.to_csv(output_path, index=False)

print("\n========== RUL GENERATION ==========")
print("Total records:", len(df))
print("Total engines:", df["engine_id"].nunique())
print("RUL column created:", "RUL" in df.columns)

print("\nRUL examples:")
print(df[["engine_id", "cycle", "RUL"]].head(10))

print("\nConstant sensors:")
print(constant_sensors)

print("\nRUL statistics:")
print(df["RUL"].describe())

print("\nSaved:", output_path)
print("\nRUL GENERATION COMPLETED!")
