
import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# ==========================================
# 1. PATH CONFIGURATION
# ==========================================

INPUT_PATH = Path("data/processed/train_FD001_RUL.csv")
OUTPUT_DIR = Path("data/processed")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ==========================================
# 2. LOAD DATASET
# ==========================================

if not INPUT_PATH.exists():
    raise FileNotFoundError(
        f"Dataset not found: {INPUT_PATH}"
    )

df = pd.read_csv(INPUT_PATH)

print("\n========== DATASET LOADED ==========")
print("Dataset shape:", df.shape)
print("Total engines:", df["engine_id"].nunique())

# ==========================================
# 3. IDENTIFY SENSOR FEATURES
# ==========================================

sensor_columns = [
    f"sensor_{i}" for i in range(1, 22)
]

setting_columns = [
    "setting_1",
    "setting_2",
    "setting_3"
]

# Automatically identify constant sensors
constant_sensors = [
    col for col in sensor_columns
    if df[col].nunique() <= 1
]

# Remove constant sensors
feature_columns = (
    setting_columns
    + [
        col for col in sensor_columns
        if col not in constant_sensors
    ]
)

print("\nConstant sensors removed:")
print(constant_sensors)

print("\nRemaining features:", len(feature_columns))

# ==========================================
# 4. HANDLE MISSING VALUES
# ==========================================

missing_values = df[feature_columns].isnull().sum().sum()

if missing_values > 0:
    print("Missing values found:", missing_values)

    df[feature_columns] = df[feature_columns].fillna(
        df[feature_columns].median()
    )

else:
    print("\nNo missing feature values found.")

# ==========================================
# 5. CREATE RUL TARGET
# ==========================================

# Preserve original RUL
df["RUL_target"] = df["RUL"].clip(upper=125)

print("\nRUL target created.")
print("RUL range:", df["RUL_target"].min(),
      "to", df["RUL_target"].max())

# ==========================================
# 6. ENGINE-WISE TRAIN VALIDATION SPLIT
# ==========================================

engine_ids = df["engine_id"].unique()

train_ids, val_ids = train_test_split(
    engine_ids,
    test_size=0.20,
    random_state=42
)

train_df = df[
    df["engine_id"].isin(train_ids)
].copy()

val_df = df[
    df["engine_id"].isin(val_ids)
].copy()

print("\n========== DATA SPLIT ==========")

print("Training engines:",
      train_df["engine_id"].nunique())

print("Validation engines:",
      val_df["engine_id"].nunique())

print("Training records:", len(train_df))
print("Validation records:", len(val_df))

# ==========================================
# 7. FEATURE NORMALIZATION
# ==========================================

scaler = StandardScaler()

# Explicit float conversion fixes pandas dtype error
train_features = train_df[feature_columns].astype(np.float64)

val_features = val_df[feature_columns].astype(np.float64)

# Fit only on training data
train_scaled = scaler.fit_transform(train_features)

# Apply training scaler to validation data
val_scaled = scaler.transform(val_features)

# Store scaled values as float64
train_df[feature_columns] = train_scaled
val_df[feature_columns] = val_scaled

print("\nNormalization completed.")

# ==========================================
# 8. DATA VALIDATION
# ==========================================

assert len(set(train_ids) & set(val_ids)) == 0

assert not train_df[feature_columns].isnull().any().any()

assert not val_df[feature_columns].isnull().any().any()

assert np.isfinite(
    train_df[feature_columns].to_numpy()
).all()

assert np.isfinite(
    val_df[feature_columns].to_numpy()
).all()

print("No engine leakage detected.")
print("No NaN or infinite feature values.")

# ==========================================
# 9. SAVE PREPROCESSOR
# ==========================================

preprocessor = {
    "scaler": scaler,
    "feature_columns": feature_columns,
    "constant_sensors": constant_sensors,
    "rul_cap": 125
}

joblib.dump(
    preprocessor,
    OUTPUT_DIR / "fd001_preprocessor.joblib"
)

# ==========================================
# 10. SAVE PROCESSED DATASETS
# ==========================================

train_output = OUTPUT_DIR / "train_FD001_processed.csv"

val_output = OUTPUT_DIR / "validation_FD001_processed.csv"

train_df.to_csv(
    train_output,
    index=False
)

val_df.to_csv(
    val_output,
    index=False
)

# ==========================================
# 11. FINAL REPORT
# ==========================================

print("\n========== FINAL PREPROCESSING REPORT ==========")

print("Original records:", len(df))

print("Training records:", len(train_df))

print("Validation records:", len(val_df))

print("Training engines:", train_df["engine_id"].nunique())

print("Validation engines:", val_df["engine_id"].nunique())

print("Removed constant sensors:", len(constant_sensors))

print("Remaining features:", len(feature_columns))

print("RUL cap: 125 cycles")

print("\nGenerated files:")

print(train_output)

print(val_output)

print(OUTPUT_DIR / "fd001_preprocessor.joblib")

print("\nPREPROCESSING COMPLETED SUCCESSFULLY!")
