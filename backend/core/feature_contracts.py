from __future__ import annotations

from src.data.generate_sequences import FEATURES as FD001_MODEL_FEATURES

FD001_SCALER_FEATURES = [
    "setting_1", "setting_2", "setting_3", "sensor_2", "sensor_3", "sensor_4",
    "sensor_6", "sensor_7", "sensor_8", "sensor_9", "sensor_11", "sensor_12",
    "sensor_13", "sensor_14", "sensor_15", "sensor_17", "sensor_20", "sensor_21",
]
FD001_REQUIRED_RAW_FEATURES = list(dict.fromkeys(FD001_MODEL_FEATURES + FD001_SCALER_FEATURES))
FD002_FEATURES = ["setting_1", "setting_2", "setting_3"] + [f"sensor_{i}" for i in range(1, 22)]
WINDOW = 30

MODEL_LABELS = {
    "fd001": {"lstm": "LSTM", "xgboost": "XGBoost", "tcn": "TCN baseline", "tcn baseline": "TCN baseline",
              "tcn_selected": "TCN selected", "tcn selected": "TCN selected"},
    "fd002": {"lstm": "LSTM", "xgboost": "XGBoost", "tcn": "TCN"},
}
