from __future__ import annotations

import csv
import hashlib
import io
import json
import logging
import threading
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from xgboost import XGBRegressor

from backend.core.config import Settings, settings
from backend.core.errors import BackendError
from backend.core.feature_contracts import (FD001_MODEL_FEATURES, FD001_REQUIRED_RAW_FEATURES,
                                            FD001_SCALER_FEATURES, FD002_FEATURES, MODEL_LABELS, WINDOW)
from src.explainability.generate_explanations import ig_attributions, map_temporal_feature, xgb_shap
from src.models.lstm_model import LSTMRegressor
from src.models.tcn_model import TCNRegressor
from src.models.xgboost_model import sequence_features

log = logging.getLogger("predictive_maintenance.backend")

MODEL_PATHS = {
    "FD001": {"LSTM": "models/lstm_fd001_best.pt", "TCN baseline": "models/tcn_fd001_best.pt",
              "TCN selected": "experiments/tcn/tcn_h32_d0.1_lr0.001_b64_cap125_s42/best.pt",
              "XGBoost": "models/xgboost_fd001.json"},
    "FD002": {"LSTM": "models/FD002/lstm/best.pt", "TCN": "models/FD002/tcn/best.pt",
              "XGBoost": "models/FD002/xgboost/best.json"},
}


@dataclass
class ModelEntry:
    dataset: str
    name: str
    kind: str
    path: Path
    model: object
    config: dict
    sha256: str
    lock: threading.RLock = field(default_factory=threading.RLock)


class InferencePipeline:
    def __init__(self, config: Settings = settings):
        self.settings = config
        self.root = config.project_root
        self.models: dict[tuple[str, str], ModelEntry] = {}
        self.errors: dict[str, str] = {}
        self.preprocessors: dict[str, dict] = {}
        self.training_medians: dict[str, np.ndarray] = {}
        self.xgb_validation: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self.calibration: dict | None = None
        self.calibration_sha256: str | None = None
        self._load_calibration()
        self._load_preprocessors()
        self._load_models()

    def _load_calibration(self):
        path = self.root / "reports/uncertainty/frozen_calibration.json"
        digest_path = self.root / "reports/uncertainty/frozen_calibration.sha256"
        if not path.exists() or not digest_path.exists():
            self.errors["uncertainty_calibration"] = "Frozen validation calibration files are missing"
            return
        digest = digest_path.read_text(encoding="ascii").strip()
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != actual:
            self.errors["uncertainty_calibration"] = "Frozen calibration SHA-256 verification failed"
            return
        self.calibration = json.loads(path.read_text(encoding="utf-8"))
        if int(self.calibration.get("mc_passes", -1)) != self.settings.mc_passes:
            self.errors["uncertainty_calibration"] = "Configured MC pass count differs from frozen calibration"
            self.calibration = None
            return
        self.calibration_sha256 = digest

    def _load_preprocessors(self):
        for dataset, rel in (("FD001", "data/processed/fd001_preprocessor.joblib"),
                             ("FD002", "data/processed/FD002/fd002_preprocessor.joblib")):
            try:
                value = joblib.load(self.root / rel)
                if dataset == "FD001":
                    names = list(value["scaler"].feature_names_in_)
                    if names != FD001_SCALER_FEATURES or list(value["feature_columns"]) != names:
                        raise ValueError("FD001 scaler fitted feature order does not match verified metadata")
                    corrected = json.loads((self.root / "reports/FD001/corrected_official_test/corrected_preprocessing_metadata.json").read_text(encoding="utf-8"))
                    if corrected.get("model_input_feature_order") != FD001_MODEL_FEATURES or corrected.get("scaler_input_order_used_for_test") != names or corrected.get("scaler_was_refit") is not False:
                        raise ValueError("FD001 corrected test mapping/scaler metadata failed verification")
                else:
                    meta = json.loads((self.root / "data/processed/FD002/fd002_feature_order.json").read_text(encoding="utf-8"))
                    if value["feature_order"] != FD002_FEATURES or meta["feature_order"] != FD002_FEATURES:
                        raise ValueError("FD002 saved feature order does not match 24-channel contract")
                self.preprocessors[dataset] = value
            except Exception as exc:
                self.errors[f"{dataset}_preprocessor"] = str(exc)
                log.exception("Could not load %s preprocessor", dataset)

    def _load_models(self):
        for dataset, models in MODEL_PATHS.items():
            for name, relative in models.items():
                path = self.root / relative
                try:
                    if not path.is_file():
                        raise FileNotFoundError(f"Checkpoint not found: {relative}")
                    digest = hashlib.sha256(path.read_bytes()).hexdigest()
                    if name == "XGBoost":
                        model = XGBRegressor(); model.load_model(path)
                        config = json.loads((self.root / ("models/xgboost_fd001_config.json" if dataset == "FD001" else "models/FD002/xgboost/config.json")).read_text(encoding="utf-8"))
                        kind = "xgboost"
                    else:
                        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
                        config = checkpoint["config"]
                        count = 18 if dataset == "FD001" else 24
                        if name == "LSTM":
                            model = LSTMRegressor(count, config["hidden_size"], config["num_layers"], config["dropout"])
                            if dataset == "FD002" and config.get("input_features") != count:
                                raise ValueError("FD002 LSTM checkpoint input dimension mismatch")
                        else:
                            model = TCNRegressor(count, config["hidden_channels"], config["num_levels"], config["kernel_size"], config["dropout"])
                            if dataset == "FD002" and config.get("input_features") != count:
                                raise ValueError("FD002 TCN checkpoint input dimension mismatch")
                        model.load_state_dict(checkpoint["model_state_dict"]); model.eval(); kind = "torch"
                    self.models[(dataset, name)] = ModelEntry(dataset, name, kind, path, model, config, digest)
                    if kind == "torch":
                        self._load_training_median(dataset)
                except Exception as exc:
                    self.errors[f"{dataset}/{name}"] = str(exc)
                    log.exception("Could not load %s/%s", dataset, name)

    def _validation_data(self, dataset: str):
        if dataset == "FD001":
            with np.load(self.root / "data/processed/validation_FD001_sequences.npz", allow_pickle=False) as z:
                return z["X"].astype(np.float32), z["y"].astype(np.float64)
        p = self.root / "data/processed/FD002/sequences"
        return np.load(p / "X_validation.npy", allow_pickle=False).astype(np.float32), np.load(p / "y_validation.npy", allow_pickle=False).astype(np.float64)

    def _load_training_median(self, dataset: str):
        if dataset in self.training_medians:
            return
        if dataset == "FD001":
            with np.load(self.root / "data/processed/train_FD001_sequences.npz", allow_pickle=False) as z:
                train = z["X"].astype(np.float32)
        else:
            train = np.load(self.root / "data/processed/FD002/sequences/X_train.npy", allow_pickle=False).astype(np.float32)
        self.training_medians[dataset] = np.median(train, axis=0).astype(np.float32)

    @staticmethod
    def _predict_xgb(model, x):
        return np.asarray(model.predict(sequence_features(x)[0]), dtype=np.float64).reshape(-1)

    def _load_xgb_validation(self, dataset: str, model):
        x, y = self._validation_data(dataset)
        prediction = self._predict_xgb(model, x)
        self.xgb_validation[dataset] = (prediction, y)

    def _ensure_xgb_validation(self, dataset: str, model):
        if dataset not in self.xgb_validation:
            self._load_xgb_validation(dataset, model)

    def model_info(self, dataset: str | None = None):
        keys = [(d, n) for d, n in self.models if dataset is None or d == dataset]
        return [{"dataset": d, "model": n, "available": True,
                 "checkpoint_sha256": e.sha256,
                 "input_features": 18 if d == "FD001" else 24, "sequence_length": 30,
                 "kind": e.kind, "config": e.config} for d, n in keys for e in [self.models[(d, n)]]]

    def available_models(self, dataset: str) -> list[str]:
        return [name for ds, name in self.models if ds == dataset]

    def resolve_name(self, dataset: str, requested: str) -> str:
        name = MODEL_LABELS[dataset.lower()].get(requested.strip().lower())
        if name is None:
            raise BackendError(422, "unsupported_model", f"Unsupported model '{requested}' for {dataset}", {"available": self.available_models(dataset)})
        if (dataset, name) not in self.models:
            raise BackendError(503, "model_unavailable", f"{dataset} {name} is unavailable")
        return name

    def _preprocess(self, dataset: str, rows: list[dict]) -> tuple[np.ndarray, dict]:
        if dataset not in self.preprocessors:
            raise BackendError(503, "preprocessor_unavailable", f"{dataset} preprocessing is unavailable")
        if not rows:
            raise BackendError(422, "empty_sequence", "At least one sensor row is required")
        required = FD001_REQUIRED_RAW_FEATURES if dataset == "FD001" else FD002_FEATURES
        normalized = []
        cycles = []
        has_cycle = "cycle" in rows[0]
        if not has_cycle:
            raise BackendError(422, "missing_cycle", "Every named sequence row must include cycle")
        for i, row in enumerate(rows):
            keys = set(row)
            if ("cycle" in keys) != has_cycle:
                raise BackendError(422, "invalid_cycle_metadata", "Either every row must include cycle or none may include it", {"row": i})
            if keys - set(required) - {"cycle"} or set(required) - keys:
                raise BackendError(422, "invalid_feature_columns", "Input feature names must exactly match the dataset contract", {"missing": sorted(set(required)-keys), "unexpected": sorted(keys-set(required)-{"cycle"})})
            try:
                if any(isinstance(row[feature], bool) or not isinstance(row[feature], (int, float, np.number)) for feature in required):
                    raise TypeError("Sensor values must be JSON numbers")
                values = {feature: float(row[feature]) for feature in required}
            except (TypeError, ValueError) as exc:
                raise BackendError(422, "invalid_sensor_value", "Every feature value must be numeric", {"row": i}) from exc
            bad = [feature for feature, value in values.items() if not np.isfinite(value)]
            if bad:
                raise BackendError(422, "non_finite_sensor_value", "Sensor values cannot be NaN or infinite", {"row": i, "features": bad})
            normalized.append(values)
            if has_cycle:
                if isinstance(row["cycle"], bool) or not isinstance(row["cycle"], (int, float, np.number)):
                    raise BackendError(422, "invalid_cycle", "cycle must be a numeric integer")
                cycle = float(row["cycle"])
                if not np.isfinite(cycle) or int(cycle) != cycle or cycle < 1:
                    raise BackendError(422, "invalid_cycle", "cycle must be a finite positive integer")
                cycles.append(int(cycle))
        if has_cycle and any(b <= a for a, b in zip(cycles, cycles[1:])):
            raise BackendError(422, "invalid_cycle_order", "cycle values must be strictly increasing")
        raw = pd.DataFrame(normalized)
        if dataset == "FD001":
            scaler = self.preprocessors[dataset]["scaler"]
            # Pass columns in the exact fitted order, then reassemble saved model-channel order by name.
            scaled = scaler.transform(raw.loc[:, FD001_SCALER_FEATURES].astype(np.float64))
            by_name = {name: scaled[:, i] for i, name in enumerate(FD001_SCALER_FEATURES)}
            by_name["sensor_10"] = raw["sensor_10"].to_numpy(dtype=np.float64)
            values = np.column_stack([by_name[name] for name in FD001_MODEL_FEATURES]).astype(np.float32)
            model_order = FD001_MODEL_FEATURES
        else:
            pre = self.preprocessors[dataset]
            settings_names = pre["setting_features"]
            sensor_names = pre["sensor_features"]
            settings_scaled = pre["setting_scaler"].transform(raw[settings_names].astype(np.float64))
            regimes = pre["regime_model"].predict(settings_scaled)
            sensor_values = np.empty((len(raw), len(sensor_names)), dtype=np.float64)
            raw_sensors = raw[sensor_names].to_numpy(dtype=np.float64)
            for regime in range(pre["regime_model"].n_clusters):
                mask = regimes == regime
                if mask.any():
                    sensor_values[mask] = pre["regime_sensor_scalers"][regime].transform(raw_sensors[mask])
            transformed = {name: settings_scaled[:, i] for i, name in enumerate(settings_names)}
            transformed.update({name: sensor_values[:, i] for i, name in enumerate(sensor_names)})
            model_order = list(pre["feature_order"])
            values = np.column_stack([transformed[name] for name in model_order]).astype(np.float32)
        original_count = len(values)
        padded = max(0, WINDOW - original_count)
        truncated = max(0, original_count - WINDOW)
        if padded:
            values = np.concatenate([np.repeat(values[:1], padded, axis=0), values], axis=0)
        if len(values) > WINDOW:
            values = values[-WINDOW:]
        seq = np.ascontiguousarray(values[None, :, :], dtype=np.float32)
        if seq.shape != (1, WINDOW, len(model_order)) or not np.isfinite(seq).all():
            raise BackendError(422, "invalid_processed_sequence", "Preprocessed input is invalid")
        return seq, {"input_rows": original_count, "window_length": WINDOW, "left_pad_rows": padded,
                     "discarded_early_rows": truncated, "feature_order": list(model_order),
                     "preprocessing": "saved training scaler and dataset-specific transform; no fitting performed"}

    def parse_csv(self, dataset: str, text: str) -> list[dict]:
        if len(text.encode("utf-8")) > self.settings.max_csv_bytes:
            raise BackendError(413, "csv_too_large", "CSV text exceeds the configured size limit")
        try:
            frame = pd.read_csv(io.StringIO(text))
        except Exception as exc:
            raise BackendError(422, "invalid_csv", "CSV could not be parsed") from exc
        if len(frame) > self.settings.max_csv_rows:
            raise BackendError(413, "csv_too_many_rows",
                               f"CSV exceeds the maximum of {self.settings.max_csv_rows} data rows")
        if "cycle" not in frame:
            raise BackendError(422, "missing_cycle", "CSV input must include a cycle column")
        if "engine_id" in frame:
            if frame.engine_id.isna().any() or not np.isfinite(pd.to_numeric(frame.engine_id, errors="coerce").to_numpy(dtype=float)).all():
                raise BackendError(422, "invalid_engine_id", "CSV engine_id values must be finite numeric values")
            engine_values = pd.to_numeric(frame.engine_id, errors="raise").to_numpy(dtype=float)
            if (engine_values < 1).any() or not np.equal(engine_values, np.floor(engine_values)).all():
                raise BackendError(422, "invalid_engine_id", "CSV engine_id values must be positive integers")
            if frame.engine_id.nunique(dropna=False) != 1:
                raise BackendError(422, "multiple_engines", "One request may contain rows for exactly one engine")
            frame = frame.drop(columns=["engine_id"])
        required = set(FD001_REQUIRED_RAW_FEATURES if dataset == "FD001" else FD002_FEATURES)
        expected = required | {"cycle"}
        if set(frame.columns) != expected:
            raise BackendError(422, "invalid_csv_columns", "CSV columns must match the exact raw feature contract plus cycle", {"missing": sorted(expected-set(frame.columns)), "unexpected": sorted(set(frame.columns)-expected)})
        if frame.empty or frame.isna().any().any():
            raise BackendError(422, "invalid_csv_values", "CSV cannot be empty or contain missing values")
        if not np.isfinite(frame.to_numpy(dtype=np.float64)).all():
            raise BackendError(422, "invalid_csv_values", "CSV values must be finite numeric values")
        cycles = frame.cycle.to_numpy(dtype=float)
        if not np.equal(cycles, np.floor(cycles)).all() or (cycles < 1).any():
            raise BackendError(422, "invalid_cycle", "CSV cycle values must be positive integers")
        if frame.cycle.duplicated().any() or (np.diff(cycles) <= 0).any():
            raise BackendError(422, "invalid_cycle_order", "CSV cycle values must be unique and strictly increasing")
        return frame.to_dict(orient="records")

    def prepare_request(self, dataset: str, sequence: list[dict] | None, csv_text: str | None):
        rows = sequence if sequence is not None else self.parse_csv(dataset, csv_text or "")
        seq, metadata = self._preprocess(dataset, rows)
        metadata["input_format"] = "CSV text" if csv_text is not None else "named JSON sequence"
        return seq, metadata, rows

    def predict(self, dataset: str, name: str, sequence: np.ndarray) -> float:
        entry = self.models[(dataset, name)]
        with entry.lock:
            if entry.kind == "xgboost":
                pred = float(self._predict_xgb(entry.model, sequence)[0])
            else:
                entry.model.eval()
                with torch.no_grad():
                    pred = float(entry.model(torch.from_numpy(sequence)).cpu().numpy().reshape(-1)[0])
        if not np.isfinite(pred):
            raise BackendError(503, "non_finite_prediction", "Model returned a non-finite prediction")
        return pred

    def uncertainty(self, dataset: str, name: str, sequence: np.ndarray) -> dict:
        if self.calibration is None:
            raise BackendError(503, "calibration_unavailable", "Frozen validation calibration is unavailable")
        entry = self.models[(dataset, name)]
        calibration = self.calibration.get("models", {}).get(f"{dataset}/{name}")
        if calibration is None or calibration.get("checkpoint_sha256") != entry.sha256:
            raise BackendError(503, "calibration_checkpoint_mismatch", "No frozen calibration matches this checkpoint")
        with entry.lock:
            if entry.kind == "torch":
                draws = []
                entry.model.eval()
                for module in entry.model.modules():
                    if isinstance(module, torch.nn.Dropout):
                        module.train()
                for i in range(self.settings.mc_passes):
                    torch.manual_seed(42042 + i)
                    with torch.no_grad():
                        draws.append(float(entry.model(torch.from_numpy(sequence)).cpu().numpy().reshape(-1)[0]))
                entry.model.eval()
                values = np.asarray(draws, dtype=np.float64)
                mean = float(values.mean()); std = float(values.std(ddof=1)); variance = float(values.var(ddof=1))
                raw = {"50": [float(np.percentile(values, 25)), float(np.percentile(values, 75))],
                       "80": [float(np.percentile(values, 10)), float(np.percentile(values, 90))],
                       "90": [float(np.percentile(values, 5)), float(np.percentile(values, 95))]}
                scale = max(std, 1e-6)
                method = "MC Dropout predictive standard deviation"
            else:
                self._ensure_xgb_validation(dataset, entry.model)
                mean = self.predict(dataset, name, sequence)
                val_pred, val_y = self.xgb_validation[dataset]
                residual = val_pred - val_y
                order = np.argsort(np.abs(val_pred - mean), kind="stable")[:min(30, len(val_pred))]
                scale = max(float(np.sqrt(np.mean(np.square(residual[order])))), 1e-6)
                std = scale; variance = scale ** 2
                raw = {"50": [mean - .67448975 * scale, mean + .67448975 * scale],
                       "80": [mean - 1.28155157 * scale, mean + 1.28155157 * scale],
                       "90": [mean - 1.64485363 * scale, mean + 1.64485363 * scale]}
                method = "K=30 nearest validation residual RMS scale (diagnostic, not probabilistic guarantee)"
        intervals = {}
        for cov, factor in calibration["calibration_factors"].items():
            radius = float(factor) * scale
            intervals[cov] = {"lower": mean - radius, "upper": mean + radius}
        if not all(np.isfinite([mean, std, variance, *[v for pair in raw.values() for v in pair], *[z for i in intervals.values() for z in i.values()]])):
            raise BackendError(503, "non_finite_uncertainty", "Uncertainty calculation produced non-finite values")
        return {"mean_prediction": mean, "standard_deviation": std, "variance": variance,
                "raw_reference_intervals": raw, "calibrated_intervals": intervals,
                "mc_passes": self.settings.mc_passes if entry.kind == "torch" else None,
                "method": method, "calibration_source": "frozen validation-only calibration",
                "calibration_sha256": self.calibration_sha256,
                "guarantee": "No conditional coverage or industrial failure guarantee is implied."}

    def explain(self, dataset: str, name: str, sequence: np.ndarray) -> dict:
        entry = self.models[(dataset, name)]
        features = FD001_MODEL_FEATURES if dataset == "FD001" else FD002_FEATURES
        with entry.lock:
            prediction = self.predict(dataset, name, sequence)
            if entry.kind == "xgboost":
                temporal_values, shap_values, base = xgb_shap(entry.model, sequence, sequence_features(sequence)[1])
                mapping = [map_temporal_feature(n, features) for n in sequence_features(sequence)[1]]
                rows = [{"statistic": stat, "feature": feature, "contribution": float(shap_values[0, i])}
                        for i, (stat, feature) in enumerate(mapping)]
                aggregate = {}
                for row in rows:
                    cell = aggregate.setdefault(row["feature"], {"mean_absolute_contribution": 0.0, "signed_contribution": 0.0})
                    cell["mean_absolute_contribution"] += abs(row["contribution"])
                    cell["signed_contribution"] += row["contribution"]
                items = [{"feature": key, **value} for key, value in aggregate.items()]
                items.sort(key=lambda row: row["mean_absolute_contribution"], reverse=True)
                temporal = sorted(rows, key=lambda row: abs(row["contribution"]), reverse=True)[:20]
                base_value = float(base[0])
                method = "Native exact TreeSHAP over latest, mean, std, min, max, and slope temporal features"
                positive = "raises prediction relative to the TreeSHAP expected value"
                output = {"base_value": base_value, "temporal_contributions": temporal,
                          "feature_importance": items[:20], "additivity_verified": bool(np.allclose(shap_values.sum(axis=1) + base, [prediction], atol=1e-4, rtol=1e-4))}
            else:
                from src.explainability.generate_explanations import ig_attributions
                baseline = self.training_medians[dataset]
                attrs = ig_attributions(entry.model, sequence, baseline, steps=16, chunk_size=1)[0]
                if not np.isfinite(attrs).all():
                    raise BackendError(503, "non_finite_attribution", "Integrated Gradients produced non-finite values")
                importance = np.mean(np.abs(attrs), axis=0)
                signed = np.mean(attrs, axis=0)
                items = [{"feature": feature, "mean_absolute_attribution": float(importance[i]),
                          "mean_signed_attribution": float(signed[i])} for i, feature in enumerate(features)]
                items.sort(key=lambda row: row["mean_absolute_attribution"], reverse=True)
                times = np.mean(np.abs(attrs), axis=1)
                time_rows = [{"time_index_oldest_0": t, "mean_absolute_attribution": float(times[t])} for t in range(WINDOW)]
                base_value = self.predict(dataset, name, baseline[None, ...])
                method = "Integrated Gradients, 16 trapezoidal steps, per-time training median baseline"
                positive = "raises prediction relative to the training-median baseline"
                output = {"feature_importance": items, "time_importance": time_rows,
                          "attribution_shape": list(attrs.shape), "finite": bool(np.isfinite(attrs).all())}
        return {"dataset": dataset, "model": name, "predicted_rul": prediction, "method": method,
                "baseline_prediction": base_value, "positive_contribution_interpretation": positive,
                "causal_claim": False, **output}

    def sensor_analysis(self, rows: list[dict]) -> dict:
        cleaned = [{k: v for k, v in row.items() if k != "cycle"} for row in rows]
        keys = [k for k in cleaned[0] if k != "engine_id"]
        result = []
        for feature in keys:
            values = np.asarray([r[feature] for r in cleaned], dtype=np.float64)
            recent = float(values[-1] - values[-min(5, len(values))]) if len(values) > 1 else 0.0
            result.append({"feature": feature, "mean": float(values.mean()), "standard_deviation": float(values.std()),
                           "minimum": float(values.min()), "maximum": float(values.max()),
                           "latest_value": float(values[-1]), "recent_change_from_5th_latest": recent})
        return {"rows": len(rows), "features": result,
                "interpretation": "Descriptive statistics over submitted raw sensor values; trends are not fault diagnoses."}

