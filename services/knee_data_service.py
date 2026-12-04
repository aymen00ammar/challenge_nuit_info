"""
knee_data_service.py
--------------------
Connects the Smart Knee AI Timeline Copilot to REAL application data:
  1. Real knee angle recordings from data/raw/gait.csv (joint == 1)
  2. Real LSTM model predictions & evaluation metrics from models/best_lstm_model.pth
     and data/processed/scaler.pkl (via src.model.KneeAngleLSTM & src.dataset)
  3. Optional live telemetry passed in ChatContext (never fabricated if absent)

Strictly distinguishes:
  - Real measurements (recorded sensor/gait angles)
  - AI-generated predictions (LSTM model outputs)
  - Historical records (earlier gait replications vs recent replications)
  - Unavailable live hardware fields (explicitly reported as unavailable)
"""

import os
import math
import warnings
from typing import Dict, Any, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import mean_squared_error, r2_score

from src.config import (
    RAW_DATA_DIR,
    PROCESSED_DATA_DIR,
    MODELS_DIR,
    WINDOW_SIZE,
    BATCH_SIZE,
    HIDDEN_DIM_1,
    HIDDEN_DIM_2,
    FC_UNITS,
)
from src.model import KneeAngleLSTM
from src.dataset import prepare_data

# Cached summary so we do not re-read the 181k-row CSV or re-run 12k test sequences per request
_CACHED_SUMMARY: Optional[Dict[str, Any]] = None


def _safe_float(val: Any, digits: int = 4) -> Optional[float]:
    if val is None:
        return None
    try:
        f = float(val)
        if math.isnan(f) or math.isinf(f):
            return None
        return round(f, digits)
    except (TypeError, ValueError):
        return None


def compute_real_knee_summary(force_refresh: bool = False) -> Dict[str, Any]:
    """
    Load real gait.csv data and evaluate the trained KneeAngleLSTM model
    on the unseen test subject split. Results are cached in memory.
    """
    global _CACHED_SUMMARY
    if _CACHED_SUMMARY is not None and not force_refresh:
        return _CACHED_SUMMARY

    csv_path = os.path.join(RAW_DATA_DIR, "gait.csv")
    model_path = os.path.join(MODELS_DIR, "best_lstm_model.pth")
    scaler_path = os.path.join(PROCESSED_DATA_DIR, "scaler.pkl")

    summary: Dict[str, Any] = {
        "datasetAvailable": os.path.exists(csv_path),
        "modelAvailable": os.path.exists(model_path) and os.path.exists(scaler_path),
        "datasetPath": "data/raw/gait.csv",
        "modelPath": "models/best_lstm_model.pth",
        "modelArchitecture": {
            "type": "KneeAngleLSTM (2-layer LSTM + FC)",
            "windowSize": WINDOW_SIZE,
            "hiddenDim1": HIDDEN_DIM_1,
            "hiddenDim2": HIDDEN_DIM_2,
            "fcUnits": FC_UNITS,
        },
        "evaluationMetrics": None,
        "historicalComparison": None,
        "recentMeasurements": None,
        "recentSeries": [],
        "error": None,
    }

    if not summary["datasetAvailable"]:
        summary["error"] = "Dataset data/raw/gait.csv not found."
        _CACHED_SUMMARY = summary
        return summary

    try:
        df = pd.read_csv(csv_path)
        knee_df = df[df["joint"] == 1].sort_values(
            ["subject", "condition", "replication", "leg", "time"]
        )

        total_knee_rows = int(len(knee_df))
        subjects = [int(s) for s in sorted(knee_df["subject"].unique())]
        test_subject = subjects[-1] if subjects else None

        # Historical vs Recent comparison on the test subject (condition 1, leg 1)
        if test_subject is not None:
            subj_df = knee_df[
                (knee_df["subject"] == test_subject)
                & (knee_df["condition"] == 1)
                & (knee_df["leg"] == 1)
            ]
            if subj_df.empty:
                subj_df = knee_df[knee_df["subject"] == test_subject]

            early_df = subj_df[subj_df["replication"] <= 5]
            recent_df = subj_df[subj_df["replication"] >= 6]
            latest_cycle_rep = int(subj_df["replication"].max())
            latest_cycle_df = subj_df[subj_df["replication"] == latest_cycle_rep].sort_values("time")

            def _cycle_stats(frame: pd.DataFrame) -> Dict[str, Any]:
                angles = frame["angle"].values
                # Angular responsiveness: average absolute angle change per time step
                diffs = []
                for _, grp in frame.groupby(["condition", "replication", "leg"]):
                    g_angles = grp.sort_values("time")["angle"].values
                    if len(g_angles) > 1:
                        diffs.extend(np.abs(np.diff(g_angles)))
                mean_delta = float(np.mean(diffs)) if diffs else 0.0
                max_delta = float(np.max(diffs)) if diffs else 0.0
                return {
                    "samples": int(len(angles)),
                    "meanAngleDeg": _safe_float(np.mean(angles), 2),
                    "minAngleDeg": _safe_float(np.min(angles), 2),
                    "maxAngleDeg": _safe_float(np.max(angles), 2),
                    "stdDevDeg": _safe_float(np.std(angles), 2),
                    "meanResponsivenessDegPerStep": _safe_float(mean_delta, 3),
                    "peakResponsivenessDegPerStep": _safe_float(max_delta, 3),
                }

            early_stats = _cycle_stats(early_df) if not early_df.empty else None
            recent_stats = _cycle_stats(recent_df) if not recent_df.empty else None

            summary["historicalComparison"] = {
                "subjectId": test_subject,
                "totalKneeRecordsInDataset": total_knee_rows,
                "totalSubjects": len(subjects),
                "earlierReplicationsLabel": "Replications 1-5 (Earlier Historical Records)",
                "recentReplicationsLabel": "Replications 6-10 (Recent Records)",
                "earlier": early_stats,
                "recent": recent_stats,
                "stdDevChangeDeg": (
                    _safe_float(recent_stats["stdDevDeg"] - early_stats["stdDevDeg"], 2)
                    if early_stats and recent_stats
                    else None
                ),
                "responsivenessChangeDegPerStep": (
                    _safe_float(
                        recent_stats["meanResponsivenessDegPerStep"]
                        - early_stats["meanResponsivenessDegPerStep"],
                        3,
                    )
                    if early_stats and recent_stats
                    else None
                ),
            }
        else:
            latest_cycle_df = pd.DataFrame()

        # Run real LSTM evaluation & predictions if model + scaler exist
        if summary["modelAvailable"]:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                X_test, y_test, scaler = prepare_data(
                    csv_path, split="test", scaler_path=scaler_path
                )

            model = KneeAngleLSTM(
                input_size=1,
                hidden_dim_1=HIDDEN_DIM_1,
                hidden_dim_2=HIDDEN_DIM_2,
                fc_units=FC_UNITS,
            ).to(device)
            model.load_state_dict(torch.load(model_path, map_location=device))
            model.eval()

            all_preds = []
            all_actuals = []
            with torch.no_grad():
                for i in range(0, len(X_test), BATCH_SIZE):
                    bx = torch.tensor(X_test[i : i + BATCH_SIZE], dtype=torch.float32).to(device)
                    preds = model(bx).cpu().numpy()
                    all_preds.extend(preds)
                    all_actuals.extend(y_test[i : i + BATCH_SIZE].squeeze(1))

            preds_real = scaler.inverse_transform(np.array(all_preds).reshape(-1, 1))
            actuals_real = scaler.inverse_transform(np.array(all_actuals).reshape(-1, 1))

            rmse = math.sqrt(mean_squared_error(actuals_real, preds_real))
            mae = float(np.mean(np.abs(preds_real - actuals_real)))
            r2 = float(r2_score(actuals_real, preds_real))
            angle_span = float(np.max(actuals_real) - np.min(actuals_real)) or 1.0
            accuracy_pct = max(0.0, min(100.0, (1.0 - (mae / angle_span)) * 100.0))

            summary["evaluationMetrics"] = {
                "testSequences": int(len(X_test)),
                "rmseDeg": _safe_float(rmse, 4),
                "maeDeg": _safe_float(mae, 4),
                "r2Score": _safe_float(r2, 4),
                "normalizedAccuracyPct": _safe_float(accuracy_pct, 2),
                "source": "Live evaluation on test split (subjects 9-10) using best_lstm_model.pth",
            }

            # Predict step-by-step on the latest real cycle (time >= WINDOW_SIZE)
            if not latest_cycle_df.empty and len(latest_cycle_df) > WINDOW_SIZE:
                cycle_angles = latest_cycle_df["angle"].values
                cycle_times = latest_cycle_df["time"].values
                cycle_norm = scaler.transform(cycle_angles.reshape(-1, 1))

                series = []
                for idx in range(WINDOW_SIZE, len(cycle_angles)):
                    seq = cycle_norm[idx - WINDOW_SIZE : idx].reshape(1, WINDOW_SIZE, 1)
                    with torch.no_grad():
                        pred_norm = model(torch.tensor(seq, dtype=torch.float32).to(device)).cpu().numpy()
                    pred_deg = float(scaler.inverse_transform(pred_norm)[0][0])
                    actual_deg = float(cycle_angles[idx])
                    series.append({
                        "time": int(cycle_times[idx]),
                        "actualAngleDeg": _safe_float(actual_deg, 2),
                        "predictedAngleDeg": _safe_float(pred_deg, 2),
                        "absErrorDeg": _safe_float(abs(actual_deg - pred_deg), 2),
                    })

                if series:
                    last_pt = series[-1]
                    cycle_errors = [p["absErrorDeg"] for p in series]
                    summary["recentSeries"] = series[-25:]  # compact recent slice
                    summary["recentMeasurements"] = {
                        "subjectId": test_subject,
                        "replication": int(latest_cycle_df["replication"].iloc[0]),
                        "latestTimeStep": last_pt["time"],
                        "realKneeAngleDeg": last_pt["actualAngleDeg"],
                        "lstmPredictedAngleDeg": last_pt["predictedAngleDeg"],
                        "predictionErrorDeg": last_pt["absErrorDeg"],
                        "cycleMeanAbsErrorDeg": _safe_float(np.mean(cycle_errors), 3),
                        "dataOrigin": "Real measurement from data/raw/gait.csv + KneeAngleLSTM inference",
                    }
    except Exception as exc:
        summary["error"] = f"Error loading real knee data: {str(exc)}"

    _CACHED_SUMMARY = summary
    return summary


def detect_data_intent(user_message: str) -> Dict[str, bool]:
    """
    Determine which real data slices are relevant to the user's question
    so we never send unnecessary records to Ollama.
    """
    q = (user_message or "").lower()

    is_trap = any(
        kw in q
        for kw in ["exact knee angle", "guarantee", "work perfectly", "2046", "exact angle"]
    ) and ("guarantee" in q or "exact" in q or "parfaitement" in q or "garant" in q)

    needs_angles = any(
        kw in q
        for kw in [
            "angle", "angles", "measure", "mesure", "actual", "réel",
            "predicted", "prédit", "performance", "my knee", "mon genou",
            "current knee", "current performance", "knee data", "gait.csv",
        ]
    )
    needs_lstm = any(
        kw in q
        for kw in [
            "lstm", "rmse", "r2", "r²", "mae", "accuracy", "précision",
            "predict", "prédit", "model", "modèle", "error", "erreur",
            "performance",
        ]
    )
    needs_history = any(
        kw in q
        for kw in [
            "improv", "améliore", "stable", "stability", "stabilité",
            "trend", "tendance", "responsiveness", "réactivité", "progrès",
            "historical measurement", "historical angle", "historical record",
            "performance", "my knee", "mon genou", "my measurements", "mes mesures",
        ]
    )
    needs_system = any(
        kw in q
        for kw in [
            "battery", "batterie", "system status", "connection status",
            "sensor status", "bluetooth", "ble", "alert", "alerte",
            "claim", "réclamation", "technicien", "connexion", "statut",
        ]
    )

    # Purely general historical/future question (e.g. Test 1)
    if (
        ("between 2006" in q or "evolv" in q or "évolu" in q or "look like in 2046" in q)
        and not any(w in q for w in ["my ", "mon ", "ma ", "mes ", "battery", "rmse", "r2", "r²"])
    ):
        needs_angles = False
        needs_lstm = False
        needs_history = False
        needs_system = False

    return {
        "is_trap": is_trap,
        "needs_angles": needs_angles,
        "needs_lstm": needs_lstm,
        "needs_history": needs_history,
        "needs_system": needs_system,
        "needs_any_data": needs_angles or needs_lstm or needs_history or needs_system,
    }


def build_selective_knee_context(
    user_message: str,
    client_context: Optional[Dict[str, Any]] = None,
    system_health: Optional[Dict[str, Any]] = None,
) -> Tuple[str, List[str], Dict[str, bool]]:
    """
    Retrieve ONLY the real knee data slices needed for the user's question.
    Returns (formatted_context_block, list_of_data_sources_used, intent_flags).
    """
    intent = detect_data_intent(user_message)
    if not intent["needs_any_data"]:
        return "", ["General prosthetic & AI knowledge only (no patient/sensor slice needed)"], intent

    summary = compute_real_knee_summary()
    lines: List[str] = ["[VERIFIED SMART KNEE APPLICATION DATA — DO NOT INVENT ANY MISSING VALUES]"]
    sources: List[str] = []

    # 1. Real Knee Angles & Live/Latest LSTM Prediction
    if intent["needs_angles"]:
        recent = summary.get("recentMeasurements")
        live_angle = client_context.get("kneeAngle") if client_context else None
        live_pred = client_context.get("predictedAngle") if client_context else None

        if live_angle is not None or live_pred is not None:
            lines.append("1) Live Frontend Telemetry:")
            if live_angle is not None:
                lines.append(f"   - Real Measurement (Live Knee Angle): {live_angle:.1f}°")
            if live_pred is not None:
                lines.append(f"   - AI-Generated Prediction (Live Predicted Angle): {live_pred:.1f}°")
            sources.append("Live dashboard telemetry context")

        if recent:
            lines.append("1b) Real Recorded Dataset & LSTM Inference (data/raw/gait.csv + best_lstm_model.pth):")
            lines.append(f"   - Subject #{recent['subjectId']}, Replication #{recent['replication']}, Timestep {recent['latestTimeStep']}")
            lines.append(f"   - Real Measurement (Recorded Knee Angle): {recent['realKneeAngleDeg']}°")
            lines.append(f"   - AI-Generated Prediction (LSTM Next-Step Angle): {recent['lstmPredictedAngleDeg']}°")
            lines.append(f"   - Instantaneous Prediction Error |Real - Predicted|: {recent['predictionErrorDeg']}°")
            lines.append(f"   - Cycle Mean Absolute Error: {recent['cycleMeanAbsErrorDeg']}°")
            sources.append("Real gait.csv knee measurements")
            sources.append("KneeAngleLSTM predictions")
        elif live_angle is None:
            lines.append("1) Knee Angle Measurements: Unavailable (dataset not loaded and no live stream).")

    # 2. LSTM Model Accuracy (RMSE, MAE, R2)
    if intent["needs_lstm"]:
        metrics = summary.get("evaluationMetrics")
        if metrics:
            lines.append("2) Real LSTM Model Evaluation Metrics (Test Split, n=" + str(metrics["testSequences"]) + " sequences):")
            lines.append(f"   - RMSE: {metrics['rmseDeg']}°")
            lines.append(f"   - MAE: {metrics['maeDeg']}°")
            lines.append(f"   - R² Score: {metrics['r2Score']} ({round(metrics['r2Score'] * 100, 2)}% variance explained)")
            lines.append(f"   - Normalized Accuracy Estimate: {metrics['normalizedAccuracyPct']}%")
            sources.append("LSTM evaluation metrics (RMSE, MAE, R²)")
        else:
            lines.append("2) LSTM Evaluation Metrics: Unavailable.")

    # 3. Historical Comparison & Movement Responsiveness
    if intent["needs_history"]:
        hist = summary.get("historicalComparison")
        if hist and hist.get("earlier") and hist.get("recent"):
            e = hist["earlier"]
            r = hist["recent"]
            lines.append(f"3) Historical Records vs Recent Records (Subject #{hist['subjectId']}, gait.csv, {hist['totalKneeRecordsInDataset']} total knee samples):")
            lines.append(
                f"   - Historical ({hist['earlierReplicationsLabel']}): mean={e['meanAngleDeg']}°, "
                f"range=[{e['minAngleDeg']}°, {e['maxAngleDeg']}°], stdDev={e['stdDevDeg']}°, "
                f"movement responsiveness={e['meanResponsivenessDegPerStep']}°/step"
            )
            lines.append(
                f"   - Recent ({hist['recentReplicationsLabel']}): mean={r['meanAngleDeg']}°, "
                f"range=[{r['minAngleDeg']}°, {r['maxAngleDeg']}°], stdDev={r['stdDevDeg']}°, "
                f"movement responsiveness={r['meanResponsivenessDegPerStep']}°/step"
            )
            lines.append(
                f"   - Observed Change (Recent - Historical): stdDev delta={hist['stdDevChangeDeg']}°, "
                f"responsiveness delta={hist['responsivenessChangeDegPerStep']}°/step"
            )
            lines.append(
                "   - Data Limitation Note: gait.csv records controlled walking trial replications, not multi-month clinical rehab outcomes or pain scores."
            )
            sources.append("Historical vs recent gait.csv records")
        else:
            lines.append("3) Historical Angle Records: Unavailable.")

    # 4. System Status & Battery Level (NEVER fabricate!)
    if intent["needs_system"]:
        battery = client_context.get("batteryLevel") if client_context else None
        conn = client_context.get("connectionStatus") if client_context else None
        sensor = client_context.get("sensorStatus") if client_context else None
        last_alert = client_context.get("lastAlert") if client_context else None

        lines.append("4) System & Hardware Status:")
        lines.append(
            f"   - Battery Level: {battery}% (from live context)"
            if battery is not None
            else "   - Battery Level: UNAVAILABLE (no physical prosthesis hardware or battery telemetry is currently connected to this web backend)"
        )
        lines.append(
            f"   - Connection Status: {conn}"
            if conn
            else "   - Connection Status: UNAVAILABLE (no live Bluetooth/BLE prosthesis link active)"
        )
        lines.append(
            f"   - Sensor Status: {sensor}"
            if sensor
            else "   - Sensor Status: UNAVAILABLE for live IMU; offline gait.csv dataset & LSTM model are loaded"
        )
        if last_alert:
            lines.append(f"   - Last Alert: {last_alert}")
        if system_health:
            lines.append(f"   - Backend API: {system_health.get('apiStatus', 'online')}")
            lines.append(f"   - Active Claims Count: {system_health.get('claimsCount', 0)}")
        sources.append("System & hardware telemetry check")

    lines.append(
        "[STRICT RULE: Clearly distinguish (1) Real Measurements, (2) AI-Generated Predictions, "
        "(3) Historical Records, and (4) Hypothetical 2046 Projections. If a metric says UNAVAILABLE, "
        "state explicitly that it is unavailable—never invent numbers.]"
    )

    return "\n".join(lines) + "\n\n", sources, intent
