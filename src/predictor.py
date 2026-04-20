"""
predictor.py — WHOOP RPM Inference Module
==========================================
Loads trained artifacts once at startup and exposes a single predict() entry
point called by the RPM backend each time a new day's wearable data arrives.

Usage (direct):
    python predictor.py --artifacts-dir outputs \
                        --patient-csv   data/patient_P042_last7days.csv \
                        --patient-id    P-042

Usage (imported):
    from predictor import WhoopPredictor
    predictor = WhoopPredictor(artifacts_dir="outputs")
    result    = predictor.predict(patient_id="P-042", window_df=df)
"""

import argparse
import json
import warnings
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

warnings.filterwarnings("ignore", category=UserWarning)

# ── Zone / alert constants (must match training) ──────────────────────────────
RED_THRESHOLD    = 50
YELLOW_THRESHOLD = 67
RECOVERY_SCALE   = 100.0

ZONE_NAMES  = {0: "Red", 1: "Yellow", 2: "Green"}
ZONE_EMOJIS = {0: "🔴", 1: "🟡", 2: "🟢"}

# Alert logic:
#   HIGH   → anomaly AND Red zone
#   MEDIUM → anomaly OR Red zone (but not both)
#   LOW    → Yellow/Green, no anomaly
ALERT_LEVELS = {
    (True,  True):  "HIGH",
    (True,  False): "MEDIUM",
    (False, True):  "MEDIUM",
    (False, False): "LOW",
}

BASE_TIME_FEATURES = [
    'recovery_score','day_strain','sleep_hours','sleep_efficiency','sleep_performance',
    'light_sleep_hours','rem_sleep_hours','deep_sleep_hours','wake_ups',
    'time_to_fall_asleep_min','hrv','resting_heart_rate','respiratory_rate',
    'skin_temp_deviation','calories_burned','workout_completed','activity_duration_min',
    'activity_strain','avg_heart_rate','max_heart_rate','activity_calories',
    'hr_zone_1_min','hr_zone_2_min','hr_zone_3_min','hr_zone_4_min','hr_zone_5_min',
    'hrv_delta','rhr_delta','sleep_balance','strain_recovery_ratio',
    'sleep_eff_7d','hrv_delta_7d','rhr_delta_7d','strain_7d','recovery_7d',
    'dow_sin','dow_cos',
]
STATIC_NUMERIC     = ['age', 'weight_kg', 'height_cm', 'bmi']
STATIC_CATEGORICAL = ['gender', 'fitness_level', 'primary_sport']

REQUIRED_WINDOW_COLUMNS = [
    'date','day_of_week','age','gender','weight_kg','height_cm','fitness_level',
    'primary_sport','recovery_score','day_strain','sleep_hours','sleep_efficiency',
    'sleep_performance','light_sleep_hours','rem_sleep_hours','deep_sleep_hours',
    'wake_ups','time_to_fall_asleep_min','hrv','resting_heart_rate','hrv_baseline',
    'rhr_baseline','respiratory_rate','skin_temp_deviation','calories_burned',
    'workout_completed','activity_type','activity_duration_min','activity_strain',
    'avg_heart_rate','max_heart_rate','activity_calories','hr_zone_1_min',
    'hr_zone_2_min','hr_zone_3_min','hr_zone_4_min','hr_zone_5_min',
    'workout_time_of_day',
]


# ── Model definitions (must match training architecture) ─────────────────────

class SequenceAutoencoder(nn.Module):
    def __init__(self, n_features, hidden_size, latent_size, dropout=0.2):
        super().__init__()
        self.encoder     = nn.LSTM(n_features, hidden_size, batch_first=True, num_layers=2, dropout=dropout)
        self.to_latent   = nn.Linear(hidden_size, latent_size)
        self.from_latent = nn.Linear(latent_size, hidden_size)
        self.decoder     = nn.LSTM(n_features, hidden_size, batch_first=True, num_layers=2, dropout=dropout)
        self.output_proj = nn.Linear(hidden_size, n_features)

    def forward(self, x):
        _, (h, _)  = self.encoder(x)
        z          = self.to_latent(h[-1])
        hidden     = torch.tanh(self.from_latent(z)).unsqueeze(0).repeat(2, 1, 1)
        cell       = torch.zeros_like(hidden)
        dec_out, _ = self.decoder(torch.zeros_like(x), (hidden, cell))
        return self.output_proj(dec_out)


class ForecastNet(nn.Module):
    def __init__(self, seq_features, static_features,
                 reg_hidden=96, cls_hidden=64,
                 reg_head_hidden=128, cls_head_hidden=64,
                 horizon=5, dropout=0.2):
        super().__init__()
        self.lstm_reg    = nn.LSTM(seq_features, reg_hidden,
                                   batch_first=True, num_layers=2, dropout=dropout)
        self.lstm_cls    = nn.LSTM(seq_features, cls_hidden,
                                   batch_first=True, num_layers=2, dropout=dropout)
        self.static_proj = nn.Sequential(
            nn.Linear(static_features, reg_hidden), nn.ReLU(), nn.Dropout(dropout),
        )
        self.reg_head = nn.Sequential(
            nn.Linear(reg_hidden * 2,    reg_head_hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(reg_head_hidden,   reg_head_hidden // 2), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(reg_head_hidden // 2, horizon),
        )
        self.cls_head = nn.Sequential(
            nn.Linear(cls_hidden + reg_hidden, cls_head_hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(cls_head_hidden, 3),
        )

    def forward(self, x_seq, x_static):
        _, (h_reg, _) = self.lstm_reg(x_seq)
        _, (h_cls, _) = self.lstm_cls(x_seq)
        static_repr   = self.static_proj(x_static)
        return (self.reg_head(torch.cat([h_reg[-1], static_repr], dim=1)),
                self.cls_head(torch.cat([h_cls[-1], static_repr], dim=1)))


# ── Prediction output dataclass ───────────────────────────────────────────────

@dataclass
class PredictionResult:
    # Identity
    patient_id:           str
    as_of_date:           str
    inference_utc:        str

    # Current state
    current_recovery:     float    # last known raw recovery score (0-100)
    current_zone:         str      # zone of current_recovery

    # Zone forecast (classification)
    predicted_zone:       str      # forecast zone for next 5-day window
    predicted_zone_index: int      # 0=Red,1=Yellow,2=Green
    zone_confidence:      float    # softmax probability of predicted zone
    zone_probabilities:   dict     # {Red: p, Yellow: p, Green: p}

    # Regression trend (delta)
    recovery_trend:       str      # "improving" / "stable" / "declining"
    delta_day_1:          float    # predicted Δ recovery on day 1 (pts)
    delta_day_2:          float
    delta_day_3:          float
    delta_day_4:          float
    delta_day_5:          float
    predicted_absolute:   list     # [abs_score_day_1 .. abs_score_day_5]

    # Anomaly detection
    anomaly_flag:         bool
    anomaly_score:        float    # reconstruction MSE
    anomaly_threshold:    float    # training q95 threshold

    # Combined alert
    alert_level:          str      # HIGH / MEDIUM / LOW
    alert_reasons:        list     # human-readable reasons

    def to_dict(self) -> dict:
        return asdict(self)

    def summary(self) -> str:
        emoji  = ZONE_EMOJIS[self.predicted_zone_index]
        lines  = [
            f"{'─'*55}",
            f"  Patient        : {self.patient_id}",
            f"  As of          : {self.as_of_date}",
            f"  Current score  : {self.current_recovery:.1f}  ({self.current_zone})",
            f"  Predicted zone : {emoji} {self.predicted_zone}  "
            f"(confidence {self.zone_confidence:.1%})",
            f"  Zone probs     : Red {self.zone_probabilities['Red']:.2f}  "
            f"Yellow {self.zone_probabilities['Yellow']:.2f}  "
            f"Green {self.zone_probabilities['Green']:.2f}",
            f"  Trend          : {self.recovery_trend}",
            f"  Δ recovery     : "
            + "  ".join(f"D{i+1}:{d:+.1f}" for i, d in enumerate([
                self.delta_day_1, self.delta_day_2, self.delta_day_3,
                self.delta_day_4, self.delta_day_5,
            ])),
            f"  Abs forecast   : "
            + "  ".join(f"D{i+1}:{s:.0f}" for i, s in enumerate(self.predicted_absolute)),
            f"  Anomaly        : {'⚠ YES' if self.anomaly_flag else 'No'}  "
            f"(score {self.anomaly_score:.4f} / threshold {self.anomaly_threshold:.4f})",
            f"  Alert level    : {self.alert_level}",
        ]
        if self.alert_reasons:
            for r in self.alert_reasons:
                lines.append(f"    ↳ {r}")
        lines.append(f"{'─'*55}")
        return "\n".join(lines)


# ── Feature engineering (mirrors training prepare_dataframe) ─────────────────

def _engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Apply the same feature engineering used during training."""
    df = df.copy()
    df['date'] = pd.to_datetime(df['date'])
    df = df.sort_values('date').reset_index(drop=True)

    dow_map = {d: i for i, d in enumerate(
        ['Monday','Tuesday','Wednesday','Thursday','Friday','Saturday','Sunday']
    )}
    df['day_num'] = df['day_of_week'].map(dow_map).fillna(df['date'].dt.dayofweek)
    df['dow_sin'] = np.sin(2 * np.pi * df['day_num'] / 7.0)
    df['dow_cos'] = np.cos(2 * np.pi * df['day_num'] / 7.0)

    df['bmi']                   = df['weight_kg'] / ((df['height_cm'] / 100.0) ** 2)
    df['hrv_delta']             = df['hrv'] - df['hrv_baseline']
    df['rhr_delta']             = df['resting_heart_rate'] - df['rhr_baseline']
    df['sleep_balance']         = df['deep_sleep_hours'] + df['rem_sleep_hours'] - 0.1 * df['wake_ups']
    df['strain_recovery_ratio'] = df['day_strain'] / (df['recovery_score'] + 1.0)

    for src, dst in [
        ('sleep_efficiency', 'sleep_eff_7d'),
        ('hrv_delta',        'hrv_delta_7d'),
        ('rhr_delta',        'rhr_delta_7d'),
        ('day_strain',       'strain_7d'),
        ('recovery_score',   'recovery_7d'),
    ]:
        df[dst] = df[src].rolling(7, min_periods=1).mean()

    for col in STATIC_CATEGORICAL + ['activity_type', 'workout_time_of_day']:
        dummies = pd.get_dummies(df[col].fillna('Unknown'), prefix=col, dtype=float)
        df = pd.concat([df, dummies], axis=1)

    numeric_cols = [c for c in df.select_dtypes(include=[np.number]).columns]
    df[numeric_cols] = df[numeric_cols].ffill().bfill()
    df[numeric_cols] = df[numeric_cols].fillna(0.0)

    return df


def _align_columns(df: pd.DataFrame, expected_cols: list,
                   fill_value: float = 0.0) -> pd.DataFrame:
    """Ensure df has exactly expected_cols in the right order, filling missing with fill_value."""
    for col in expected_cols:
        if col not in df.columns:
            df[col] = fill_value
    return df[expected_cols]


# ── Main predictor class ──────────────────────────────────────────────────────

class WhoopPredictor:
    """
    Loads trained artifacts once and serves predictions for any patient window.

    Parameters
    ----------
    artifacts_dir : str | Path
        Directory produced by train_whoop_proactive.py (contains .pt, .joblib,
        metadata.json, training_config.json).
    device : str, optional
        'cpu' or 'cuda'. Defaults to CPU for inference portability.
    per_patient_thresholds : dict, optional
        Per-patient anomaly threshold overrides: {'P-042': 0.72, ...}.
        Useful after per-patient fine-tuning or clinical calibration.
    """

    def __init__(self,
                 artifacts_dir: str | Path,
                 device: str = 'cpu',
                 per_patient_thresholds: Optional[dict] = None):
        self.artifacts_dir = Path(artifacts_dir)
        self.device        = torch.device(device)
        self._per_patient_thresholds = per_patient_thresholds or {}

        self._load_artifacts()
        print(f"[WhoopPredictor] Ready — artifacts loaded from {self.artifacts_dir.resolve()}")
        print(f"  seq_len={self.seq_len}  horizon={self.horizon}  "
              f"anomaly_threshold={self.anomaly_threshold:.4f}")

    # ── Artifact loading ──────────────────────────────────────────────────

    def _load_artifacts(self):
        ad = self.artifacts_dir

        # Metadata & config
        with open(ad / 'metadata.json') as f:
            meta = json.load(f)
        with open(ad / 'training_config.json') as f:
            cfg = json.load(f)

        self.time_feature_cols   = meta['time_feature_cols']
        self.static_feature_cols = meta['static_feature_cols']
        self.anomaly_threshold   = meta['anomaly_threshold']
        self.seq_len             = cfg.get('seq_len', 7)
        self.horizon             = cfg.get('forecast_horizon', 5)
        reg_hidden               = cfg.get('reg_hidden', 96)
        cls_hidden               = cfg.get('cls_hidden', 64)
        reg_head_hidden          = cfg.get('reg_head_hidden', 128)
        cls_head_hidden          = cfg.get('cls_head_hidden', 64)
        latent_size              = cfg.get('latent_size', 48)
        dropout                  = cfg.get('dropout', 0.2)
        n_time                   = len(self.time_feature_cols)
        n_static                 = len(self.static_feature_cols)

        # Scalers
        self.time_scaler   = joblib.load(ad / 'time_scaler.joblib')
        self.static_scaler = joblib.load(ad / 'static_scaler.joblib')

        # Autoencoder
        self.ae_model = SequenceAutoencoder(n_time, reg_hidden, latent_size, dropout)
        self.ae_model.load_state_dict(
            torch.load(ad / 'lstm_autoencoder.pt', map_location=self.device)
        )
        self.ae_model.to(self.device).eval()

        # Forecast model
        self.fc_model = ForecastNet(
            seq_features=n_time, static_features=n_static,
            reg_hidden=reg_hidden, cls_hidden=cls_hidden,
            reg_head_hidden=reg_head_hidden, cls_head_hidden=cls_head_hidden,
            horizon=self.horizon, dropout=dropout,
        )
        self.fc_model.load_state_dict(
            torch.load(ad / 'forecast_model.pt', map_location=self.device)
        )
        self.fc_model.to(self.device).eval()

    # ── Input validation ──────────────────────────────────────────────────

    def _validate_window(self, window_df: pd.DataFrame, patient_id: str):
        missing_cols = [c for c in REQUIRED_WINDOW_COLUMNS if c not in window_df.columns]
        if missing_cols:
            raise ValueError(
                f"[{patient_id}] Missing columns in window_df: {missing_cols}"
            )
        if len(window_df) < self.seq_len:
            raise ValueError(
                f"[{patient_id}] window_df has {len(window_df)} rows but "
                f"seq_len={self.seq_len} required. Provide at least {self.seq_len} days."
            )

    # ── Feature preparation ───────────────────────────────────────────────

    def _prepare_window(self, window_df: pd.DataFrame):
        """Engineer features, scale, and return (x_seq, x_static, current_score)."""
        df = _engineer_features(window_df.copy())

        # Use the last seq_len rows
        df = df.tail(self.seq_len).reset_index(drop=True)

        # Current recovery (last day of the window)
        current_score = float(df['recovery_score'].iloc[-1])

        # Time sequence — align to training columns
        time_df   = _align_columns(df, self.time_feature_cols)
        time_arr  = self.time_scaler.transform(time_df.values.astype(np.float32))

        # Static features — use last row only
        static_numeric_df   = _align_columns(df, [c for c in STATIC_NUMERIC
                                                   if c in self.static_feature_cols],
                                              fill_value=0.0)
        # Only scale the STATIC_NUMERIC subset; one-hot static cols are already 0/1
        static_all_df = _align_columns(df, self.static_feature_cols)
        # Apply scaler only to numeric portion, reconstruct full static row
        static_num_cols = [c for c in STATIC_NUMERIC if c in self.static_feature_cols]
        static_num_arr  = self.static_scaler.transform(
            df[static_num_cols].tail(1).values.astype(np.float32)
        )
        static_row = static_all_df.iloc[-1].values.copy().astype(np.float32)
        for i, col in enumerate(static_num_cols):
            col_idx = self.static_feature_cols.index(col)
            static_row[col_idx] = static_num_arr[0, i]

        return (
            torch.tensor(time_arr[np.newaxis], dtype=torch.float32, device=self.device),
            torch.tensor(static_row[np.newaxis], dtype=torch.float32, device=self.device),
            current_score,
        )

    # ── Core inference ────────────────────────────────────────────────────

    def predict(self,
                patient_id: str,
                window_df:  pd.DataFrame,
                custom_red_threshold:    Optional[float] = None,
                custom_anomaly_threshold: Optional[float] = None,
                ) -> PredictionResult:
        """
        Run inference for a single patient.

        Parameters
        ----------
        patient_id : str
            Identifier used in the output and logs.
        window_df : pd.DataFrame
            At least `seq_len` rows of daily wearable data for this patient.
            Must include all REQUIRED_WINDOW_COLUMNS.
        custom_red_threshold : float, optional
            Per-patient Red zone override (e.g. 60 for high-risk patients).
        custom_anomaly_threshold : float, optional
            Per-patient anomaly threshold override.

        Returns
        -------
        PredictionResult dataclass with all fields populated.
        """
        self._validate_window(window_df, patient_id)

        x_seq, x_static, current_score = self._prepare_window(window_df)
        as_of_date = str(pd.to_datetime(window_df['date']).max().date())

        red_thresh      = custom_red_threshold    or RED_THRESHOLD
        anomaly_thresh  = (custom_anomaly_threshold
                           or self._per_patient_thresholds.get(patient_id)
                           or self.anomaly_threshold)

        with torch.no_grad():
            # ── Forecaster ───────────────────────────────────────────────
            pred_delta_t, pred_cls_t = self.fc_model(x_seq, x_static)
            pred_delta  = pred_delta_t.cpu().numpy()[0]           # (horizon,) normalised
            deltas_pts  = pred_delta * RECOVERY_SCALE             # recovery-score points
            abs_scores  = [float(np.clip(current_score + d, 0, 100)) for d in deltas_pts]

            cls_logits  = pred_cls_t.cpu().numpy()[0]
            cls_probs   = _softmax(cls_logits)
            pred_zone_i = int(np.argmax(cls_probs))

            # ── Autoencoder anomaly ───────────────────────────────────────
            recon        = self.ae_model(x_seq)
            ae_error     = float(torch.mean((recon - x_seq) ** 2).item())
            anomaly_flag = ae_error > anomaly_thresh

        # ── Zone of current score ─────────────────────────────────────────
        def zone_name(score):
            if score <= red_thresh:    return "Red"
            if score <= YELLOW_THRESHOLD: return "Yellow"
            return "Green"

        current_zone = zone_name(current_score)

        # ── Trend label: based on mean delta across horizon ───────────────
        mean_delta = float(np.mean(deltas_pts))
        if   mean_delta >  3.0:  trend = "improving"
        elif mean_delta < -3.0:  trend = "declining"
        else:                    trend = "stable"

        # ── Alert level ───────────────────────────────────────────────────
        is_red   = (pred_zone_i == 0)
        alert_lv = ALERT_LEVELS[(anomaly_flag, is_red)]

        reasons = []
        if is_red:
            reasons.append(
                f"Predicted zone is Red (confidence {cls_probs[0]:.1%}) — "
                f"recovery forecast below {red_thresh}"
            )
        if anomaly_flag:
            reasons.append(
                f"Anomaly detected (score {ae_error:.4f} > threshold {anomaly_thresh:.4f}) — "
                f"physiological pattern deviates from patient baseline"
            )
        if trend == "declining" and not is_red:
            reasons.append(
                f"Recovery trend is declining (Δ={mean_delta:+.1f} pts over 5 days) — "
                f"monitor closely"
            )

        return PredictionResult(
            patient_id           = patient_id,
            as_of_date           = as_of_date,
            inference_utc        = datetime.now(timezone.utc).isoformat(),
            current_recovery     = round(current_score, 1),
            current_zone         = current_zone,
            predicted_zone       = ZONE_NAMES[pred_zone_i],
            predicted_zone_index = pred_zone_i,
            zone_confidence      = round(float(cls_probs[pred_zone_i]), 4),
            zone_probabilities   = {
                "Red":    round(float(cls_probs[0]), 4),
                "Yellow": round(float(cls_probs[1]), 4),
                "Green":  round(float(cls_probs[2]), 4),
            },
            recovery_trend       = trend,
            delta_day_1          = round(float(deltas_pts[0]), 2),
            delta_day_2          = round(float(deltas_pts[1]), 2),
            delta_day_3          = round(float(deltas_pts[2]), 2),
            delta_day_4          = round(float(deltas_pts[3]), 2),
            delta_day_5          = round(float(deltas_pts[4]), 2),
            predicted_absolute   = [round(s, 1) for s in abs_scores],
            anomaly_flag         = anomaly_flag,
            anomaly_score        = round(ae_error, 6),
            anomaly_threshold    = round(anomaly_thresh, 6),
            alert_level          = alert_lv,
            alert_reasons        = reasons,
        )

    # ── Batch inference ───────────────────────────────────────────────────

    def predict_batch(self,
                      patient_windows: dict[str, pd.DataFrame],
                      **kwargs) -> dict[str, PredictionResult]:
        """
        Run predict() for multiple patients.

        Parameters
        ----------
        patient_windows : {patient_id: window_df}

        Returns
        -------
        {patient_id: PredictionResult}  (failed patients logged, not raised)
        """
        results = {}
        for pid, df in patient_windows.items():
            try:
                results[pid] = self.predict(pid, df, **kwargs)
            except Exception as e:
                print(f"[WhoopPredictor] ⚠ {pid} failed: {e}")
        return results

    # ── Utility ───────────────────────────────────────────────────────────

    def update_patient_threshold(self, patient_id: str, threshold: float):
        """Calibrate anomaly threshold for a specific patient post-deployment."""
        self._per_patient_thresholds[patient_id] = threshold
        print(f"[WhoopPredictor] Updated anomaly threshold for {patient_id}: {threshold:.4f}")

    def summary_table(self, results: dict[str, PredictionResult]) -> pd.DataFrame:
        """Convert a batch of PredictionResults to a summary DataFrame."""
        rows = []
        for pid, r in results.items():
            rows.append({
                'patient_id':        pid,
                'as_of_date':        r.as_of_date,
                'current_recovery':  r.current_recovery,
                'current_zone':      r.current_zone,
                'predicted_zone':    r.predicted_zone,
                'zone_confidence':   r.zone_confidence,
                'recovery_trend':    r.recovery_trend,
                'delta_day_1':       r.delta_day_1,
                'delta_day_5':       r.delta_day_5,
                'anomaly_flag':      r.anomaly_flag,
                'anomaly_score':     r.anomaly_score,
                'alert_level':       r.alert_level,
            })
        return pd.DataFrame(rows).sort_values(
            'alert_level',
            key=lambda s: s.map({'HIGH': 0, 'MEDIUM': 1, 'LOW': 2})
        ).reset_index(drop=True)


# ── Helpers ───────────────────────────────────────────────────────────────────

def _softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - np.max(x))
    return e / e.sum()


def _make_synthetic_window(n_days: int = 7) -> pd.DataFrame:
    """
    Generate a minimal synthetic patient window for smoke-testing.
    Replace with real IoT data in production.
    """
    rng   = np.random.default_rng(42)
    dates = pd.date_range(end=pd.Timestamp.today().normalize(), periods=n_days, freq='D')
    dow   = ['Monday','Tuesday','Wednesday','Thursday','Friday','Saturday','Sunday']

    return pd.DataFrame({
        'date':                  dates.strftime('%Y-%m-%d'),
        'day_of_week':           [dow[d.dayofweek] for d in dates],
        'age':                   [34]            * n_days,
        'gender':                ['Male']        * n_days,
        'weight_kg':             [78.5]          * n_days,
        'height_cm':             [178.0]         * n_days,
        'fitness_level':         ['Intermediate']* n_days,
        'primary_sport':         ['Running']     * n_days,
        'recovery_score':        rng.integers(35, 65, n_days).astype(float),
        'day_strain':            rng.uniform(8, 16, n_days),
        'sleep_hours':           rng.uniform(5.5, 8.0, n_days),
        'sleep_efficiency':      rng.uniform(70, 92, n_days),
        'sleep_performance':     rng.uniform(60, 90, n_days),
        'light_sleep_hours':     rng.uniform(2.0, 3.5, n_days),
        'rem_sleep_hours':       rng.uniform(1.0, 2.0, n_days),
        'deep_sleep_hours':      rng.uniform(0.5, 1.5, n_days),
        'wake_ups':              rng.integers(1, 5, n_days).astype(float),
        'time_to_fall_asleep_min': rng.uniform(5, 30, n_days),
        'hrv':                   rng.uniform(30, 80, n_days),
        'resting_heart_rate':    rng.uniform(52, 72, n_days),
        'hrv_baseline':          [55.0]          * n_days,
        'rhr_baseline':          [60.0]          * n_days,
        'respiratory_rate':      rng.uniform(13, 18, n_days),
        'skin_temp_deviation':   rng.uniform(-0.5, 0.5, n_days),
        'calories_burned':       rng.uniform(1800, 3200, n_days),
        'workout_completed':     rng.integers(0, 2, n_days).astype(float),
        'activity_type':         rng.choice(['Running','Walking','Rest Day'], n_days),
        'activity_duration_min': rng.uniform(0, 60, n_days),
        'activity_strain':       rng.uniform(0, 12, n_days),
        'avg_heart_rate':        rng.uniform(90, 155, n_days),
        'max_heart_rate':        rng.uniform(140, 185, n_days),
        'activity_calories':     rng.uniform(0, 600, n_days),
        'hr_zone_1_min':         rng.uniform(0, 20, n_days),
        'hr_zone_2_min':         rng.uniform(0, 20, n_days),
        'hr_zone_3_min':         rng.uniform(0, 15, n_days),
        'hr_zone_4_min':         rng.uniform(0, 10, n_days),
        'hr_zone_5_min':         rng.uniform(0,  5, n_days),
        'workout_time_of_day':   rng.choice(['Morning','Afternoon','Evening','N/A'], n_days),
    })


# ── CLI entry point ───────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description='WHOOP RPM — inference module')
    parser.add_argument('--artifacts-dir', default='outputs',
                        help='Directory with trained model artifacts')
    parser.add_argument('--patient-csv',   default=None,
                        help='CSV file with patient window (≥seq_len rows). '
                             'If omitted, a synthetic window is used for smoke-testing.')
    parser.add_argument('--patient-id',    default='DEMO-PATIENT',
                        help='Patient identifier')
    parser.add_argument('--output-json',   default=None,
                        help='Optional path to save prediction JSON')
    parser.add_argument('--red-threshold', type=float, default=None,
                        help='Per-patient Red zone threshold override')
    parser.add_argument('--anomaly-threshold', type=float, default=None,
                        help='Per-patient anomaly threshold override')
    args = parser.parse_args()

    predictor = WhoopPredictor(artifacts_dir=args.artifacts_dir)

    if args.patient_csv:
        window_df = pd.read_csv(args.patient_csv)
        print(f"Loaded {len(window_df)} rows from {args.patient_csv}")
    else:
        window_df = _make_synthetic_window(n_days=predictor.seq_len)
        print("No --patient-csv provided — using synthetic window for smoke-test.")

    result = predictor.predict(
        patient_id              = args.patient_id,
        window_df               = window_df,
        custom_red_threshold    = args.red_threshold,
        custom_anomaly_threshold= args.anomaly_threshold,
    )

    print(result.summary())

    if args.output_json:
        out_path = Path(args.output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, 'w') as f:
            json.dump(result.to_dict(), f, indent=2)
        print(f"Prediction saved to {out_path}")
    else:
        print("\nFull JSON output:")
        print(json.dumps(result.to_dict(), indent=2))


if __name__ == '__main__':
    main()
