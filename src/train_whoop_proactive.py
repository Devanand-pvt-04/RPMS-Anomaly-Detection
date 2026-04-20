import argparse
import json
import math
import random
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, Optional

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (mean_absolute_error, mean_squared_error,
                              r2_score, classification_report, confusion_matrix)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import Dataset, DataLoader


REQUIRED_COLUMNS = [
    'user_id','date','day_of_week','age','gender','weight_kg','height_cm','fitness_level','primary_sport',
    'recovery_score','day_strain','sleep_hours','sleep_efficiency','sleep_performance','light_sleep_hours',
    'rem_sleep_hours','deep_sleep_hours','wake_ups','time_to_fall_asleep_min','hrv','resting_heart_rate',
    'hrv_baseline','rhr_baseline','respiratory_rate','skin_temp_deviation','calories_burned','workout_completed',
    'activity_type','activity_duration_min','activity_strain','avg_heart_rate','max_heart_rate','activity_calories',
    'hr_zone_1_min','hr_zone_2_min','hr_zone_3_min','hr_zone_4_min','hr_zone_5_min','workout_time_of_day'
]

BASE_TIME_FEATURES = [
    'recovery_score','day_strain','sleep_hours','sleep_efficiency','sleep_performance','light_sleep_hours',
    'rem_sleep_hours','deep_sleep_hours','wake_ups','time_to_fall_asleep_min','hrv','resting_heart_rate',
    'respiratory_rate','skin_temp_deviation','calories_burned','workout_completed','activity_duration_min',
    'activity_strain','avg_heart_rate','max_heart_rate','activity_calories','hr_zone_1_min','hr_zone_2_min',
    'hr_zone_3_min','hr_zone_4_min','hr_zone_5_min','hrv_delta','rhr_delta','sleep_balance',
    'strain_recovery_ratio','sleep_eff_7d','hrv_delta_7d','rhr_delta_7d','strain_7d','recovery_7d',
    'dow_sin','dow_cos'
]

STATIC_NUMERIC     = ['age', 'weight_kg', 'height_cm', 'bmi']
STATIC_CATEGORICAL = ['gender', 'fitness_level', 'primary_sport']

RED_THRESHOLD    = 50
YELLOW_THRESHOLD = 67
MAX_CLASS_WEIGHT = 5.0
RECOVERY_SCALE   = 100.0

# FIX 1: stride=3 reduces adjacent-sequence overlap (was stride=1).
# With stride=1 and seq_len=7, consecutive sequences share 6/7 timesteps,
# creating ~300 near-identical sequences per user that the model memorises
# instead of generalising. Stride=3 cuts overlap to 4/7 and reduces total
# sequences from ~94k to ~32k — a much healthier training set.
DEFAULT_STRIDE = 3


@dataclass
class Config:
    data_path: str
    output_dir: str      = 'outputs'
    seq_len: int         = 7       # FIX 3: 14→7 (captures weekly rhythm, halves overlap)
    forecast_horizon: int = 5
    stride: int          = DEFAULT_STRIDE   # FIX 1
    batch_size: int      = 128
    reg_hidden: int      = 96
    cls_hidden: int      = 64
    latent_size: int     = 48
    reg_head_hidden: int = 128
    cls_head_hidden: int = 64
    dropout: float       = 0.2
    ae_epochs: int       = 40
    forecast_epochs: int = 60
    lr: float            = 1e-3
    weight_decay: float  = 1e-5
    anomaly_quantile: float = 0.95
    random_state: int    = 42
    device: str          = 'cuda' if torch.cuda.is_available() else 'cpu'
    train_normal_only: bool = True


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def zone_from_score(score: float) -> int:
    if score <= RED_THRESHOLD:    return 0
    if score <= YELLOW_THRESHOLD: return 1
    return 2


def validate_columns(df: pd.DataFrame):
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")


def prepare_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    validate_columns(df)
    df = df.copy()
    df['date'] = pd.to_datetime(df['date'])
    df = df.sort_values(['user_id', 'date']).reset_index(drop=True)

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
        df[dst] = df.groupby('user_id')[src].transform(
            lambda s: s.rolling(7, min_periods=1).mean()
        )

    for col in STATIC_CATEGORICAL + ['activity_type', 'workout_time_of_day']:
        dummies = pd.get_dummies(df[col].fillna('Unknown'), prefix=col, dtype=float)
        df = pd.concat([df, dummies], axis=1)

    numeric_cols = [c for c in df.select_dtypes(include=[np.number]).columns if c != 'date']
    df[numeric_cols] = df.groupby('user_id')[numeric_cols].transform(lambda s: s.ffill().bfill())
    df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].median(numeric_only=True))

    df['recovery_score_raw'] = df['recovery_score'].copy()
    return df


class WhoopSequenceDataset(Dataset):
    def __init__(self, X_seq, X_static, y_delta, y_zone, y_current):
        self.X_seq     = torch.tensor(X_seq,      dtype=torch.float32)
        self.X_static  = torch.tensor(X_static,   dtype=torch.float32)
        self.y_delta   = torch.tensor(y_delta,    dtype=torch.float32)
        self.y_zone    = torch.tensor(y_zone,     dtype=torch.long)
        self.y_current = torch.tensor(y_current,  dtype=torch.float32)

    def __len__(self): return len(self.X_seq)

    def __getitem__(self, idx):
        return (self.X_seq[idx], self.X_static[idx],
                self.y_delta[idx], self.y_zone[idx], self.y_current[idx])


class SequenceAutoencoder(nn.Module):
    def __init__(self, n_features, hidden_size, latent_size, dropout):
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
    """
    Dual-encoder: lstm_reg for regression, lstm_cls for classification.
    Regression head predicts normalised DELTA (future - current) / 100.
    At inference: absolute_score = current_score + delta * 100.
    """
    def __init__(self, seq_features, static_features,
                 reg_hidden, cls_hidden,
                 reg_head_hidden, cls_head_hidden,
                 horizon, dropout):
        super().__init__()
        self.lstm_reg    = nn.LSTM(seq_features, reg_hidden,
                                   batch_first=True, num_layers=2, dropout=dropout)
        self.lstm_cls    = nn.LSTM(seq_features, cls_hidden,
                                   batch_first=True, num_layers=2, dropout=dropout)
        self.static_proj = nn.Sequential(
            nn.Linear(static_features, reg_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.reg_head = nn.Sequential(
            nn.Linear(reg_hidden * 2, reg_head_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(reg_head_hidden, reg_head_hidden // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(reg_head_hidden // 2, horizon),
        )
        self.cls_head = nn.Sequential(
            nn.Linear(cls_hidden + reg_hidden, cls_head_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(cls_head_hidden, 3),
        )

    def forward(self, x_seq, x_static):
        _, (h_reg, _) = self.lstm_reg(x_seq)
        _, (h_cls, _) = self.lstm_cls(x_seq)
        static_repr   = self.static_proj(x_static)
        reg_out = self.reg_head(torch.cat([h_reg[-1], static_repr], dim=1))
        cls_out = self.cls_head(torch.cat([h_cls[-1], static_repr], dim=1))
        return reg_out, cls_out


class EarlyStopping:
    def __init__(self, patience=10):
        self.patience   = patience
        self.best       = math.inf
        self.counter    = 0
        self.best_state = None

    def step(self, val_loss, model) -> bool:
        if val_loss < self.best:
            self.best       = val_loss
            self.counter    = 0
            self.best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            return False
        self.counter += 1
        return self.counter >= self.patience

    def restore(self, model):
        if self.best_state is not None:
            model.load_state_dict(self.best_state)


def build_sequences(df: pd.DataFrame, cfg: Config) -> Dict:
    time_feature_cols = BASE_TIME_FEATURES + [
        c for c in df.columns
        if c.startswith('activity_type_') or c.startswith('workout_time_of_day_')
    ]
    static_feature_cols = STATIC_NUMERIC + [
        c for c in df.columns
        if c.startswith('gender_') or c.startswith('fitness_level_') or c.startswith('primary_sport_')
    ]

    time_scaler   = StandardScaler()
    static_scaler = StandardScaler()
    df[time_feature_cols] = time_scaler.fit_transform(df[time_feature_cols])
    df[STATIC_NUMERIC]    = static_scaler.fit_transform(df[STATIC_NUMERIC])

    X_seq, X_static      = [], []
    y_delta, y_zone      = [], []
    y_current_score      = []
    y_absolute           = []        # stored for export only (not used in training)
    user_ids, end_dates  = [], []

    for user_id, g in df.groupby('user_id', sort=False):
        g = g.sort_values('date').reset_index(drop=True)
        if len(g) < cfg.seq_len + cfg.forecast_horizon:
            continue

        seq_values    = g[time_feature_cols].values.astype(np.float32)
        static_values = g[static_feature_cols].values.astype(np.float32)
        raw_recovery  = g['recovery_score_raw'].values.astype(np.float32)
        dates         = g['date'].values

        # FIX 1 + FIX 3: stride=3, seq_len=7
        for start in range(0, len(g) - cfg.seq_len - cfg.forecast_horizon + 1, cfg.stride):
            end        = start + cfg.seq_len
            future_end = end + cfg.forecast_horizon

            current_raw = float(raw_recovery[end - 1])
            raw_target  = raw_recovery[end:future_end]
            mean_future = float(np.mean(raw_target))

            X_seq.append(seq_values[start:end])
            X_static.append(static_values[end - 1])

            # FIX 2: predict DELTA (future - current), normalised by /100.
            # Absolute recovery is dominated by user baseline (static signal).
            # Delta forces the model to learn temporal dynamics:
            #   "given your history, will you recover better or worse than today?"
            # At inference: predicted_absolute = current + (delta * 100)
            y_delta.append((raw_target - current_raw) / RECOVERY_SCALE)

            # Zone label still from absolute mean future score
            y_zone.append(zone_from_score(mean_future))

            y_current_score.append(current_raw)
            y_absolute.append(raw_target)
            user_ids.append(user_id)
            end_dates.append(str(pd.Timestamp(dates[end - 1]).date()))

    y_zone_arr = np.array(y_zone, dtype=np.int64)

    present_classes  = np.unique(y_zone_arr)
    class_weights_np = compute_class_weight('balanced', classes=present_classes, y=y_zone_arr)
    full_weights     = np.ones(3, dtype=np.float32)
    for cls, w in zip(present_classes, class_weights_np):
        full_weights[cls] = float(w)
    full_weights  = np.clip(full_weights, 1.0, MAX_CLASS_WEIGHT)
    class_weights = torch.tensor(full_weights, dtype=torch.float32)

    return {
        'X_seq':               np.array(X_seq,           dtype=np.float32),
        'X_static':            np.array(X_static,        dtype=np.float32),
        'y_delta':             np.array(y_delta,         dtype=np.float32),
        'y_zone':              y_zone_arr,
        'y_current_score':     np.array(y_current_score, dtype=np.float32),
        'y_absolute':          np.array(y_absolute,      dtype=np.float32),
        'user_ids':            np.array(user_ids),
        'end_dates':           np.array(end_dates),
        'time_feature_cols':   time_feature_cols,
        'static_feature_cols': static_feature_cols,
        'time_scaler':         time_scaler,
        'static_scaler':       static_scaler,
        'class_weights':       class_weights,
    }


def split_by_user(payload, test_size=0.15, val_size=0.15, random_state=42):
    users = np.unique(payload['user_ids'])
    train_users, test_users = train_test_split(users, test_size=test_size, random_state=random_state)
    train_users, val_users  = train_test_split(
        train_users, test_size=val_size / (1 - test_size), random_state=random_state
    )
    return (np.isin(payload['user_ids'], train_users),
            np.isin(payload['user_ids'], val_users),
            np.isin(payload['user_ids'], test_users))


def make_loader(mask, payload, batch_size, shuffle=False):
    ds = WhoopSequenceDataset(
        payload['X_seq'][mask],
        payload['X_static'][mask],
        payload['y_delta'][mask],
        payload['y_zone'][mask],
        payload['y_current_score'][mask],
    )
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)


def train_autoencoder(model, train_loader, val_loader, cfg: Config):
    model.to(cfg.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    criterion = nn.SmoothL1Loss()
    stopper   = EarlyStopping(patience=7)
    history   = []

    for epoch in range(1, cfg.ae_epochs + 1):
        model.train()
        train_losses = []
        for x_seq, _, _, _, _ in train_loader:
            x_seq = x_seq.to(cfg.device)
            optimizer.zero_grad()
            loss = criterion(model(x_seq), x_seq)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_losses.append(loss.item())

        model.eval()
        val_losses = []
        with torch.no_grad():
            for x_seq, _, _, _, _ in val_loader:
                x_seq = x_seq.to(cfg.device)
                val_losses.append(criterion(model(x_seq), x_seq).item())

        entry = {'epoch': epoch,
                 'train_loss': float(np.mean(train_losses)),
                 'val_loss':   float(np.mean(val_losses))}
        history.append(entry)
        print(f"[AE] Epoch {epoch:03d} | train {entry['train_loss']:.4f} | val {entry['val_loss']:.4f}")
        if stopper.step(entry['val_loss'], model):
            print(f"[AE] Early stop at epoch {epoch}")
            break

    stopper.restore(model)
    return model, history


def reconstruction_errors(model, loader, device):
    model.eval()
    errors = []
    with torch.no_grad():
        for x_seq, _, _, _, _ in loader:
            x_seq = x_seq.to(device)
            recon = model(x_seq)
            err   = torch.mean((recon - x_seq) ** 2, dim=(1, 2))
            errors.extend(err.cpu().numpy().tolist())
    return np.array(errors, dtype=np.float32)


def train_forecaster(model, train_loader, val_loader, cfg: Config,
                     class_weights: Optional[torch.Tensor] = None):
    model.to(cfg.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    reg_loss  = nn.MSELoss()
    cls_loss  = nn.CrossEntropyLoss(
        weight=class_weights.to(cfg.device) if class_weights is not None else None,
        label_smoothing=0.1,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=4, min_lr=1e-6
    )
    stopper = EarlyStopping(patience=10)
    history = []

    for epoch in range(1, cfg.forecast_epochs + 1):
        model.train()
        train_losses, reg_vals, cls_vals = [], [], []
        for x_seq, x_static, y_d, y_cls, _ in train_loader:
            x_seq, x_static = x_seq.to(cfg.device), x_static.to(cfg.device)
            y_d,   y_cls    = y_d.to(cfg.device),   y_cls.to(cfg.device)

            optimizer.zero_grad()
            pred_delta, pred_cls = model(x_seq, x_static)
            r = reg_loss(pred_delta, y_d)
            c = cls_loss(pred_cls, y_cls)
            loss = r + 0.3 * c
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_losses.append(loss.item())
            reg_vals.append(r.item())
            cls_vals.append(c.item())

        model.eval()
        val_losses = []
        with torch.no_grad():
            for x_seq, x_static, y_d, y_cls, _ in val_loader:
                x_seq, x_static = x_seq.to(cfg.device), x_static.to(cfg.device)
                y_d,   y_cls    = y_d.to(cfg.device),   y_cls.to(cfg.device)
                pred_delta, pred_cls = model(x_seq, x_static)
                val_losses.append(
                    (reg_loss(pred_delta, y_d) + 0.3 * cls_loss(pred_cls, y_cls)).item()
                )

        val_mean   = float(np.mean(val_losses))
        scheduler.step(val_mean)
        lr_now = optimizer.param_groups[0]['lr']

        entry = {
            'epoch': epoch,
            'train_loss': float(np.mean(train_losses)),
            'val_loss':   val_mean,
            'reg_loss':   float(np.mean(reg_vals)),
            'cls_loss':   float(np.mean(cls_vals)),
            'lr':         lr_now,
        }
        history.append(entry)
        print(f"[FC] Epoch {epoch:03d} | train {entry['train_loss']:.4f} "
              f"(reg {entry['reg_loss']:.4f} cls {entry['cls_loss']:.4f}) | "
              f"val {entry['val_loss']:.4f} | lr {lr_now:.2e}")
        if stopper.step(val_mean, model):
            print(f"[FC] Early stop at epoch {epoch}")
            break

    stopper.restore(model)
    return model, history


def evaluate_forecaster(model, loader, cfg: Config):
    """
    Converts predicted deltas back to absolute scores for MAE/RMSE/R².
    pred_absolute[i,k] = current_score[i] + pred_delta[i,k] * RECOVERY_SCALE
    """
    model.eval()
    y_true_abs, y_pred_abs = [], []
    y_true_cls, y_pred_cls = [], []

    with torch.no_grad():
        for x_seq, x_static, y_d, y_cls, y_curr in loader:
            x_seq, x_static = x_seq.to(cfg.device), x_static.to(cfg.device)
            pred_delta, pred_cls = model(x_seq, x_static)

            curr    = y_curr.numpy()[:, np.newaxis]             # (B,1)
            pred_np = pred_delta.cpu().numpy() * RECOVERY_SCALE # (B,H) — denormalised delta
            true_np = y_d.numpy()              * RECOVERY_SCALE # (B,H)

            y_pred_abs.append(curr + pred_np)   # absolute predicted recovery
            y_true_abs.append(curr + true_np)   # absolute true recovery

            y_true_cls.append(y_cls.numpy())
            y_pred_cls.append(torch.argmax(pred_cls, dim=1).cpu().numpy())

    y_pred_abs = np.vstack(y_pred_abs)
    y_true_abs = np.vstack(y_true_abs)
    y_true_cls = np.concatenate(y_true_cls)
    y_pred_cls = np.concatenate(y_pred_cls)

    per_day_mae = {
        f'mae_day_{k+1}': float(mean_absolute_error(y_true_abs[:, k], y_pred_abs[:, k]))
        for k in range(y_true_abs.shape[1])
    }

    return {
        'mae':         float(mean_absolute_error(y_true_abs.flatten(), y_pred_abs.flatten())),
        'rmse':        float(np.sqrt(mean_squared_error(y_true_abs.flatten(), y_pred_abs.flatten()))),
        'r2':          float(r2_score(y_true_abs.flatten(), y_pred_abs.flatten())),
        'per_day_mae': per_day_mae,
        'classification_report': classification_report(
            y_true_cls, y_pred_cls,
            labels=[0, 1, 2], target_names=['Red', 'Yellow', 'Green'],
            output_dict=True, zero_division=0,
        ),
        'confusion_matrix': confusion_matrix(y_true_cls, y_pred_cls, labels=[0, 1, 2]).tolist(),
    }


def export_predictions(forecast_model, ae_model, loader, mask, payload,
                       threshold, cfg: Config, out_dir: Path):
    rows       = []
    idxs       = np.where(mask)[0]
    cursor     = 0
    zone_names = {0: 'Red', 1: 'Yellow', 2: 'Green'}

    forecast_model.eval()
    ae_model.eval()

    with torch.no_grad():
        for x_seq, x_static, y_d, y_cls, y_curr in loader:
            bs           = x_seq.shape[0]
            x_seq_d      = x_seq.to(cfg.device)
            x_static_d   = x_static.to(cfg.device)

            pred_delta, pred_cls = forecast_model(x_seq_d, x_static_d)
            recon = ae_model(x_seq_d)
            err   = torch.mean((recon - x_seq_d) ** 2, dim=(1, 2)).cpu().numpy()

            curr          = y_curr.numpy()[:, np.newaxis]
            pred_abs_pts  = curr + pred_delta.cpu().numpy() * RECOVERY_SCALE
            true_abs_pts  = curr + y_d.numpy()              * RECOVERY_SCALE
            pred_zone     = torch.argmax(pred_cls, dim=1).cpu().numpy()
            y_cls_np      = y_cls.numpy()

            for j, global_idx in enumerate(idxs[cursor:cursor + bs]):
                row = {
                    'user_id':               payload['user_ids'][global_idx],
                    'sequence_end_date':      payload['end_dates'][global_idx],
                    'current_recovery_score': float(y_curr[j].item()),
                    'true_zone':              zone_names[int(y_cls_np[j])],
                    'pred_zone':              zone_names[int(pred_zone[j])],
                    'anomaly_score':          float(err[j]),
                    'anomaly_flag':           int(err[j] > threshold),
                }
                for k in range(pred_abs_pts.shape[1]):
                    row[f'true_recovery_day_{k+1}'] = float(true_abs_pts[j][k])
                    row[f'pred_recovery_day_{k+1}'] = float(pred_abs_pts[j][k])
                rows.append(row)
            cursor += bs

    pd.DataFrame(rows).to_csv(out_dir / 'test_predictions.csv', index=False)


def feature_importance_proxy(model, payload, mask, cfg: Config, out_dir: Path):
    sample_idx = np.where(mask)[0][:512]
    if len(sample_idx) == 0:
        return

    x_seq = torch.tensor(
        payload['X_seq'][sample_idx], dtype=torch.float32,
        device=cfg.device, requires_grad=True
    )
    x_static = torch.tensor(
        payload['X_static'][sample_idx], dtype=torch.float32, device=cfg.device
    )
    pred_delta, _ = model(x_seq, x_static)
    pred_delta.mean().backward()

    grads      = x_seq.grad.detach().cpu().numpy()
    importance = np.mean(np.abs(grads), axis=(0, 1))

    pd.DataFrame({'feature': payload['time_feature_cols'], 'importance': importance}) \
      .sort_values('importance', ascending=False) \
      .to_csv(out_dir / 'feature_importance_proxy.csv', index=False)


def save_artifacts(cfg, payload, ae_model, forecast_model, metrics,
                   ae_history, f_history, threshold):
    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    torch.save(ae_model.state_dict(),       out_dir / 'lstm_autoencoder.pt')
    torch.save(forecast_model.state_dict(), out_dir / 'forecast_model.pt')
    joblib.dump(payload['time_scaler'],      out_dir / 'time_scaler.joblib')
    joblib.dump(payload['static_scaler'],    out_dir / 'static_scaler.joblib')
    torch.save(payload['class_weights'],     out_dir / 'class_weights.pt')

    with open(out_dir / 'training_config.json', 'w') as f:
        json.dump(asdict(cfg), f, indent=2)
    with open(out_dir / 'metrics.json', 'w') as f:
        json.dump(metrics, f, indent=2)
    with open(out_dir / 'metadata.json', 'w') as f:
        json.dump({
            'time_feature_cols':   payload['time_feature_cols'],
            'static_feature_cols': payload['static_feature_cols'],
            'anomaly_threshold':   threshold,
            'red_threshold':       RED_THRESHOLD,
            'yellow_threshold':    YELLOW_THRESHOLD,
            'max_class_weight':    MAX_CLASS_WEIGHT,
            'recovery_scale':      RECOVERY_SCALE,
            'architecture':        'dual_encoder_delta',
            'stride':              cfg.stride,
            'seq_len':             cfg.seq_len,
            'regression_target':   'delta_normalised',
        }, f, indent=2)

    pd.DataFrame(ae_history).to_csv(out_dir / 'ae_training_history.csv',       index=False)
    pd.DataFrame(f_history).to_csv(out_dir  / 'forecast_training_history.csv', index=False)


def main():
    parser = argparse.ArgumentParser(description='WHOOP RPM — dual-encoder delta forecaster')
    parser.add_argument('--data-path',        required=True)
    parser.add_argument('--output-dir',        default='outputs')
    parser.add_argument('--seq-len',           type=int,   default=7)
    parser.add_argument('--forecast-horizon',  type=int,   default=5)
    parser.add_argument('--stride',            type=int,   default=DEFAULT_STRIDE)
    parser.add_argument('--batch-size',        type=int,   default=128)
    parser.add_argument('--reg-hidden',        type=int,   default=96)
    parser.add_argument('--cls-hidden',        type=int,   default=64)
    parser.add_argument('--latent-size',       type=int,   default=48)
    parser.add_argument('--reg-head-hidden',   type=int,   default=128)
    parser.add_argument('--cls-head-hidden',   type=int,   default=64)
    parser.add_argument('--dropout',           type=float, default=0.2)
    parser.add_argument('--ae-epochs',         type=int,   default=40)
    parser.add_argument('--forecast-epochs',   type=int,   default=60)
    parser.add_argument('--lr',                type=float, default=1e-3)
    parser.add_argument('--weight-decay',      type=float, default=1e-5)
    parser.add_argument('--anomaly-quantile',  type=float, default=0.95)
    args = parser.parse_args()

    cfg = Config(**vars(args))
    set_seed(cfg.random_state)

    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Loading and preparing data...")
    df      = pd.read_csv(cfg.data_path)
    df      = prepare_dataframe(df)
    payload = build_sequences(df, cfg)

    unique, counts = np.unique(payload['y_zone'], return_counts=True)
    zone_labels = {0: f'Red (≤{RED_THRESHOLD})',
                   1: f'Yellow ({RED_THRESHOLD+1}–{YELLOW_THRESHOLD})',
                   2: f'Green (>{YELLOW_THRESHOLD})'}
    zone_dist = {zone_labels[int(k)]: int(v) for k, v in zip(unique, counts)}
    total     = sum(zone_dist.values())
    zone_pct  = {k: f"{v} ({100*v/total:.1f}%)" for k, v in zone_dist.items()}

    print(f"Built {len(payload['X_seq']):,} sequences | stride={cfg.stride} seq_len={cfg.seq_len}")
    print(f"Zone distribution: {zone_pct}")
    print(f"Class weights (capped at {MAX_CLASS_WEIGHT}) → "
          f"Red: {payload['class_weights'][0]:.3f} | "
          f"Yellow: {payload['class_weights'][1]:.3f} | "
          f"Green: {payload['class_weights'][2]:.3f}")
    print(f"Architecture : dual-encoder-delta  "
          f"(reg_hidden={cfg.reg_hidden}, cls_hidden={cfg.cls_hidden})")
    print(f"Regression   : MSELoss on normalised delta (future−current)/100")

    train_mask, val_mask, test_mask = split_by_user(payload, random_state=cfg.random_state)

    train_ae_mask = train_mask & (payload['y_current_score'] > RED_THRESHOLD)
    val_ae_mask   = val_mask   & (payload['y_current_score'] > RED_THRESHOLD)
    if not cfg.train_normal_only or train_ae_mask.sum() < cfg.batch_size * 2:
        print("Warning: too few normal samples — using full train set for autoencoder.")
        train_ae_mask = train_mask.copy()
        val_ae_mask   = val_mask.copy()

    train_loader_ae = make_loader(train_ae_mask, payload, cfg.batch_size, shuffle=True)
    val_loader_ae   = make_loader(val_ae_mask,   payload, cfg.batch_size)
    train_loader_f  = make_loader(train_mask,    payload, cfg.batch_size, shuffle=True)
    val_loader_f    = make_loader(val_mask,      payload, cfg.batch_size)
    test_loader     = make_loader(test_mask,     payload, cfg.batch_size)

    n_time   = payload['X_seq'].shape[2]
    n_static = payload['X_static'].shape[1]

    ae_model = SequenceAutoencoder(n_time, cfg.reg_hidden, cfg.latent_size, cfg.dropout)
    fc_model = ForecastNet(
        seq_features=n_time, static_features=n_static,
        reg_hidden=cfg.reg_hidden, cls_hidden=cfg.cls_hidden,
        reg_head_hidden=cfg.reg_head_hidden, cls_head_hidden=cfg.cls_head_hidden,
        horizon=cfg.forecast_horizon, dropout=cfg.dropout,
    )

    print(f"\n=== Training Autoencoder ({train_ae_mask.sum():,} normal sequences) ===")
    ae_model, ae_history = train_autoencoder(ae_model, train_loader_ae, val_loader_ae, cfg)

    train_errors = reconstruction_errors(ae_model, train_loader_ae, cfg.device)
    threshold    = float(np.quantile(train_errors, cfg.anomaly_quantile))
    print(f"Anomaly threshold (q{cfg.anomaly_quantile:.0%}): {threshold:.4f}")

    print("\n=== Training Forecaster (dual-encoder-delta) ===")
    fc_model, f_history = train_forecaster(
        fc_model, train_loader_f, val_loader_f, cfg,
        class_weights=payload['class_weights'],
    )

    print("\n=== Evaluating on Test Set ===")
    forecast_metrics = evaluate_forecaster(fc_model, test_loader, cfg)

    test_errors     = reconstruction_errors(ae_model, test_loader, cfg.device)
    anomaly_metrics = {
        'train_threshold':   threshold,
        'test_anomaly_rate': float(np.mean(test_errors > threshold)),
        'test_error_mean':   float(np.mean(test_errors)),
        'test_error_p95':    float(np.quantile(test_errors, 0.95)),
    }

    metrics = {
        'forecast': forecast_metrics,
        'anomaly':  anomaly_metrics,
        'data': {
            'n_sequences':      int(len(payload['X_seq'])),
            'n_train':          int(train_mask.sum()),
            'n_val':            int(val_mask.sum()),
            'n_test':           int(test_mask.sum()),
            'zone_distribution': zone_dist,
            'red_threshold':    RED_THRESHOLD,
            'yellow_threshold': YELLOW_THRESHOLD,
            'max_class_weight': MAX_CLASS_WEIGHT,
            'recovery_scale':   RECOVERY_SCALE,
            'architecture':     'dual_encoder_delta',
            'stride':           cfg.stride,
            'seq_len':          cfg.seq_len,
            'time_features':    len(payload['time_feature_cols']),
            'static_features':  len(payload['static_feature_cols']),
            'device':           cfg.device,
        }
    }

    save_artifacts(cfg, payload, ae_model, fc_model, metrics, ae_history, f_history, threshold)
    export_predictions(fc_model, ae_model, test_loader, test_mask, payload, threshold, cfg, out_dir)
    feature_importance_proxy(fc_model, payload, test_mask, cfg, out_dir)

    print("\n=== Final Metrics ===")
    print(json.dumps(metrics, indent=2))

    print("\n── Per-day forecast MAE (recovery score points, absolute scale) ──")
    for k, v in forecast_metrics['per_day_mae'].items():
        print(f"  {k}: {v:.2f}")

    print(f"\nAll artifacts saved to: {out_dir.resolve()}")


if __name__ == '__main__':
    main()
