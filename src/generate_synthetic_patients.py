"""
generate_synthetic_patients.py — Build diverse synthetic patient windows
========================================================================
Bootstraps each persona from a real user window in the training CSV, then
applies persona-specific perturbations (fever onset, overtraining drift,
recovery bounce-back, etc.). This keeps sequences in-distribution for the
autoencoder so the anomaly flag and alert level actually vary across
personas, instead of every window being flagged as OOD.

Run:
    python src/generate_synthetic_patients.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT    = Path(__file__).resolve().parent.parent
TRAIN_CSV    = REPO_ROOT / "dataset" / "whoop_fitness_dataset_100k.csv"
OUT_DIR      = REPO_ROOT / "dataset" / "synthetic"
N_DAYS       = 7    # == seq_len
START_DATE   = pd.Timestamp("2024-06-21")   # end date of window = START_DATE + N_DAYS - 1

DOW = ['Monday', 'Tuesday', 'Wednesday', 'Thursday',
       'Friday', 'Saturday', 'Sunday']

WINDOW_COLS = [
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


# ── Perturbation primitives ──────────────────────────────────────────────────

def _lin(n: int, start: float, end: float) -> np.ndarray:
    """Linear ramp from start→end over n steps, starting at 0 when start=0."""
    return np.linspace(start, end, n)


def _tail_ramp(n: int, start: float, end: float, tail_frac: float = 0.6) -> np.ndarray:
    """Zero for the early part, then ramps start→end over the tail."""
    out      = np.zeros(n)
    tail_len = max(2, int(round(n * tail_frac)))
    out[-tail_len:] = np.linspace(start, end, tail_len)
    return out


def _head_ramp(n: int, start: float, end: float, head_frac: float = 0.6) -> np.ndarray:
    """Ramps start→end over the head, then zero."""
    out      = np.zeros(n)
    head_len = max(2, int(round(n * head_frac)))
    out[:head_len] = np.linspace(start, end, head_len)
    return out


def _clip_df(df: pd.DataFrame) -> pd.DataFrame:
    clips = {
        'recovery_score':      (0, 100),
        'sleep_efficiency':    (0, 100),
        'sleep_performance':   (0, 100),
        'sleep_hours':         (0, 12),
        'light_sleep_hours':   (0, 8),
        'rem_sleep_hours':     (0, 4),
        'deep_sleep_hours':    (0, 3),
        'wake_ups':            (0, 15),
        'time_to_fall_asleep_min': (0, 90),
        'hrv':                 (10, 180),
        'resting_heart_rate':  (35, 120),
        'respiratory_rate':    (8, 28),
        'day_strain':          (0, 21),
        'activity_strain':     (0, 21),
        'skin_temp_deviation': (-3, 4),
    }
    for c, (lo, hi) in clips.items():
        if c in df.columns:
            df[c] = df[c].clip(lo, hi)
    return df


def _pick_user(full_df: pd.DataFrame,
               gender: str,
               fitness_level: str,
               primary_sport: str,
               age_range: tuple[int, int],
               seed: int) -> str:
    """Pick a real user matching the requested demographic."""
    age_lo, age_hi = age_range
    mask = (
        (full_df['gender']        == gender) &
        (full_df['fitness_level'] == fitness_level) &
        (full_df['primary_sport'] == primary_sport) &
        (full_df['age'].between(age_lo, age_hi))
    )
    users = full_df.loc[mask, 'user_id'].unique()
    if len(users) == 0:                          # relaxed fallback
        mask_relaxed = (
            (full_df['gender']        == gender) &
            (full_df['primary_sport'] == primary_sport) &
            (full_df['age'].between(age_lo, age_hi))
        )
        users = full_df.loc[mask_relaxed, 'user_id'].unique()
    if len(users) == 0:                          # final fallback: age only
        users = full_df.loc[full_df['age'].between(age_lo, age_hi), 'user_id'].unique()

    rng = np.random.default_rng(seed)
    return str(rng.choice(users))


def _sample_window(full_df: pd.DataFrame, user_id: str,
                   n_days: int, seed: int) -> pd.DataFrame:
    """Take a contiguous n_days window from a real user's timeline."""
    user_df = full_df[full_df['user_id'] == user_id].sort_values('date').reset_index(drop=True)
    rng     = np.random.default_rng(seed)
    max_start = max(0, len(user_df) - n_days)
    start   = int(rng.integers(0, max_start + 1))
    return user_df.iloc[start:start + n_days].reset_index(drop=True)


def _apply_common(window: pd.DataFrame, profile: dict) -> pd.DataFrame:
    """Overlay persona identity onto a real window (keeping the physiology)."""
    df = window.copy().reset_index(drop=True)

    # Override dates to a fixed recent span (so timestamps look coherent)
    dates = pd.date_range(start=START_DATE, periods=len(df), freq='D')
    df['date']        = dates.strftime('%Y-%m-%d')
    df['day_of_week'] = [DOW[d.dayofweek] for d in dates]

    # Override demographic identity
    df['age']           = profile['age']
    df['gender']        = profile['gender']
    df['weight_kg']     = profile['weight_kg']
    df['height_cm']     = profile['height_cm']
    df['fitness_level'] = profile['fitness_level']
    df['primary_sport'] = profile['primary_sport']
    return df


# ── Persona-specific perturbations ───────────────────────────────────────────
#
# Each function takes the real-sourced window and nudges a few channels to
# land the forecast in a specific (zone, trend, anomaly) cell.

def perturb_young_elite(df: pd.DataFrame) -> pd.DataFrame:
    n = len(df)
    df['recovery_score']     = np.clip(df['recovery_score']     + _lin(n, 10, 18), 0, 100)
    df['hrv']                = np.clip(df['hrv']                + _lin(n,  5, 12),  10, 180)
    df['resting_heart_rate'] = np.clip(df['resting_heart_rate'] - _lin(n,  2,  4),  35, 120)
    df['sleep_efficiency']   = np.clip(df['sleep_efficiency']   + 5, 0, 100)
    return df


def perturb_overtrained(df: pd.DataFrame) -> pd.DataFrame:
    n = len(df)
    df['recovery_score']     = np.clip(df['recovery_score']     - _lin(n,  8, 28), 0, 100)
    df['hrv']                = np.clip(df['hrv']                - _lin(n,  4, 18), 10, 180)
    df['resting_heart_rate'] = np.clip(df['resting_heart_rate'] + _lin(n,  3, 14), 35, 120)
    df['day_strain']         = np.clip(df['day_strain']         + _lin(n,  2,  4),  0,  21)
    df['sleep_hours']        = np.clip(df['sleep_hours']        - _lin(n, 0.3, 1.2), 0, 12)
    return df


def perturb_senior_sedentary(df: pd.DataFrame) -> pd.DataFrame:
    # leave the real-sourced timeline mostly alone — the demographics drive
    # the prediction (older + beginner + walking)
    df['recovery_score']     = np.clip(df['recovery_score']     - 6, 0, 100)
    df['hrv']                = np.clip(df['hrv']                - 4, 10, 180)
    df['resting_heart_rate'] = np.clip(df['resting_heart_rate'] + 3, 35, 120)
    return df


def perturb_illness_onset(df: pd.DataFrame) -> pd.DataFrame:
    # Healthy for the first half, acute illness signature in the tail
    n = len(df)
    df['recovery_score']     = np.clip(df['recovery_score']     - _tail_ramp(n, 5,  35), 0, 100)
    df['hrv']                = np.clip(df['hrv']                - _tail_ramp(n, 3,  25), 10, 180)
    df['resting_heart_rate'] = np.clip(df['resting_heart_rate'] + _tail_ramp(n, 3,  18), 35, 120)
    df['respiratory_rate']   = np.clip(df['respiratory_rate']   + _tail_ramp(n, 1,   6),  8,  28)
    df['skin_temp_deviation']= np.clip(df['skin_temp_deviation']+ _tail_ramp(n, 0.3, 2.0), -3, 4)
    df['sleep_efficiency']   = np.clip(df['sleep_efficiency']   - _tail_ramp(n, 3,  18), 0, 100)
    return df


def perturb_recovering(df: pd.DataFrame) -> pd.DataFrame:
    # Low for the first half, rising toward the end
    n = len(df)
    df['recovery_score']     = np.clip(df['recovery_score']     + _tail_ramp(n, 5, 20),  0, 100)
    df['hrv']                = np.clip(df['hrv']                + _tail_ramp(n, 4, 14), 10, 180)
    df['resting_heart_rate'] = np.clip(df['resting_heart_rate'] - _tail_ramp(n, 2,  6), 35, 120)
    df['sleep_efficiency']   = np.clip(df['sleep_efficiency']   + _tail_ramp(n, 3, 10),  0, 100)
    return df


def perturb_yoga_stable(df: pd.DataFrame) -> pd.DataFrame:
    return df          # in-distribution, stable — demographics do the work


def perturb_stressed_pro(df: pd.DataFrame) -> pd.DataFrame:
    n = len(df)
    df['recovery_score']     = np.clip(df['recovery_score']     - _lin(n, 3, 18),  0, 100)
    df['hrv']                = np.clip(df['hrv']                - _lin(n, 2, 12), 10, 180)
    df['resting_heart_rate'] = np.clip(df['resting_heart_rate'] + _lin(n, 2,  9), 35, 120)
    df['sleep_hours']        = np.clip(df['sleep_hours']        - _lin(n, 0.3, 1.5), 0, 12)
    return df


def perturb_masters_swimmer(df: pd.DataFrame) -> pd.DataFrame:
    return df          # in-distribution, advanced 50s swimmer


# ── Personas ─────────────────────────────────────────────────────────────────

PERSONAS = [
    {
        'id': 'P-YOUNG-ELITE', 'seed': 11,
        'age': 24, 'gender': 'Male', 'weight_kg': 70.0, 'height_cm': 180.0,
        'fitness_level': 'Elite', 'primary_sport': 'Running',
        'source_filter': {
            'gender': 'Male', 'fitness_level': 'Elite',
            'primary_sport': 'Running', 'age_range': (22, 30),
        },
        'perturb': perturb_young_elite,
    },
    {
        'id': 'P-OVERTRAINED', 'seed': 22,
        'age': 35, 'gender': 'Male', 'weight_kg': 82.0, 'height_cm': 183.0,
        'fitness_level': 'Advanced', 'primary_sport': 'CrossFit',
        'source_filter': {
            'gender': 'Male', 'fitness_level': 'Advanced',
            'primary_sport': 'CrossFit', 'age_range': (30, 40),
        },
        'perturb': perturb_overtrained,
    },
    {
        'id': 'P-SENIOR-SEDENTARY', 'seed': 33,
        'age': 62, 'gender': 'Female', 'weight_kg': 78.0, 'height_cm': 162.0,
        'fitness_level': 'Beginner', 'primary_sport': 'Walking',
        'source_filter': {
            'gender': 'Female', 'fitness_level': 'Beginner',
            'primary_sport': 'Walking', 'age_range': (55, 64),
        },
        'perturb': perturb_senior_sedentary,
    },
    {
        'id': 'P-ILLNESS-ONSET', 'seed': 44,
        'age': 29, 'gender': 'Female', 'weight_kg': 60.0, 'height_cm': 168.0,
        'fitness_level': 'Intermediate', 'primary_sport': 'Yoga',
        'source_filter': {
            'gender': 'Female', 'fitness_level': 'Intermediate',
            'primary_sport': 'Yoga', 'age_range': (25, 35),
        },
        'perturb': perturb_illness_onset,
    },
    {
        'id': 'P-RECOVERING', 'seed': 55,
        'age': 42, 'gender': 'Male', 'weight_kg': 85.0, 'height_cm': 178.0,
        'fitness_level': 'Intermediate', 'primary_sport': 'Cycling',
        'source_filter': {
            'gender': 'Male', 'fitness_level': 'Intermediate',
            'primary_sport': 'Cycling', 'age_range': (38, 48),
        },
        'perturb': perturb_recovering,
    },
    {
        'id': 'P-YOGA-STABLE', 'seed': 66,
        'age': 26, 'gender': 'Female', 'weight_kg': 55.0, 'height_cm': 165.0,
        'fitness_level': 'Intermediate', 'primary_sport': 'Yoga',
        'source_filter': {
            'gender': 'Female', 'fitness_level': 'Intermediate',
            'primary_sport': 'Yoga', 'age_range': (22, 30),
        },
        'perturb': perturb_yoga_stable,
    },
    {
        'id': 'P-STRESSED-PRO', 'seed': 77,
        'age': 45, 'gender': 'Male', 'weight_kg': 92.0, 'height_cm': 180.0,
        'fitness_level': 'Beginner', 'primary_sport': 'Weight Training',
        'source_filter': {
            'gender': 'Male', 'fitness_level': 'Beginner',
            'primary_sport': 'Weight Training', 'age_range': (40, 50),
        },
        'perturb': perturb_stressed_pro,
    },
    {
        'id': 'P-MASTERS-SWIMMER', 'seed': 88,
        'age': 58, 'gender': 'Female', 'weight_kg': 68.0, 'height_cm': 170.0,
        'fitness_level': 'Advanced', 'primary_sport': 'Swimming',
        'source_filter': {
            'gender': 'Female', 'fitness_level': 'Advanced',
            'primary_sport': 'Swimming', 'age_range': (52, 64),
        },
        'perturb': perturb_masters_swimmer,
    },
]


# ── Driver ───────────────────────────────────────────────────────────────────

def main():
    print(f"Loading training data from {TRAIN_CSV.relative_to(REPO_ROOT)} …")
    full_df = pd.read_csv(TRAIN_CSV)
    print(f"  {len(full_df):,} rows, {full_df['user_id'].nunique()} users")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    index_rows = []

    for p in PERSONAS:
        src_user = _pick_user(full_df, seed=p['seed'], **p['source_filter'])
        window   = _sample_window(full_df, src_user, N_DAYS, seed=p['seed'] + 1)
        window   = _apply_common(window, p)
        window   = p['perturb'](window)
        window   = _clip_df(window)

        out_csv = OUT_DIR / f"{p['id']}.csv"
        window[WINDOW_COLS].to_csv(out_csv, index=False)

        index_rows.append({
            'patient_id':    p['id'],
            'age':           p['age'],
            'gender':        p['gender'],
            'fitness_level': p['fitness_level'],
            'primary_sport': p['primary_sport'],
            'source_user':   src_user,
            'days':          len(window),
            'file':          str(out_csv.relative_to(REPO_ROOT)),
        })
        print(f"✓ {p['id']:<22}  (source {src_user}) → {out_csv.relative_to(REPO_ROOT)}")

    idx_path = OUT_DIR / "_index.csv"
    pd.DataFrame(index_rows).to_csv(idx_path, index=False)
    print(f"\nIndex: {idx_path.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
