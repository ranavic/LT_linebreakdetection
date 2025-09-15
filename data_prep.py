# data_prep.py
import pandas as pd
import numpy as np

def load_csv(path):
    df = pd.read_csv(path, parse_dates=['timestamp'])
    return df

def voltage_imbalance(df):
    # per-row imbalance = (max_phase - min_phase) / mean_phase
    v = df[['v_a','v_b','v_c']].astype(float)
    return (v.max(axis=1) - v.min(axis=1)) / (v.mean(axis=1) + 1e-9)

def total_current(df):
    return df[['i_a','i_b','i_c']].sum(axis=1)

def pct_drop(series, window=3):
    # percent drop relative to rolling mean of previous window
    prev = series.shift(1).rolling(window=window, min_periods=1).mean()
    return (prev - series) / (prev + 1e-9)

def compute_features(df):
    df = df.copy()
    df['v_imbalance'] = voltage_imbalance(df)
    df['i_total'] = total_current(df)
    df['i_pct_drop'] = pct_drop(df['i_total'], window=3)
    df['i_rolling_std'] = df['i_total'].rolling(window=5, min_periods=1).std()
    df['v_mean'] = df[['v_a','v_b','v_c']].mean(axis=1)
    # --- Bug Fix: Safely create 'last_gasp' feature ---
    # Use column check instead of df.get(), which is for single value lookups
    if 'last_gasp_flag' in df.columns:
        df['last_gasp'] = df['last_gasp_flag'].fillna(0).astype(int)
    else:
        df['last_gasp'] = 0
    # Derived label fallback using simple rule (if no label column)
    if 'label' not in df.columns:
        # heuristics from roadmap: current drop > 40% or imbalance > 5%
        df['label'] = np.where((df['i_pct_drop'] > 0.40) | (df['v_imbalance'] > 0.05) | (df['last_gasp']==1), 'fault', 'normal')
    return df
