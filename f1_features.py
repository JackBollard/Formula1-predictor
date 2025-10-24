# -*- coding: utf-8 -*-
"""
Created on Mon Sep 22 20:52:38 2025

@author: Jack
"""
# f1_features.py
import warnings
warnings.filterwarnings("ignore")

import os
from typing import List, Tuple
import pandas as pd
import numpy as np

import fastf1
from fastf1.core import Session

# ------------- FastF1 setup -------------
CACHE_DIR = os.environ.get("F1_CACHE_DIR", "data_cache")
fastf1.Cache.enable_cache(CACHE_DIR)  # creates/uses local cache


def load_quali_race(season: int, round_: int) -> Tuple[pd.DataFrame, pd.DataFrame, dict]:
    """
    Returns:
      quali: columns -> Driver, Abbreviation, TeamName, Position, Q1, Q2, Q3, BestTime, 
                       gap_to_pole_s, pos_int, season, round, circuit, is_sprint_weekend
      results: columns -> Driver, Abbreviation, TeamName, FinishPosition (int), Winner (bool)
      meta: {season, round, circuit}
    """
    # Qualifying session (always "Q"; FastF1 handles sprint weekend naming internally)
    qs: Session = fastf1.get_session(season, round_, 'Q')
    qs.load()
    rs: Session = fastf1.get_session(season, round_, 'R')
    rs.load()

    # --- Qualifying table ---
    q = qs.results.copy()  # DataFrame
    # Normalize names/columns you’ll rely on:
    q = q.rename(columns={
        'DriverNumber': 'Number',
        'DriverId': 'DriverId',
        'Abbreviation': 'Abbreviation',
        'TeamName': 'TeamName',
        'Position': 'Position'
    })
    # Ensure position numeric
    q['pos_int'] = pd.to_numeric(q['Position'], errors='coerce')
    # Best quali time: prefer Q3->Q2->Q1
    def best_time(row):
        for col in ['Q3', 'Q2', 'Q1']:
            if pd.notna(row.get(col)):
                return row[col]
        return pd.NaT

    q['BestTime'] = q.apply(best_time, axis=1)
    # Convert to seconds
    def time_to_s(t):
        if pd.isna(t):
            return np.nan
        # FastF1 times are pandas Timedelta
        try:
            return t.total_seconds()
        except Exception:
            return np.nan

    q['best_s'] = q['BestTime'].apply(time_to_s)
    pole = np.nanmin(q['best_s'].values)
    q['gap_to_pole_s'] = q['best_s'] - pole

    # Session metadata
    circuit = qs.event['EventName']
    is_sprint_weekend = any(s['SessionName'].lower().startswith('sprint') for _, s in qs.event.sessions.items())

    q['season'] = season
    q['round'] = round_
    q['circuit'] = circuit
    q['is_sprint_weekend'] = int(is_sprint_weekend)

    quali = q[['DriverId', 'Abbreviation', 'TeamName', 'pos_int',
               'Q1', 'Q2', 'Q3', 'best_s', 'gap_to_pole_s',
               'season', 'round', 'circuit', 'is_sprint_weekend']].reset_index(drop=True)

    # --- Race results ---
    r = rs.results.copy()
    r = r.rename(columns={
        'DriverId': 'DriverId',
        'Abbreviation': 'Abbreviation',
        'TeamName': 'TeamName',
        'Position': 'FinishPosition'
    })
    r['FinishPosition'] = pd.to_numeric(r['FinishPosition'], errors='coerce')
    r['Winner'] = (r['FinishPosition'] == 1).astype(int)
    results = r[['DriverId', 'Abbreviation', 'TeamName', 'FinishPosition', 'Winner']].reset_index(drop=True)

    meta = {'season': season, 'round': round_, 'circuit': circuit}
    return quali, results, meta


def build_dataset(seasons: List[int]) -> pd.DataFrame:
    """
    Builds per-driver, per-race rows with target Winner (0/1).
    Drops races without proper quali or results.
    """
    rows = []
    for season in seasons:
        # FastF1 event schedule can give number of rounds
        schedule = fastf1.get_event_schedule(season, include_testing=False)
        for _, ev in schedule.iterrows():
            rnd = int(ev['RoundNumber'])
            try:
                quali, results, meta = load_quali_race(season, rnd)
                if quali.empty or results.empty:
                    continue
                df = pd.merge(quali, results, on=['DriverId', 'Abbreviation', 'TeamName'], how='inner')
                # Basic engineered features
                df['season_int'] = season
                df['round_int'] = rnd
                df['drivers_in_race'] = len(df)
                # One-hot later: team, circuit
                # Fill NA gaps
                df['gap_to_pole_s'] = df['gap_to_pole_s'].fillna(df['gap_to_pole_s'].max())
                df['pos_int'] = df['pos_int'].fillna(df['pos_int'].max())
                # keep only starters with a quali row
                df['race_id'] = f"{season}_{rnd}"
                rows.append(df)
            except Exception:
                # Some legacy races may be missing full timing/quali; skip silently
                continue

    data = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    # filter sanity
    data = data[~data['pos_int'].isna()]
    # Restrict to realistic grids
    data = data[(data['pos_int'] >= 1) & (data['pos_int'] <= 30)]
    return data


def make_features_targets(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series, pd.Series]:
    """
    Returns X, y, groups(race_id) for grouped CV.
    """
    base = df.copy()
    # Categorical encodings (lightweight, sklearn OneHot can handle)
    cat_cols = ['TeamName', 'circuit', 'Abbreviation']  # (Abbreviation helps capture driver effect)
    num_cols = [
        'pos_int', 'best_s', 'gap_to_pole_s',
        'is_sprint_weekend', 'season_int', 'round_int', 'drivers_in_race'
    ]
    X = base[cat_cols + num_cols]
    y = base['Winner'].astype(int)
    groups = base['race_id']

    return X, y, groups

