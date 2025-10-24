# -*- coding: utf-8 -*-
"""
Created on Mon Sep 22 21:00:32 2025

@author: Jack
"""

# f1_train.py
import argparse
import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import log_loss
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GroupKFold
from sklearn.ensemble import HistGradientBoostingClassifier

from f1_features import build_dataset, make_features_targets

def racewise_metrics(y_true, proba, races, labels):
    """
    Compute Top-1 accuracy, Top-3 hit, LogLoss aggregated per-race.
    """
    df = pd.DataFrame({'y': y_true, 'race': races})
    # Collect per-race slices
    top1_hits = []
    top3_hits = []
    ll_list = []
    for race_id in df['race'].unique():
        idx = (df['race'] == race_id).values
        y_r = y_true[idx]
        p_r = proba[idx]
        # normalize within race to sum=1 over drivers
        p_r = p_r / (p_r.sum() + 1e-12)

        # Top-k
        pred_order = np.argsort(-p_r)
        top1_hits.append(int(y_r[pred_order[0]] == 1))
        top3_hits.append(int(np.any(y_r[pred_order[:3]] == 1)))

        # LogLoss: binary but one positive per race; compute -log(p_winner)
        winner_p = p_r[y_r == 1].max() if np.any(y_r == 1) else 1e-12
        ll_list.append(-np.log(max(winner_p, 1e-12)))

    return {
        'races': len(ll_list),
        'top1_acc': float(np.mean(top1_hits)),
        'top3_hit': float(np.mean(top3_hits)),
        'avg_logloss': float(np.mean(ll_list))
    }

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--min_season", type=int, default=2014)
    ap.add_argument("--max_season", type=int, default=2024)
    ap.add_argument("--model_out", type=str, default="winner_model.joblib")
    args = ap.parse_args()

    seasons = list(range(args.min_season, args.max_season + 1))
    df = build_dataset(seasons)
    if df.empty:
        raise SystemExit("No data built; check seasons or API availability.")

    X, y, groups = make_features_targets(df)

    cat_cols = ['TeamName', 'circuit', 'Abbreviation']
    num_cols = ['pos_int', 'best_s', 'gap_to_pole_s', 'is_sprint_weekend', 'season_int', 'round_int', 'drivers_in_race']

    pre = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=True), cat_cols),
            ("num", "passthrough", num_cols)
        ]
    )

    # Strong baseline: tree ensemble handling non-linearities
    clf = HistGradientBoostingClassifier(
        max_depth=6, learning_rate=0.06, l2_regularization=0.0,
        max_iter=600, early_stopping=True, random_state=42
    )

    pipe = Pipeline(steps=[("pre", pre), ("clf", clf)])

    # Grouped CV by race_id
    gkf = GroupKFold(n_splits=5)
    all_probs = np.zeros(len(y))
    for tr_idx, va_idx in gkf.split(X, y, groups=groups):
        Xtr = X.iloc[tr_idx]; ytr = y.iloc[tr_idx]
        Xva = X.iloc[va_idx]; yva = y.iloc[va_idx]

        pipe.fit(Xtr, ytr)
        # Prob of class 1:
        pva = pipe.predict_proba(Xva)[:, 1]
        all_probs[va_idx] = pva

    metrics = racewise_metrics(y_true=y.values, proba=all_probs, races=groups.values, labels=None)
    print("CV metrics:", metrics)

    # Refit on all data and save
    pipe.fit(X, y)
    joblib.dump({"model": pipe, "cat_cols": cat_cols, "num_cols": num_cols}, args.model_out)
    print(f"Saved model to {args.model_out}")

if __name__ == "__main__":
    main()
