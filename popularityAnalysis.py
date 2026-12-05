"""Step 3 - Goal 2: popularity vs. audio features. Writes no files.

Questions
  1. Which audio features correlate with popularity (danceability in particular)?
  2. Can audio features predict popularity (regression) or whether a track is a "hit"
     (top 25 % of popularity, classification)?
  3. How much does genre add on top of the audio features?

Unit: one row per UNIQUE track. Split: all tracks of one artist stay on the same side.
run() RETURNS the results; the figures are drawn in figures.ipynb.
Running the file prints the main tables:  python popularityAnalysis.py   (QUICK=1 for a fast test)
"""
import os
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.inspection import permutation_importance
from sklearn.metrics import r2_score, mean_absolute_error, roc_auc_score
from common import group_split, BASE_FEATURES, ALL_FEATURES, SEED
from dataCleaning import load_clean


def run(quick=False):
    d = load_clean().drop_duplicates("track_id").reset_index(drop=True)  # first listed genre kept
    if quick:
        d = d.sample(20000, random_state=SEED).reset_index(drop=True)
    print("unique tracks:", len(d), "| share with popularity 0:", round((d.popularity == 0).mean(), 3))

    # 1. correlations with popularity
    corr = pd.DataFrame({
        "pearson": [d["popularity"].corr(d[f]) for f in ALL_FEATURES],
        "spearman": [d["popularity"].corr(d[f], method="spearman") for f in ALL_FEATURES],
    }, index=ALL_FEATURES).sort_values("spearman")
    print(corr.round(3))

    # 2. prediction (test artists are unseen in training)
    tr_i, te_i = group_split(d, d["first_artist"])
    tr, te = d.iloc[tr_i], d.iloc[te_i]
    sets = {
        "Audio, 8 features": d[BASE_FEATURES],
        "Audio, 14 features": d[ALL_FEATURES],
        "Audio + genre family": pd.concat([d[ALL_FEATURES], pd.get_dummies(d["family"]).astype(int)], axis=1),
        "Audio + exact genre": pd.concat([d[ALL_FEATURES], pd.get_dummies(d["track_genre"]).astype(int)], axis=1),
    }
    thr = tr["popularity"].quantile(0.75)        # "hit" threshold from training data only
    print("hit threshold (75th percentile of training popularity):", thr)

    rows = []
    p0 = DummyRegressor().fit(tr[ALL_FEATURES], tr["popularity"]).predict(te[ALL_FEATURES])
    rows.append({"features": "Baseline (training mean)", "R2": r2_score(te["popularity"], p0),
                 "MAE": mean_absolute_error(te["popularity"], p0), "AUC_hit": 0.5})
    ridge = make_pipeline(StandardScaler(), Ridge(1.0)).fit(tr[ALL_FEATURES], tr["popularity"])
    pr = ridge.predict(te[ALL_FEATURES])
    rows.append({"features": "Ridge (linear), audio 14", "R2": r2_score(te["popularity"], pr),
                 "MAE": mean_absolute_error(te["popularity"], pr), "AUC_hit": np.nan})
    models = {}
    for name, X in sets.items():
        reg = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.06, random_state=SEED)
        reg.fit(X.iloc[tr_i], tr["popularity"])
        p = reg.predict(X.iloc[te_i])
        clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.06, random_state=SEED)
        clf.fit(X.iloc[tr_i], (tr["popularity"] >= thr).astype(int))
        auc = roc_auc_score((te["popularity"] >= thr).astype(int), clf.predict_proba(X.iloc[te_i])[:, 1])
        rows.append({"features": f"Gradient boosting, {name}", "R2": r2_score(te["popularity"], p),
                     "MAE": mean_absolute_error(te["popularity"], p), "AUC_hit": auc})
        models[name] = (reg, X)
    results = pd.DataFrame(rows)
    print(results.round(3).to_string(index=False))

    # 3. permutation importance of the audio-only model
    reg, X = models["Audio, 14 features"]
    sub = np.random.RandomState(SEED).choice(len(te), min(5000, len(te)), replace=False)
    pi = permutation_importance(reg, X.iloc[te_i].iloc[sub], te["popularity"].iloc[sub],
                                n_repeats=5, random_state=SEED, scoring="r2")
    importance = pd.Series(pi.importances_mean, index=X.columns).sort_values()

    return {"tracks": d, "corr": corr, "results": results, "importance": importance}


if __name__ == "__main__":
    run(quick=os.environ.get("QUICK") == "1")