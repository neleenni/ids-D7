"""Goal 2b - what is danceability related to? (tempo, energy, liveness and others). Writes no files.

How well can danceability be predicted from tempo, energy and liveness, and is the
relationship linear? We compare a linear model with gradient boosting (non-linear).
NOTE: this shows association, not causation - and Spotify computes danceability partly
from tempo and rhythm, so a link with tempo is partly by design.

Unit: one row per unique track. Split: test artists are unseen in training.
run() RETURNS the results; the figures are drawn in figures.ipynb.
Running the file prints the main tables:  python danceabilityAnalysis.py   (QUICK=1 for a fast test)
"""
import os
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.inspection import permutation_importance
from sklearn.metrics import r2_score, mean_absolute_error
from common import group_split, SEED
from dataCleaning import load_clean

TARGET = "danceability"
THREE = ["tempo", "energy", "liveness"]                      # the features we were asked about
MORE = THREE + ["valence", "loudness", "speechiness", "acousticness", "instrumentalness"]


def run(quick=False):
    d = load_clean().drop_duplicates("track_id").reset_index(drop=True)
    if quick:
        d = d.sample(20000, random_state=SEED).reset_index(drop=True)
    tr_i, te_i = group_split(d, d["first_artist"])           # artists in test are unseen
    tr, te = d.iloc[tr_i], d.iloc[te_i]
    print(f"unique tracks: {len(d)}, train {len(tr)}, test {len(te)}")

    corr = d[MORE + [TARGET]].corr(method="spearman")[TARGET].drop(TARGET).sort_values()
    print("\nSpearman correlation with danceability:\n", corr.round(3))

    def fit_eval(name, feats, kind):
        if kind == "baseline":
            model = DummyRegressor()
        elif kind == "linear":
            model = make_pipeline(StandardScaler(), LinearRegression())
        else:
            model = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.06, random_state=SEED)
        model.fit(tr[feats], tr[TARGET])
        pred = model.predict(te[feats])
        return {"features": name, "model": kind, "R2": r2_score(te[TARGET], pred),
                "MAE": mean_absolute_error(te[TARGET], pred)}, model

    rows, models = [], {}
    for name, feats in [("tempo", ["tempo"]), ("energy", ["energy"]), ("liveness", ["liveness"]),
                        ("tempo + energy + liveness", THREE), ("8 audio features", MORE)]:
        for kind in ("linear", "boosting"):
            r, m = fit_eval(name, feats, kind)
            rows.append(r); models[(name, kind)] = (m, feats)
    base, _ = fit_eval("(none)", THREE, "baseline")
    results = pd.DataFrame([base] + rows)
    print("\n", results.round(3).to_string(index=False))

    # standardised linear coefficients: change in danceability per +1 SD of the feature
    lin, _ = models[("tempo + energy + liveness", "linear")]
    coef = pd.Series(lin[-1].coef_, index=THREE)
    print("\nLinear coefficients (change in danceability per +1 SD):\n", coef.round(4))

    gb, feats = models[("8 audio features", "boosting")]     # which features matter
    sub = np.random.RandomState(SEED).choice(len(te), min(5000, len(te)), replace=False)
    pi = permutation_importance(gb, te[feats].iloc[sub], te[TARGET].iloc[sub],
                                n_repeats=5, random_state=SEED, scoring="r2")
    importance = pd.Series(pi.importances_mean, index=feats).sort_values()

    gb3, f3 = models[("tempo + energy + liveness", "boosting")]   # per genre family
    te = te.assign(pred=gb3.predict(te[f3]))
    by_family = te.groupby("family").apply(
        lambda g: pd.Series({"n_tracks": len(g), "R2_boosting_3_features": r2_score(g[TARGET], g["pred"])}),
        include_groups=False).sort_values("R2_boosting_3_features")
    print("\nR2 of the 3-feature boosting model inside each genre family:\n", by_family.round(3))

    return {"tracks": d, "corr": corr, "results": results, "coef": coef,
            "importance": importance, "by_family": by_family}


if __name__ == "__main__":
    run(quick=os.environ.get("QUICK") == "1")