"""Goal 2b - what is danceability related to? (tempo, energy, liveness and others)

Question: how well can danceability be predicted from tempo, energy and liveness,
and is the relationship linear? We compare a linear model with gradient boosting
(non-linear). This shows association, not causation - and Spotify computes
danceability partly from tempo and rhythm, so a link with tempo is partly by design.

Unit: one row per unique track. Split: test artists are unseen in training.
Outputs: results/danceability_*.csv, figures/fig12-fig14.
Environment variable: QUICK=1 for a fast test on 20 000 rows.
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.inspection import permutation_importance
from sklearn.metrics import r2_score, mean_absolute_error
from common import load_clean, group_split, style, savefig, RES, SEED

QUICK = os.environ.get("QUICK") == "1"
style()

TARGET = "danceability"
THREE = ["tempo", "energy", "liveness"] # the features we were asked about
MORE = THREE + ["valence", "loudness", "speechiness", "acousticness", "instrumentalness"]

d = load_clean().drop_duplicates("track_id").reset_index(drop=True)
if QUICK:
    d = d.sample(20000, random_state=SEED).reset_index(drop=True)
tr_i, te_i = group_split(d, d["first_artist"])  # artists in test are unseen
tr, te = d.iloc[tr_i], d.iloc[te_i]
print(f"unique tracks: {len(d)}, train {len(tr)}, test {len(te)}")

# 1. correlations
corr = d[MORE + [TARGET]].corr(method="spearman")[TARGET].drop(TARGET).sort_values()
corr.to_csv(RES / "danceability_correlations.csv", header=["spearman"])
print("\nSpearman correlation with danceability:\n", corr.round(3))


# 2. models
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
res = pd.DataFrame([base] + rows)
res.to_csv(RES / "danceability_results.csv", index=False)
print("\n", res.round(3).to_string(index=False))

# standardised linear coefficients: effect of +1 standard deviation of the feature
lin, _ = models[("tempo + energy + liveness", "linear")]
coef = pd.Series(lin[-1].coef_, index=THREE)
coef.to_csv(RES / "danceability_linear_coefficients.csv", header=["coef_per_1_SD"])
print("\nLinear coefficients (change in danceability per +1 SD):\n", coef.round(4))

# R2 linear vs boosting
piv = res[res["model"] != "baseline"].pivot(index="features", columns="model", values="R2")
piv = piv.loc[["tempo", "energy", "liveness", "tempo + energy + liveness", "8 audio features"]]
x = np.arange(len(piv)); w = 0.38
plt.figure(figsize=(9, 5.5))
plt.bar(x - w / 2, piv["linear"], w, label="Linear model")
plt.bar(x + w / 2, piv["boosting"], w, label="Gradient boosting (non-linear)")
plt.xticks(x, [f.replace(" + ", "\n+ ").replace("8 audio", "8 audio\n") for f in piv.index], fontsize=10)
plt.ylabel("R$^2$ on test artists"); plt.title("How well do features predict danceability?")
plt.legend(frameon=False)
savefig("fig12_danceability_models")

# 3. shape of the relationships
fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), sharey=True)
for ax, feat, edges in zip(axes, THREE, [np.arange(50, 211, 10), np.linspace(0, 1, 11), np.linspace(0, 1, 11)]):
    b = pd.cut(d[feat], edges)
    g = d.groupby(b, observed=True)[TARGET].agg(["mean", "std", "count"])
    g = g[g["count"] >= 30]                                    # skip tiny bins
    ax.errorbar([iv.mid for iv in g.index], g["mean"], yerr=g["std"] / np.sqrt(g["count"]),
                marker="o", capsize=3)
    ax.set_xlabel(feat + (" (BPM)" if feat == "tempo" else ""))
axes[0].set_ylabel("Mean danceability")
fig.suptitle("Danceability against tempo, energy and liveness (binned means)")
savefig("fig13_danceability_relationships")

# 4. which features matter
gb, feats = models[("8 audio features", "boosting")]
sub = np.random.RandomState(SEED).choice(len(te), min(5000, len(te)), replace=False)
pi = permutation_importance(gb, te[feats].iloc[sub], te[TARGET].iloc[sub],
                            n_repeats=5, random_state=SEED, scoring="r2")
imp = pd.Series(pi.importances_mean, index=feats).sort_values()
imp.to_csv(RES / "danceability_permutation_importance.csv", header=["importance"])
plt.figure(figsize=(7, 5.5))
plt.barh(imp.index, imp.values)
plt.xlabel("Drop in R$^2$ when the feature is shuffled"); plt.ylabel("Audio feature")
plt.title("What is danceability most related to?")
savefig("fig14_danceability_importance")

# 5. per genre family
gb3, f3 = models[("tempo + energy + liveness", "boosting")]
te = te.assign(pred=gb3.predict(te[f3]))
fam = te.groupby("family").apply(lambda g: pd.Series({"n_tracks": len(g),
                                 "R2_boosting_3_features": r2_score(g[TARGET], g["pred"])}),
                                 include_groups=False).sort_values("R2_boosting_3_features")
fam.to_csv(RES / "danceability_by_family.csv")
print("\nR2 of the 3-feature boosting model inside each genre family:\n", fam.round(3))