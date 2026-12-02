"""Step 3 - Goal 2: popularity vs. audio features (CRISP-DM steps 4-5).

Questions
  1. Which audio features correlate with popularity (danceability in particular)?
  2. Can audio features predict popularity (regression) or whether a track is a "hit"
     (top 25 % of popularity, classification)?
  3. How much does genre add on top of the audio features?

Unit of analysis: one row per UNIQUE track (a track listed in several genres is counted once).
Split: all tracks of one artist stay on the same side (artists have a recognisable
popularity level, so a random split would flatter the model).

Environment variable: QUICK=1 for a fast test on 20 000 rows.
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.inspection import permutation_importance
from sklearn.metrics import r2_score, mean_absolute_error, roc_auc_score
from common import (load_clean, group_split, style, savefig, RES,
                    BASE_FEATURES, ALL_FEATURES, SEED)

QUICK = os.environ.get("QUICK") == "1"
style()

df = load_clean()
d = df.drop_duplicates("track_id").reset_index(drop=True)   # first listed genre is kept
if QUICK:
    d = d.sample(20000, random_state=SEED).reset_index(drop=True)
print("unique tracks:", len(d), "| share with popularity 0:", round((d.popularity == 0).mean(), 3))

# ------------------------------------------------------------ 1. correlations
corr = pd.DataFrame({
    "pearson": [d["popularity"].corr(d[f]) for f in ALL_FEATURES],
    "spearman": [d["popularity"].corr(d[f], method="spearman") for f in ALL_FEATURES],
}, index=ALL_FEATURES).sort_values("spearman")
corr.to_csv(RES / "popularity_correlations.csv")
print(corr.round(3))

plt.figure(figsize=(7, 5.5))
plt.barh(corr.index, corr["spearman"], color=["#c0504d" if v < 0 else "#4f81bd" for v in corr["spearman"]])
plt.axvline(0, color="black", lw=0.8)
plt.xlabel("Spearman correlation with popularity"); plt.ylabel("Audio feature")
plt.title("Individual audio features explain\nvery little of popularity")
savefig("fig7_popularity_correlations")

# popularity vs danceability (binned means with standard errors)
bins = pd.cut(d["danceability"], np.linspace(0, 1, 11))
g = d.groupby(bins, observed=True)["popularity"].agg(["mean", "std", "count"])
mid = [iv.mid for iv in g.index]
plt.figure(figsize=(7, 5))
plt.errorbar(mid, g["mean"], yerr=g["std"] / np.sqrt(g["count"]), marker="o", capsize=3)
plt.xlabel("Danceability"); plt.ylabel("Mean popularity (0-100)")
plt.title("Popularity peaks at medium-high danceability")
savefig("fig8_popularity_vs_danceability")

# popularity differs a lot between genre families
order = d.groupby("family")["popularity"].median().sort_values().index
plt.figure(figsize=(8, 5.5))
plt.boxplot([d.loc[d.family == f, "popularity"] for f in order], orientation="horizontal",
            showfliers=False)
plt.yticks(range(1, len(order) + 1), order)
plt.xlabel("Popularity (0-100)"); plt.ylabel("Genre family")
plt.title("Genre matters: popularity by genre family")
savefig("fig9_popularity_by_family")

# ------------------------------------------------------------ 2. prediction
tr_i, te_i = group_split(d, d["first_artist"])
tr, te = d.iloc[tr_i], d.iloc[te_i]
fam_dummies = pd.get_dummies(d["family"]).astype(int)
genre_dummies = pd.get_dummies(d["track_genre"]).astype(int)
sets = {
    "Audio, 8 features": d[BASE_FEATURES],
    "Audio, 14 features": d[ALL_FEATURES],
    "Audio + genre family": pd.concat([d[ALL_FEATURES], fam_dummies], axis=1),
    "Audio + exact genre": pd.concat([d[ALL_FEATURES], genre_dummies], axis=1),
}
thr = tr["popularity"].quantile(0.75)          # "hit" threshold from training data only
print("hit threshold (75th percentile of training popularity):", thr)

rows = []
mean_pred = DummyRegressor().fit(tr[ALL_FEATURES], tr["popularity"]).predict(te[ALL_FEATURES])
rows.append({"features": "Baseline (training mean)", "R2": r2_score(te["popularity"], mean_pred),
             "MAE": mean_absolute_error(te["popularity"], mean_pred), "AUC_hit": 0.5})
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
res = pd.DataFrame(rows)
res.to_csv(RES / "popularity_results.csv", index=False)
print(res.round(3).to_string(index=False))

# Figure 10: how much do we explain? (R2 and hit-AUC)
gb = res[res["features"].str.startswith("Gradient")]
labels = [f.replace("Gradient boosting, ", "").replace(", ", ",\n").replace(" + ", "\n+ ") for f in gb["features"]]
fig, ax = plt.subplots(1, 2, figsize=(11, 5))
ax[0].bar(labels, gb["R2"]); ax[0].set_ylabel("R$^2$ on test artists (0 = predicting the mean)")
ax[0].set_title("Predicting popularity (0-100)")
ax[1].bar(labels, gb["AUC_hit"]); ax[1].axhline(0.5, color="gray", ls="--", lw=1)
ax[1].set_ylabel("ROC AUC (0.5 = random)"); ax[1].set_ylim(0.4, 1)
ax[1].set_title("Recognising a hit (top 25 %)")
for a_ in ax:
    a_.tick_params(axis="x", labelsize=8)
savefig("fig10_popularity_prediction")

# Figure 11: permutation importance of the audio-only model
reg, X = models["Audio, 14 features"]
sub = np.random.RandomState(SEED).choice(len(te), min(5000, len(te)), replace=False)
pi = permutation_importance(reg, X.iloc[te_i].iloc[sub], te["popularity"].iloc[sub],
                            n_repeats=5, random_state=SEED, scoring="r2")
pim = pd.Series(pi.importances_mean, index=X.columns).sort_values()
pim.to_csv(RES / "popularity_permutation_importance.csv", header=["importance"])
plt.figure(figsize=(7, 5.5))
plt.barh(pim.index, pim.values)
plt.xlabel("Drop in R$^2$ when the feature is shuffled"); plt.ylabel("Audio feature")
plt.title("Which audio features help predict popularity?")
savefig("fig11_popularity_importance")
print("\nDone.")