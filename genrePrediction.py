"""Step 2 - Goal 1: predicting genre from audio features (CRISP-DM steps 4-5).

Three formulations of the same question, from hardest to easiest:
  A) all 114 genres, judged by exact accuracy AND top-k accuracy
  B) 10 genre families (our own grouping of the 114 genres)
  C) robustness checks: 5-fold grouped cross-validation and an artist-grouped split

Environment variables:  QUICK=1 (20 000 rows, fast test)   N_TREES=40 (random forest size)
"""
import os
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from sklearn.model_selection import GroupKFold
from common import (load_clean, group_split, topk_accuracy, style, savefig, RES,
                    BASE_FEATURES, ALL_FEATURES, SEED)

QUICK = os.environ.get("QUICK") == "1"
N_TREES = int(os.environ.get("N_TREES", 40))
style()

df = load_clean()
if QUICK:
    df = df.sample(20000, random_state=SEED).reset_index(drop=True)
# the same split as in HW10: all rows of one track_id stay together
tr_i, te_i = group_split(df, df["track_id"])
tr, te = df.iloc[tr_i], df.iloc[te_i]
print(f"train {len(tr)}, test {len(te)}, shared track_ids: "
      f"{len(set(tr.track_id) & set(te.track_id))}")


def evaluate(name, model, feats, target, k_list=(3, 5)):
    t0 = time.time()
    model.fit(tr[feats], tr[target])
    pred = model.predict(te[feats])
    out = {"model": name, "target": target,
           "accuracy": accuracy_score(te[target], pred),
           "macro_F1": f1_score(te[target], pred, average="macro")}
    proba = model.predict_proba(te[feats]) if hasattr(model, "predict_proba") else None
    if proba is not None:
        for k in k_list:
            out[f"top{k}"] = topk_accuracy(proba, model.classes_, te[target], k)
    out["seconds"] = round(time.time() - t0, 1)
    print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in out.items()})
    return out, model, pred, proba


# ---------------------------------------------------------------- A) 114 genres
print("\n=== A) 114 genres ===")
rows, fitted = [], {}
specs = [
    ("Baseline (most frequent)", DummyClassifier(strategy="most_frequent"), BASE_FEATURES),
    ("Logistic regression", make_pipeline(StandardScaler(), LogisticRegression(max_iter=300)), ALL_FEATURES),
    ("KNN (k=15)", make_pipeline(StandardScaler(), KNeighborsClassifier(15)), ALL_FEATURES),
    ("Random forest, 8 features", RandomForestClassifier(N_TREES, min_samples_leaf=5, random_state=SEED, n_jobs=1), BASE_FEATURES),
    ("Random forest, 14 features", RandomForestClassifier(N_TREES, min_samples_leaf=5, random_state=SEED, n_jobs=1), ALL_FEATURES),
    ("Gradient boosting, 14 features", HistGradientBoostingClassifier(max_iter=80, learning_rate=0.1, random_state=SEED), ALL_FEATURES),
]
for name, model, feats in specs:
    res, m, pred, proba = evaluate(name, model, feats, "track_genre")
    rows.append(res)
    fitted[name] = (m, feats, pred, proba)
a = pd.DataFrame(rows)
a.to_csv(RES / "genre114_results.csv", index=False)
best = a.iloc[1:].sort_values("macro_F1").iloc[-1]["model"]
print("best 114-genre model:", best)

# Figure 1: baseline vs models (accuracy and top-5)
plot = a.copy()
plot["top5"] = plot["top5"].fillna(plot["accuracy"])   # dummy has no probabilities
x = np.arange(len(plot)); w = 0.38
plt.figure(figsize=(10, 5.5))
plt.bar(x - w / 2, plot["accuracy"], w, label="Exact genre (top-1)")
plt.bar(x + w / 2, plot["top5"], w, label="Correct genre among top 5 guesses")
plt.axhline(1 / 114, color="gray", ls="--", lw=1, label="Random guess (1/114)")
plt.xticks(x, [n.replace(", ", "\n") for n in plot["model"]], fontsize=9)
plt.ylabel("Accuracy on test set"); plt.title("Genre prediction, 114 genres")
plt.legend(frameon=False)
savefig("fig1_models_114_genres")

# Figure 2: top-k curve of the best model
m, feats, pred, proba = fitted[best]
ks = np.arange(1, 11)
curve = [topk_accuracy(proba, m.classes_, te["track_genre"], k) for k in ks]
plt.figure(figsize=(7, 5))
plt.plot(ks, curve, marker="o", label=best)
plt.plot(ks, ks / 114, ls="--", color="gray", label="Random guess")
plt.xlabel("k (number of genres suggested)"); plt.ylabel("Share of tracks whose true genre is in top k")
plt.ylim(0, 1); plt.xticks(ks); plt.legend(frameon=False)
plt.title("How many suggestions are needed?")
savefig("fig2_topk_curve")
pd.DataFrame({"k": ks, "top_k_accuracy": curve}).to_csv(RES / "genre114_topk.csv", index=False)

# Figure 3: easiest and hardest genres
f1 = pd.Series(f1_score(te["track_genre"], pred, average=None, labels=m.classes_),
               index=m.classes_).sort_values()
f1.to_csv(RES / "genre114_f1_per_genre.csv", header=["F1"])
sel = pd.concat([f1.head(10), f1.tail(10)])
plt.figure(figsize=(7, 7))
plt.barh(sel.index, sel.values, color=["#c0504d"] * 10 + ["#4f81bd"] * 10)
plt.xlabel("F1 score on test set"); plt.ylabel("Genre")
plt.title("Hardest and easiest genres")
savefig("fig3_f1_per_genre")

# ---------------------------------------------------------------- B) 10 families
print("\n=== B) 10 genre families ===")
rows_b, fitted_b = [], {}
specs_b = [
    ("Baseline (most frequent)", DummyClassifier(strategy="most_frequent"), BASE_FEATURES),
    ("Random forest, 8 features", RandomForestClassifier(100, min_samples_leaf=3, class_weight="balanced", random_state=SEED, n_jobs=1), BASE_FEATURES),
    ("Random forest, 14 features", RandomForestClassifier(100, min_samples_leaf=3, class_weight="balanced", random_state=SEED, n_jobs=1), ALL_FEATURES),
    ("Gradient boosting, 14 features", HistGradientBoostingClassifier(max_iter=200, learning_rate=0.08, class_weight="balanced", random_state=SEED), ALL_FEATURES),
]
for name, model, feats in specs_b:
    res, m, pred, proba = evaluate(name, model, feats, "family", k_list=(2,))
    rows_b.append(res)
    fitted_b[name] = (m, feats, pred, proba)
b = pd.DataFrame(rows_b)
b.to_csv(RES / "family_results.csv", index=False)
best_b = b.iloc[1:].sort_values("macro_F1").iloc[-1]["model"]
print("best family model:", best_b)

# Figure 4: confusion matrix (rows normalised: "of tracks in family X, share predicted as Y")
m, feats, pred, proba = fitted_b[best_b]
labels = sorted(df["family"].unique())
cm = confusion_matrix(te["family"], pred, labels=labels, normalize="true")
plt.figure(figsize=(8.5, 7))
plt.imshow(cm, cmap="Blues", vmin=0, vmax=1)
plt.colorbar(label="Share of true family")
plt.xticks(range(len(labels)), labels, rotation=45, ha="right", fontsize=10)
plt.yticks(range(len(labels)), labels, fontsize=10)
for i in range(len(labels)):
    for j in range(len(labels)):
        plt.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center", fontsize=8,
                 color="white" if cm[i, j] > 0.5 else "black")
plt.xlabel("Predicted family"); plt.ylabel("True family")
plt.title(f"Genre families ({best_b})", fontsize=13)
savefig("fig4_family_confusion")

# Figure 5: which features matter (random forest impurity importance)
rf14 = fitted_b["Random forest, 14 features"][0]
imp = pd.Series(rf14.feature_importances_, index=ALL_FEATURES).sort_values()
imp.to_csv(RES / "family_feature_importance.csv", header=["importance"])
plt.figure(figsize=(7, 5.5))
plt.barh(imp.index, imp.values)
plt.xlabel("Random forest feature importance"); plt.ylabel("Audio feature")
plt.title("What separates genre families?")
savefig("fig5_feature_importance")

# Figure 6: PCA map of the audio space, coloured by family
samp = df.sample(min(8000, len(df)), random_state=SEED)
Z = PCA(2, random_state=SEED).fit_transform(StandardScaler().fit_transform(samp[ALL_FEATURES]))
plt.figure(figsize=(8, 6.5))
for fam in labels:
    msk = (samp["family"] == fam).values
    plt.scatter(Z[msk, 0], Z[msk, 1], s=5, alpha=0.5, label=fam)
plt.legend(markerscale=3, frameon=False, fontsize=9)
plt.xlabel("Principal component 1"); plt.ylabel("Principal component 2")
plt.title("Genre families overlap heavily in audio space")
savefig("fig6_pca_families")

# ---------------------------------------------------------------- C) robustness
print("\n=== C) robustness (best family model setup, random forest 14 features) ===")
rob = []
make_rf = lambda: RandomForestClassifier(100, min_samples_leaf=3, class_weight="balanced",
                                         random_state=SEED, n_jobs=1)
# 5-fold CV, folds grouped by track_id
scores = []
for f, (a_i, b_i) in enumerate(GroupKFold(5).split(df, groups=df["track_id"])):
    r = make_rf().fit(df.iloc[a_i][ALL_FEATURES], df.iloc[a_i]["family"])
    p = r.predict(df.iloc[b_i][ALL_FEATURES])
    scores.append((accuracy_score(df.iloc[b_i]["family"], p),
                   f1_score(df.iloc[b_i]["family"], p, average="macro")))
sc = np.array(scores)
rob.append({"setup": "5-fold CV, grouped by track_id", "accuracy_mean": sc[:, 0].mean(),
            "accuracy_std": sc[:, 0].std(), "macroF1_mean": sc[:, 1].mean(), "macroF1_std": sc[:, 1].std()})
# stricter split: whole artists are unseen in training (artists have a recognisable sound)
tr_a, te_a = group_split(df, df["first_artist"])
r = make_rf().fit(df.iloc[tr_a][ALL_FEATURES], df.iloc[tr_a]["family"])
p = r.predict(df.iloc[te_a][ALL_FEATURES])
rob.append({"setup": "single split, grouped by artist", "accuracy_mean": accuracy_score(df.iloc[te_a]["family"], p),
            "accuracy_std": np.nan, "macroF1_mean": f1_score(df.iloc[te_a]["family"], p, average="macro"),
            "macroF1_std": np.nan})
rob = pd.DataFrame(rob)
rob.to_csv(RES / "family_robustness.csv", index=False)
print(rob.round(3).to_string(index=False))
print("\nDone. Tables in results/, figures in figures/.")