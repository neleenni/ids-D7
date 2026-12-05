"""Step 2 - Goal 1: predicting genre from audio features. Writes no files.

run() trains and evaluates the models and RETURNS the results as DataFrames;
the figures are drawn from them in the notebook figures.ipynb.
Running the file prints the main tables:  python genrePrediction.py   (QUICK=1 for a fast test)

  A) all 114 genres, judged by exact accuracy AND top-k accuracy
  B) 10 genre families (our own grouping of the 114 genres)
  C) robustness checks: 5-fold grouped cross-validation and an artist-grouped split
"""
import os
import time
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from sklearn.model_selection import GroupKFold
from common import group_split, topk_accuracy, BASE_FEATURES, ALL_FEATURES, SEED
from dataCleaning import load_clean


def run(quick=False, n_trees=40):
    df = load_clean()
    if quick:
        df = df.sample(20000, random_state=SEED).reset_index(drop=True)
    # all rows of one track_id stay on the same side of the split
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

    # ------------------------------------------------------------ A) 114 genres
    print("A) 114 genres")
    rf = lambda: RandomForestClassifier(n_trees, min_samples_leaf=5, random_state=SEED, n_jobs=1)
    specs = [
        ("Baseline (most frequent)", DummyClassifier(strategy="most_frequent"), BASE_FEATURES),
        ("Logistic regression", make_pipeline(StandardScaler(), LogisticRegression(max_iter=300)), ALL_FEATURES),
        ("KNN (k=15)", make_pipeline(StandardScaler(), KNeighborsClassifier(15)), ALL_FEATURES),
        ("Random forest, 8 features", rf(), BASE_FEATURES),
        ("Random forest, 14 features", rf(), ALL_FEATURES),
        ("Gradient boosting, 14 features", HistGradientBoostingClassifier(max_iter=80, learning_rate=0.1, random_state=SEED), ALL_FEATURES),
    ]
    rows, fitted = [], {}
    for name, model, feats in specs:
        res, m, pred, proba = evaluate(name, model, feats, "track_genre")
        rows.append(res)
        fitted[name] = (m, pred, proba)
    genre114 = pd.DataFrame(rows)
    best = genre114.iloc[1:].sort_values("macro_F1").iloc[-1]["model"]
    print("best 114-genre model:", best)

    m, pred, proba = fitted[best]
    ks = np.arange(1, 11)                                      # top-k curve of the best model
    topk = pd.DataFrame({"k": ks, "top_k_accuracy": [
        topk_accuracy(proba, m.classes_, te["track_genre"], k) for k in ks]})
    f1_genre = pd.Series(f1_score(te["track_genre"], pred, average=None, labels=m.classes_),
                         index=m.classes_).sort_values()

    # ------------------------------------------------------------ B) 10 families
    print("B) 10 genre families")
    rf100 = lambda: RandomForestClassifier(100, min_samples_leaf=3, class_weight="balanced",
                                           random_state=SEED, n_jobs=1)
    specs_b = [
        ("Baseline (most frequent)", DummyClassifier(strategy="most_frequent"), BASE_FEATURES),
        ("Random forest, 8 features", rf100(), BASE_FEATURES),
        ("Random forest, 14 features", rf100(), ALL_FEATURES),
        ("Gradient boosting, 14 features", HistGradientBoostingClassifier(max_iter=200, learning_rate=0.08, class_weight="balanced", random_state=SEED), ALL_FEATURES),
    ]
    rows_b, fitted_b = [], {}
    for name, model, feats in specs_b:
        res, m, pred, proba = evaluate(name, model, feats, "family", k_list=(2,))
        rows_b.append(res)
        fitted_b[name] = (m, pred)
    families = pd.DataFrame(rows_b)
    best_family = families.iloc[1:].sort_values("macro_F1").iloc[-1]["model"]
    print("best family model:", best_family)

    # confusion matrix (rows normalised: "of tracks in family X, share predicted as Y")
    labels = sorted(df["family"].unique())
    cm = pd.DataFrame(confusion_matrix(te["family"], fitted_b[best_family][1],
                                       labels=labels, normalize="true"),
                      index=labels, columns=labels)
    importance = pd.Series(fitted_b["Random forest, 14 features"][0].feature_importances_,
                           index=ALL_FEATURES).sort_values()

    samp = df.sample(min(8000, len(df)), random_state=SEED)    # PCA map of the audio space
    Z = PCA(2, random_state=SEED).fit_transform(StandardScaler().fit_transform(samp[ALL_FEATURES]))
    pca = pd.DataFrame({"PC1": Z[:, 0], "PC2": Z[:, 1], "family": samp["family"].values})

    # ------------------------------------------------------------ C) robustness
    print("C) robustness (random forest, 14 features, genre families)")
    scores = []
    for a_i, b_i in GroupKFold(5).split(df, groups=df["track_id"]):
        r = rf100().fit(df.iloc[a_i][ALL_FEATURES], df.iloc[a_i]["family"])
        p = r.predict(df.iloc[b_i][ALL_FEATURES])
        scores.append((accuracy_score(df.iloc[b_i]["family"], p),
                       f1_score(df.iloc[b_i]["family"], p, average="macro")))
    sc = np.array(scores)
    rob = [{"setup": "5-fold CV, grouped by track_id", "accuracy_mean": sc[:, 0].mean(),
            "accuracy_std": sc[:, 0].std(), "macroF1_mean": sc[:, 1].mean(), "macroF1_std": sc[:, 1].std()}]
    tr_a, te_a = group_split(df, df["first_artist"])           # whole artists unseen in training
    r = rf100().fit(df.iloc[tr_a][ALL_FEATURES], df.iloc[tr_a]["family"])
    p = r.predict(df.iloc[te_a][ALL_FEATURES])
    rob.append({"setup": "single split, grouped by artist",
                "accuracy_mean": accuracy_score(df.iloc[te_a]["family"], p),
                "accuracy_std": np.nan,
                "macroF1_mean": f1_score(df.iloc[te_a]["family"], p, average="macro"),
                "macroF1_std": np.nan})
    robustness = pd.DataFrame(rob)
    print(robustness.round(3).to_string(index=False))

    return {"genre114": genre114, "best114": best, "topk": topk, "f1_genre": f1_genre,
            "families": families, "best_family": best_family, "confusion": cm,
            "importance": importance, "pca": pca, "robustness": robustness}


if __name__ == "__main__":
    run(quick=os.environ.get("QUICK") == "1", n_trees=int(os.environ.get("N_TREES", 40)))