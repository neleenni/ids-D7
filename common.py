"""Shared settings and helper functions for the whole project (flat repository layout)."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import GroupShuffleSplit

ROOT = Path(__file__).resolve().parent
RES, FIG = ROOT / "results", ROOT / "figures"
RAW = ROOT / "og_dataset.csv"          # original Kaggle file, never modified
CLEAN = ROOT / "spotify-tracks.csv"    # written by dataCleaning.py
for p in (RES, FIG):
    p.mkdir(exist_ok=True)

SEED = 42

# 8 features used in the first modelling round (HW10)
BASE_FEATURES = ["danceability", "energy", "loudness", "speechiness",
                 "acousticness", "instrumentalness", "liveness", "tempo"]
# features that were dropped earlier but carry information (valence = mood, etc.)
EXTRA_FEATURES = ["valence", "key", "mode", "time_signature", "explicit", "duration_ms"]
ALL_FEATURES = BASE_FEATURES + EXTRA_FEATURES

# 114 genres are grouped into 10 broader families (our own grouping, see README)
FAMILIES = {
    "rock": ["alt-rock", "alternative", "emo", "garage", "grunge", "hard-rock", "indie",
             "j-rock", "psych-rock", "punk", "punk-rock", "rock", "rock-n-roll", "rockabilly"],
    "metal": ["black-metal", "death-metal", "grindcore", "hardcore", "heavy-metal",
              "metal", "metalcore", "industrial", "goth"],
    "electronic": ["breakbeat", "chicago-house", "club", "dance", "deep-house", "detroit-techno",
                   "drum-and-bass", "dubstep", "edm", "electro", "electronic", "hardstyle",
                   "house", "idm", "minimal-techno", "progressive-house", "techno", "trance",
                   "j-dance", "trip-hop"],
    "pop": ["pop", "power-pop", "synth-pop", "indie-pop", "k-pop", "j-pop", "j-idol",
            "cantopop", "mandopop", "pop-film"],
    "hiphop_rnb_soul": ["hip-hop", "r-n-b", "soul", "funk", "groove", "disco"],
    "latin_brazil": ["latin", "latino", "salsa", "samba", "reggaeton", "tango", "brazil",
                     "spanish", "pagode", "sertanejo", "mpb", "forro"],
    "folk_country_jazz": ["acoustic", "bluegrass", "blues", "country", "folk", "honky-tonk",
                          "jazz", "singer-songwriter", "songwriter", "gospel"],
    "classical_ambient": ["classical", "opera", "piano", "ambient", "new-age", "sleep",
                          "study", "guitar", "chill"],
    "world_regional": ["afrobeat", "british", "french", "german", "swedish", "turkish",
                       "iranian", "malay", "indian", "world-music", "reggae", "dancehall",
                       "dub", "ska", "anime"],
    "kids_media_mood": ["children", "kids", "disney", "show-tunes", "comedy", "happy",
                        "sad", "romance", "party"],
}
GENRE_TO_FAMILY = {g: fam for fam, gs in FAMILIES.items() for g in gs}


def load_clean():
    if not CLEAN.exists():
        raise SystemExit("Run src/01_prepare_data.py first.")
    return pd.read_csv(CLEAN)


def group_split(df, groups, test_size=0.2, seed=SEED):
    """Split so that all rows of one group (e.g. one track_id) stay on the same side."""
    tr, te = next(GroupShuffleSplit(1, test_size=test_size, random_state=seed)
                  .split(df, groups=groups))
    return tr, te


def topk_accuracy(proba, classes, y_true, k):
    top = np.asarray(classes)[np.argsort(proba, axis=1)[:, -k:]]
    return float(np.mean([t in row for t, row in zip(y_true, top)]))


def style():
    plt.rcParams.update({"font.size": 13, "axes.titlesize": 15, "axes.labelsize": 13,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "figure.dpi": 110, "pdf.fonttype": 42})


def savefig(name):
    """Vector PDF for the poster (also a PNG preview)."""
    plt.tight_layout()
    plt.savefig(FIG / f"{name}.pdf")
    plt.savefig(FIG / f"{name}.png", dpi=150)
    plt.close()