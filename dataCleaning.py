"""Step 1 - data cleaning (CRISP-DM step 3).

    python dataCleaning.py

reads og_dataset.csv (the original Kaggle file, never modified), cleans it and writes the
cleaned data to spotify-tracks.csv. The cleaned file has the same columns as og_dataset.csv
(only the index column "Unnamed: 0" is left out) and no new columns.

load_clean() is what the other scripts call: it reads spotify-tracks.csv and adds two helper
columns IN MEMORY only (the csv is not changed):
    first_artist  first artist of the track (needed to split train/test by artist)
    family        genre family of track_genre (our own grouping, see FAMILIES in common.py)
"""
import pandas as pd
from common import RAW, CLEAN, GENRE_TO_FAMILY, ALL_FEATURES

NEEDED = ["track_id", "artists", "track_genre", "popularity"] + ALL_FEATURES


def clean_raw():
    """Cleans og_dataset.csv. Returns (cleaned DataFrame, dict with the row count after each step)."""
    raw = pd.read_csv(RAW)
    raw = raw.loc[:, ~raw.columns.str.startswith("Unnamed")]   # old index column
    log = {"raw_rows": len(raw)}

    df = raw.dropna(subset=["track_name", "artists", "track_genre"])
    log["after_dropping_missing_names"] = len(df)

    # same track listed twice in the same genre -> keep the first one.
    # The same track in DIFFERENT genres is kept on purpose (one row = track x genre).
    df = df.drop_duplicates(subset=["track_id", "track_genre"], keep="first")
    log["after_dedup_track_genre"] = len(df)

    # impossible values: tempo 0 (measurement failed) and duration 0
    df = df[(df["tempo"] > 0) & (df["duration_ms"] > 0)]
    log["final_rows"] = len(df)
    return df.reset_index(drop=True), log


def load_clean():
    """Reads the cleaned spotify-tracks.csv and adds the helper columns in memory."""
    if not CLEAN.exists():
        raise SystemExit(f"{CLEAN.name} not found. Run  python dataCleaning.py  first.")
    df = pd.read_csv(CLEAN)
    df = df.loc[:, ~df.columns.str.startswith("Unnamed")]
    missing = [c for c in NEEDED if c not in df.columns]
    if missing:
        raise SystemExit(f"{CLEAN.name} is missing the columns {missing}. "
                         "It must contain all the columns of og_dataset.csv (except the index column).")
    df = df.copy()
    df["explicit"] = df["explicit"].astype(int)                 # True/False -> 1/0
    df["first_artist"] = df["artists"].str.split(";").str[0]
    df["family"] = df["track_genre"].map(GENRE_TO_FAMILY)
    assert df["family"].notna().all(), "some genre has no family: " + str(
        df.loc[df["family"].isna(), "track_genre"].unique())
    return df.reset_index(drop=True)


if __name__ == "__main__":
    cleaned, log = clean_raw()
    cleaned.to_csv(CLEAN, index=False)
    for k, v in log.items():
        print(f"{k}: {v}")
    print(f"Saved {CLEAN.name} ({len(cleaned)} rows, {cleaned.shape[1]} columns)")