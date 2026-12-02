"""Step 1 - data preparation (CRISP-DM step 3).

Reads the untouched raw file, cleans it and writes data/spotify-tracks_clean.csv.
Every change is counted in results/cleaning_log.json.

Compared with the first version we now KEEP valence, key, mode and time_signature,
and add two helper columns: first_artist (for artist-grouped splits) and family.
"""
import json
import pandas as pd
from common import RAW, CLEAN, RES, GENRE_TO_FAMILY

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
log["tempo_zero"] = int((df["tempo"] <= 0).sum())
log["duration_zero"] = int((df["duration_ms"] <= 0).sum())
df = df[(df["tempo"] > 0) & (df["duration_ms"] > 0)]
log["final_rows"] = len(df)

df = df.copy()
df["explicit"] = df["explicit"].astype(int)
df["first_artist"] = df["artists"].str.split(";").str[0]
df["family"] = df["track_genre"].map(GENRE_TO_FAMILY)
assert df["family"].notna().all(), "some genre has no family: " + str(
    df.loc[df["family"].isna(), "track_genre"].unique())

# things we only report, not remove
log["popularity_zero_share"] = round(float((df["popularity"] == 0).mean()), 4)
log["unique_tracks"] = int(df["track_id"].nunique())
log["unique_artists"] = int(df["first_artist"].nunique())
log["genres"] = int(df["track_genre"].nunique())
log["time_signature_zero"] = int((df["time_signature"] == 0).sum())

df.reset_index(drop=True).to_csv(CLEAN, index=False)
(RES / "cleaning_log.json").write_text(json.dumps(log, indent=2))
print(json.dumps(log, indent=2))
print("Saved", CLEAN)