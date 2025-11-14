import numpy as np
import pandas as pd

from config import NBA_SALARY_CAP


# ---------------------------------------------------------------------
# ESPN salary cleaning
# ---------------------------------------------------------------------

def clean_espn_salaries(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean ESPN salary CSV.

    Expected raw columns (from your file):
      - RK
      - NAME  (e.g., 'Stephen Curry, G')
      - TEAM
      - SALARY (e.g., '$55,761,216')
      - some 'Unnamed' columns we ignore

    Output columns:
      - player        (clean name, e.g., 'Stephen Curry')
      - espn_pos      (from NAME ', G' part, if present)
      - team          (TEAM string from ESPN)
      - salary        (numeric, in dollars)
      - salary_million
      - salary_pct_cap
    """
    if df.empty:
        return df

    df = df.copy()

    # Only keep relevant columns if they exist
    candidate_cols = ["RK", "NAME", "TEAM", "SALARY"]
    present = [c for c in candidate_cols if c in df.columns]
    df = df[present]

    # Rename for easier handling
    rename_map = {}
    if "NAME" in df.columns:
        rename_map["NAME"] = "raw_name"
    if "TEAM" in df.columns:
        rename_map["TEAM"] = "team"
    if "SALARY" in df.columns:
        rename_map["SALARY"] = "salary_raw"
    df = df.rename(columns=rename_map)

    # Parse player name and position from raw_name
    if "raw_name" not in df.columns:
        print("ERROR: ESPN salaries missing 'NAME' column.")
        return pd.DataFrame()

    def split_name_pos(s: str):
        # Example: "Stephen Curry, G" -> ("Stephen Curry", "G")
        if not isinstance(s, str):
            return "", ""
        parts = [p.strip() for p in s.split(",")]
        if len(parts) == 1:
            return parts[0], ""
        return parts[0], parts[1]

    df["player"], df["espn_pos"] = zip(*df["raw_name"].map(split_name_pos))
    df["player"] = df["player"].str.strip()

    # Clean salary string into numeric
    if "salary_raw" not in df.columns:
        print("ERROR: ESPN salaries missing 'SALARY' column.")
        return pd.DataFrame()

    df["salary"] = (
        df["salary_raw"]
        .astype(str)
        .str.replace(r"[^0-9.]", "", regex=True)
        .replace("", np.nan)
        .astype(float)
    )

    df = df.dropna(subset=["salary"]).reset_index(drop=True)

    df["salary_million"] = df["salary"] / 1e6
    df["salary_pct_cap"] = df["salary"] / NBA_SALARY_CAP

    return df[["player", "espn_pos", "team", "salary", "salary_million", "salary_pct_cap"]]


# ---------------------------------------------------------------------
# BRef helpers (for one-column CSV format)
# ---------------------------------------------------------------------

def _parse_single_column_bref(df: pd.DataFrame) -> pd.DataFrame:
    """
    Your bref_*.csv files may be stored with the entire row as one string
    in a single column, e.g.:

        'Rk,Player,Age,Team,Pos,G,...'

    This splits that into real columns.
    """
    if len(df.columns) == 1 and "," in str(df.columns[0]):
        raw_col = df.columns[0]
        header = [h.strip() for h in raw_col.split(",")]
        rows = df[raw_col].astype(str).str.split(",", expand=True)
        rows.columns = header
        return rows
    return df


def _clean_bref_names(df: pd.DataFrame) -> pd.DataFrame:
    """
    - If the CSV is "smooshed" into one column, split it.
    - Standardize columns to 'Player' and 'Tm'.
    - Strip whitespace and remove '*' from names.
    """
    df = _parse_single_column_bref(df).copy()

    # Find player column
    name_col = None
    for c in df.columns:
        cs = str(c)
        if cs in ("Player", "PLAYER", "Name", "NAME") or "Player" in cs:
            name_col = c
            break

    if name_col is None:
        print("WARNING: could not find a player-name column in BRef data.")
        print("Columns:", list(df.columns))
        return df

    if name_col != "Player":
        df = df.rename(columns={name_col: "Player"})

    # Find team column
    team_col = None
    for c in df.columns:
        cs = str(c)
        if cs in ("Tm", "Team", "TEAM") or "Tm" in cs:
            team_col = c
            break

    if team_col and team_col != "Tm":
        df = df.rename(columns={team_col: "Tm"})

    df["Player"] = (
        df["Player"]
        .astype(str)
        .str.strip()
        .str.replace(r"\*", "", regex=True)
    )
    if "Tm" in df.columns:
        df["Tm"] = df["Tm"].astype(str).str.strip()

    return df


# ---------------------------------------------------------------------
# BRef per-game & advanced cleaning
# ---------------------------------------------------------------------

def clean_bref_per_game(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean per-game stats from bref_per_game_raw.csv.
    """
    if df.empty:
        return df

    df = _clean_bref_names(df)

    if "Player" not in df.columns:
        print("ERROR: BRef per-game table has no 'Player' column even after cleaning.")
        print("Columns:", list(df.columns))
        return pd.DataFrame()

    keep_cols = ["Player", "Age", "Pos", "Tm", "G", "MP", "PTS", "AST", "TRB", "FG%", "3P%", "FT%"]
    keep_cols = [c for c in keep_cols if c in df.columns]
    df = df[keep_cols].copy()

    # one row per player
    records = []
    has_tm_col = "Tm" in df.columns
    for player, group in df.groupby("Player", sort=False):
        row = None
        if has_tm_col:
            mask = group["Tm"].astype(str).str.endswith("TM")
            if mask.any():
                row = group[mask].iloc[0]
        if row is None:
            row = group.iloc[0]
        records.append(row)

    df_out = pd.DataFrame(records).reset_index(drop=True)

    for col in ["Age", "G", "MP", "PTS", "AST", "TRB", "FG%", "3P%", "FT%"]:
        if col in df_out.columns:
            df_out[col] = pd.to_numeric(df_out[col], errors="coerce")

    return df_out


def clean_bref_advanced(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean advanced stats from bref_advanced_raw.csv.
    """
    if df.empty:
        return df

    df = _clean_bref_names(df)

    if "Player" not in df.columns:
        print("ERROR: BRef advanced table has no 'Player' column even after cleaning.")
        print("Columns:", list(df.columns))
        return pd.DataFrame()

    keep_cols = ["Player", "Tm", "G", "MP", "PER", "WS", "WS/48", "BPM", "VORP", "USG%"]
    keep_cols = [c for c in keep_cols if c in df.columns]
    df = df[keep_cols].copy()

    records = []
    has_tm_col = "Tm" in df.columns
    for player, group in df.groupby("Player", sort=False):
        row = None
        if has_tm_col:
            mask = group["Tm"].astype(str).str.endswith("TM")
            if mask.any():
                row = group[mask].iloc[0]
        if row is None:
            row = group.iloc[0]
        records.append(row)

    df_out = pd.DataFrame(records).reset_index(drop=True)

    for col in ["G", "MP", "PER", "WS", "WS/48", "BPM", "VORP", "USG%"]:
        if col in df_out.columns:
            df_out[col] = pd.to_numeric(df_out[col], errors="coerce")

    return df_out


# ---------------------------------------------------------------------
# Balldontlie /players cleaning
# ---------------------------------------------------------------------

def clean_balldontlie_players(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean balldontlie /players data:
      - standardize player names
      - convert heights to total inches
      - return a small set of features to merge.
    """
    if df.empty:
        return df

    df = df.copy()

    if "player" not in df.columns:
        print("WARNING: balldontlie players missing 'player' column.")
        print("Columns:", list(df.columns))
        return pd.DataFrame()

    df["player"] = df["player"].astype(str).str.strip()

    # Numeric conversions
    for col in ["bdl_height_feet", "bdl_height_inches", "bdl_weight_pounds"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Combine feet + inches into one height_in_inches
    if "bdl_height_feet" in df.columns and "bdl_height_inches" in df.columns:
        df["bdl_height_total_inches"] = df["bdl_height_feet"] * 12 + df["bdl_height_inches"]
    else:
        df["bdl_height_total_inches"] = np.nan

    keep_cols = [
        "player",
        "bdl_position",
        "bdl_height_total_inches",
        "bdl_weight_pounds",
        "bdl_team_abbrev",
    ]
    keep_cols = [c for c in keep_cols if c in df.columns]

    return df[keep_cols]


# ---------------------------------------------------------------------
# Merge everything into a modeling dataset
# ---------------------------------------------------------------------

def build_model_dataset(
    salaries: pd.DataFrame,
    per_game: pd.DataFrame,
    advanced: pd.DataFrame,
    balldontlie: pd.DataFrame = None,
) -> pd.DataFrame:
    """
    Merge ESPN salaries, BRef per-game, BRef advanced, and optional
    balldontlie features into a single modeling dataset.

    All merges are done on 'player' (name).
    """
    if salaries.empty or per_game.empty or advanced.empty:
        print("One or more input tables (salary/per_game/advanced) are empty. Returning empty DataFrame.")
        return pd.DataFrame()

    per_game = per_game.copy()
    advanced = advanced.copy()

    if "Player" not in per_game.columns or "Player" not in advanced.columns:
        print("Missing 'Player' column in per_game or advanced tables.")
        return pd.DataFrame()

    # Rename per-game columns with _pg suffix, except Player
    per_rename = {c: f"{c}_pg" for c in per_game.columns if c != "Player"}
    per_game = per_game.rename(columns=per_rename)
    per_game = per_game.rename(columns={"Player": "player"})

    # Rename advanced columns with _adv suffix, except Player
    adv_rename = {c: f"{c}_adv" for c in advanced.columns if c != "Player"}
    advanced = advanced.rename(columns=adv_rename)
    advanced = advanced.rename(columns={"Player": "player"})

    # Merge per-game + advanced on player
    stats = per_game.merge(advanced, on="player", how="inner")

    # Merge balldontlie if available
    if balldontlie is not None and not balldontlie.empty:
        stats = stats.merge(balldontlie, on="player", how="left")

    # Merge salaries with stats (salaries already has 'player')
    merged = salaries.merge(stats, on="player", how="inner")

    # Per-36 features from BRef per-game
    if "MP_pg" in merged.columns:
        mp = merged["MP_pg"].replace(0, np.nan)
        if "PTS_pg" in merged.columns:
            merged["PTS_per36"] = merged["PTS_pg"] * 36 / mp
        if "AST_pg" in merged.columns:
            merged["AST_per36"] = merged["AST_pg"] * 36 / mp
        if "TRB_pg" in merged.columns:
            merged["TRB_per36"] = merged["TRB_pg"] * 36 / mp

    # Drop rows missing salary or core playing time (G, MP)
    drop_cols = []
    if "G_pg" in merged.columns:
        drop_cols.append("G_pg")
    if "MP_pg" in merged.columns:
        drop_cols.append("MP_pg")
    merged = merged.dropna(subset=["salary"] + drop_cols).reset_index(drop=True)

    print(f"Final modeling dataset shape: {merged.shape}")
    return merged
