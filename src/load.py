import os
from typing import List, Dict, Any, Optional

import pandas as pd
import requests

from config import (
    DATA_DIR,
    BALLDONTLIE_BASE_URL,
    BALLDONTLIE_SEASON,
    BALLDONTLIE_API_KEY,
)


def _ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


# ---------------------------------------------------------------------
# ESPN salaries (from local CSV from webscrape)
# ---------------------------------------------------------------------

def load_espn_salaries(
    data_dir: str = DATA_DIR,
    filename: str = "espn_salaries_raw.csv",
) -> pd.DataFrame:
    """
    Load ESPN salary data from a local CSV.

    Expected columns (based on your ESPN export):
      - RK
      - NAME  (e.g., 'Stephen Curry, G')
      - TEAM
      - SALARY (e.g., '$55,761,216')
      - plus some 'Unnamed' columns we ignore
    """
    _ensure_dir(data_dir)
    csv_path = os.path.join(data_dir, filename)

    if not os.path.exists(csv_path):
        print("ERROR: ESPN salary CSV not found.")
        print(f"Expected file at: {csv_path}")
        return pd.DataFrame()

    print(f"Loading ESPN salaries from {csv_path}")
    return pd.read_csv(csv_path)


# ----------------------------------------------------------------------------
# Basketball-Reference per-game and advanced (from local CSV from webscrape)
# ----------------------------------------------------------------------------

def load_bref_per_game(
    data_dir: str = DATA_DIR,
    filename: str = "bref_per_game_raw.csv",
) -> pd.DataFrame:
    _ensure_dir(data_dir)
    csv_path = os.path.join(data_dir, filename)
    if not os.path.exists(csv_path):
        print("ERROR: BRef per-game CSV not found.")
        print(f"Expected file at: {csv_path}")
        return pd.DataFrame()
    print(f"Loading BRef per-game stats from {csv_path}")
    return pd.read_csv(csv_path)


def load_bref_advanced(
    data_dir: str = DATA_DIR,
    filename: str = "bref_advanced_raw.csv",
) -> pd.DataFrame:
    _ensure_dir(data_dir)
    csv_path = os.path.join(data_dir, filename)
    if not os.path.exists(csv_path):
        print("ERROR: BRef advanced CSV not found.")
        print(f"Expected file at: {csv_path}")
        return pd.DataFrame()
    print(f"Loading BRef advanced stats from {csv_path}")
    return pd.read_csv(csv_path)


# ---------------------------------------------------------------------
# Balldontlie API: /players (free tier only)
# ---------------------------------------------------------------------

def get_balldontlie_players(
    data_dir: str = DATA_DIR,
    season: int = BALLDONTLIE_SEASON,
    filename: Optional[str] = None,
) -> pd.DataFrame:
    """
    Fetch player info from balldontlie /players endpoint and save as CSV.
    """
    _ensure_dir(data_dir)
    if filename is None:
        filename = f"balldontlie_players_season_{season}_raw.csv"
    csv_path = os.path.join(data_dir, filename)

    # If CSV exists, load it
    if os.path.exists(csv_path):
        print(f"Loading existing balldontlie players from {csv_path}")
        return pd.read_csv(csv_path)

    if not BALLDONTLIE_API_KEY:
        print("WARNING: BALLDONTLIE_API_KEY is not set.")
        print("Set it in src/.env as BALLDONTLIE_API_KEY=your_key_here")
        return pd.DataFrame()

    print("Downloading balldontlie players (this may take a bit)...")

    all_rows: List[Dict[str, Any]] = []
    page = 1
    per_page = 100

    headers = {
        "Authorization": BALLDONTLIE_API_KEY,
    }

    while True:
        params = {
            "per_page": per_page,
            "page": page,
        }
        url = f"{BALLDONTLIE_BASE_URL}/players"
        print(f"  Requesting players page {page} ...")
        resp = requests.get(url, params=params, headers=headers, timeout=20)

        if resp.status_code == 401:
            print("ERROR: 401 Unauthorized from balldontlie /players.")
            print("Check that your BALLDONTLIE_API_KEY is correct in src/.env.")
            return pd.DataFrame()

        resp.raise_for_status()

        js = resp.json()
        data = js.get("data", [])
        meta = js.get("meta", {})

        if not data:
            print("  No more player data; stopping.")
            break

        for player in data:
            team = player.get("team", {}) or {}

            first_name = player.get("first_name", "")
            last_name = player.get("last_name", "")
            full_name = (first_name + " " + last_name).strip()

            row = {
                "player": full_name,
                "bdl_first_name": first_name,
                "bdl_last_name": last_name,
                "bdl_position": player.get("position", ""),
                "bdl_height_feet": player.get("height_feet", None),
                "bdl_height_inches": player.get("height_inches", None),
                "bdl_weight_pounds": player.get("weight_pounds", None),
                "bdl_team_abbrev": team.get("abbreviation", ""),
                "bdl_team_full_name": team.get("full_name", ""),
            }
            all_rows.append(row)

        total_pages = meta.get("total_pages", page)
        if page >= total_pages:
            break
        page += 1

    if not all_rows:
        print("WARNING: did not receive any players from balldontlie.")
        return pd.DataFrame()

    df = pd.DataFrame(all_rows)
    df.to_csv(csv_path, index=False)
    print(f"Saved raw balldontlie players to {csv_path}")
    return df
