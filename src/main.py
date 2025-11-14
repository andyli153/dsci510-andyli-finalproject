import os

from config import DATA_DIR, RESULTS_DIR, BALLDONTLIE_SEASON
from load import (
    load_espn_salaries,
    load_bref_per_game,
    load_bref_advanced,
    get_balldontlie_players,
)
from process import (
    clean_espn_salaries,
    clean_bref_per_game,
    clean_bref_advanced,
    clean_balldontlie_players,
    build_model_dataset,
)
from analyze import run_models


if __name__ == "__main__":
    # Ensure output directories exist
    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    print("\n=== Step 1: Load raw data ===")
    espn_raw = load_espn_salaries(DATA_DIR)
    per_game_raw = load_bref_per_game(DATA_DIR)
    advanced_raw = load_bref_advanced(DATA_DIR)
    balldontlie_raw = get_balldontlie_players(DATA_DIR, BALLDONTLIE_SEASON)

    print("\n=== Step 2: Clean data ===")
    salaries = clean_espn_salaries(espn_raw)
    per_game = clean_bref_per_game(per_game_raw)
    advanced = clean_bref_advanced(advanced_raw)
    balldontlie = clean_balldontlie_players(balldontlie_raw)

    print("\n[DEBUG] salaries rows:", len(salaries))
    print("[DEBUG] per_game rows:", len(per_game))
    print("[DEBUG] advanced rows:", len(advanced))
    print("[DEBUG] balldontlie rows:", len(balldontlie))

    print("\n=== Step 3: Build modeling dataset ===")
    model_df = build_model_dataset(salaries, per_game, advanced, balldontlie=balldontlie)

    if model_df.empty:
        print("Modeling dataset is empty. Check data sources / cleaning logic.")
    else:
        print("\n=== Step 4: Train models and generate results ===")
        run_models(model_df, RESULTS_DIR)

    print("\n--- Done. Check the 'data' and 'results' folders. ---")
