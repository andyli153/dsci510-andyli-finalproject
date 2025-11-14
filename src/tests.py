import os
import unittest

import pandas as pd

from src.config import DATA_DIR, RESULTS_DIR, BALLDONTLIE_API_KEY
from src.load import (
    load_espn_salaries,
    load_bref_per_game,
    load_bref_advanced,
    get_balldontlie_players,
)
from src.process import (
    clean_espn_salaries,
    clean_bref_per_game,
    clean_bref_advanced,
    clean_balldontlie_players,
    build_model_dataset,
)
from src.analyze import run_models


class TestConfigAndPaths(unittest.TestCase):
    def test_data_dir_exists(self):
        """Sanity check that the data directory exists."""
        self.assertTrue(os.path.isdir(DATA_DIR), f"DATA_DIR does not exist: {DATA_DIR}")

    def test_results_dir_creatable(self):
        """Check that the results directory can be created if missing."""
        # We don't care if it already exists; just ensure we can create it
        if not os.path.isdir(RESULTS_DIR):
            os.makedirs(RESULTS_DIR, exist_ok=True)
        self.assertTrue(os.path.isdir(RESULTS_DIR), f"RESULTS_DIR does not exist: {RESULTS_DIR}")


class TestBalldontlieAPI(unittest.TestCase):
    @unittest.skipIf(not BALLDONTLIE_API_KEY, "No BALLDONTLIE_API_KEY configured")
    def test_balldontlie_players_non_empty(self):
        """
        Test that we can fetch player metadata from the balldontlie /players API.

        This demonstrates API integration:
        - DataFrame is not empty
        - It has a 'player' column
        """
        df = get_balldontlie_players(DATA_DIR)
        self.assertIsInstance(df, pd.DataFrame)
        self.assertFalse(df.empty, "balldontlie /players returned an empty DataFrame")
        self.assertIn("player", df.columns)


class TestPipeline(unittest.TestCase):
    def test_load_and_clean_tables(self):
        """
        Test loading and cleaning ESPN + BRef + balldontlie data.

        This exercises:
        - load_espn_salaries, load_bref_per_game, load_bref_advanced
        - clean_espn_salaries, clean_bref_per_game, clean_bref_advanced
        - clean_balldontlie_players
        """
        espn_raw = load_espn_salaries(DATA_DIR)
        per_game_raw = load_bref_per_game(DATA_DIR)
        advanced_raw = load_bref_advanced(DATA_DIR)

        # These should exist for the main project to work
        self.assertFalse(espn_raw.empty, "ESPN salaries CSV appears to be missing or empty")
        self.assertFalse(per_game_raw.empty, "BRef per-game CSV appears to be missing or empty")
        self.assertFalse(advanced_raw.empty, "BRef advanced CSV appears to be missing or empty")

        # Clean them
        salaries = clean_espn_salaries(espn_raw)
        per_game = clean_bref_per_game(per_game_raw)
        advanced = clean_bref_advanced(advanced_raw)

        self.assertFalse(salaries.empty, "Cleaned salaries DataFrame is empty")
        self.assertFalse(per_game.empty, "Cleaned per-game DataFrame is empty")
        self.assertFalse(advanced.empty, "Cleaned advanced DataFrame is empty")

        # balldontlie players may or may not be present depending on API / CSV
        try:
            bdl_raw = get_balldontlie_players(DATA_DIR)
        except Exception:
            bdl_raw = pd.DataFrame()

        bdl_clean = clean_balldontlie_players(bdl_raw) if not bdl_raw.empty else pd.DataFrame()
        # It's fine if balldontlie is empty; the rest of the pipeline will still run.

        # Build modeling dataset
        model_df = build_model_dataset(salaries, per_game, advanced, balldontlie=bdl_clean)
        self.assertFalse(model_df.empty, "Modeling dataset is empty after merge/cleaning")

    def test_full_modeling_pipeline_runs(self):
        """
        Run the full modeling pipeline on a sample of the data and
        verify that we get metrics for several models.

        This exercises:
        - build_model_dataset
        - run_models (OLS, Ridge, Lasso, GBM)
        """
        # Load & clean as in main.py
        espn_raw = load_espn_salaries(DATA_DIR)
        per_game_raw = load_bref_per_game(DATA_DIR)
        advanced_raw = load_bref_advanced(DATA_DIR)

        self.assertFalse(espn_raw.empty, "ESPN salaries CSV appears to be missing or empty")
        self.assertFalse(per_game_raw.empty, "BRef per-game CSV appears to be missing or empty")
        self.assertFalse(advanced_raw.empty, "BRef advanced CSV appears to be missing or empty")

        salaries = clean_espn_salaries(espn_raw)
        per_game = clean_bref_per_game(per_game_raw)
        advanced = clean_bref_advanced(advanced_raw)

        # balldontlie players (optional)
        try:
            bdl_raw = get_balldontlie_players(DATA_DIR)
        except Exception:
            bdl_raw = pd.DataFrame()
        bdl_clean = clean_balldontlie_players(bdl_raw) if not bdl_raw.empty else pd.DataFrame()

        # Merge into modeling dataset
        model_df = build_model_dataset(salaries, per_game, advanced, balldontlie=bdl_clean)
        self.assertFalse(model_df.empty, "Modeling dataset is empty, cannot run models")

        # Use a subset to keep the test reasonably fast
        if len(model_df) > 150:
            model_df_sample = model_df.sample(n=150, random_state=42)
        else:
            model_df_sample = model_df

        metrics_df = run_models(model_df_sample, RESULTS_DIR)

        # Expect rows for OLS, Ridge, Lasso, GBM
        self.assertIsInstance(metrics_df, pd.DataFrame)
        self.assertFalse(metrics_df.empty, "run_models returned an empty metrics DataFrame")
        for m in ["OLS", "Ridge", "Lasso", "GBM"]:
            self.assertIn(m, metrics_df["model"].values)


if __name__ == "__main__":
    unittest.main()
