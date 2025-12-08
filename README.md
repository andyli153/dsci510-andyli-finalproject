# Pay vs Play: Predicting NBA Salaries from On-Court Performance

Introduction:

This project studies how well NBA player performance lines up with pay.  
Using **2024–25 salary data**, **Basketball-Reference stats**, and the **balldontlie api**,
we model both (a) base salary and (b) salary scaled to the cap as functions of age, 
position, minutes, and common efficiency measures (WS, BPM, 3P%, AST/TOV, etc.).

We compare simple linear models, regularized models, and tree-based models, 
report MAE and R², and highlight cases where pay seems misaligned with play 
(e.g., due to rookie scales and max contracts creating ceilings).


Data sources:

- **ESPN** salary data
  - webpage (scrape)
  - fields: player, team, salaries
  - HTML -> CSV
  - ~400-500 rows
- **Basketball-Reference** per-game
  - webpage (scrape)
  - fields: player, team, MP, PTS, AST, REB, 3P%, STL, BLK, etc.
  - HTML -> CSV
  - ~400-500 rows
- **Basketball-Reference** advanced stats 
  - webpage (scrape)
  - fields: player, team, W, L, ORTg, DRTGg, TS%, etc.
  - HTML -> CSV
  - ~400-500 rows
- **balldontlie** `/players` API for player metadata (position, height, weight, team)
  - API 
  - fields: player, position, height, weight, team
  - HTML -> CSV
  - ~10k+ records (across all seasons of NBA)


Analysis:

The analysis consists of three main steps:

1. **Data cleaning and integration**
   - `clean_espn_salaries` parses salary strings into numeric values, normalizes team names,
     and creates `salary_million` and `salary_pct_cap` (using `NBA_SALARY_CAP` from config).
   - `clean_bref_per_game` and `clean_bref_advanced` fix messy CSV headers, split combined
     columns, standardize player and team names, and handle combined-team rows.
   - `clean_balldontlie_players` keeps basic biographical fields (position, height, weight, team)
     and standardizes name formats for merging.
   - `build_model_dataset` merges ESPN + BRef per-game + BRef advanced + balldontlie into a
     single modeling DataFrame keyed by player name, and performs basic feature engineering
     (e.g., per-36 or rate stats, salary scaled to cap).

2. **Modeling**
   - Features include **age, position dummies, minutes, box-score rates, and advanced stats**.
   - Target: primarily **`salary_million`** (salary in millions of dollars).
   - Models (implemented in `run_models` in `src/analyze.py`):
     - Ordinary Least Squares (**OLS**, `LinearRegression`)
     - **Ridge** regression
     - **Lasso** regression
     - **GradientBoostingRegressor** (GBM)
   - Evaluation:
     - **5-fold cross-validation** on MAE and R².
     - Results saved to `results/model_comparison.csv`.

3. **Diagnostics / visualization**
   - `pred_vs_actual_salary.png`: scatter plot of predicted vs. actual salaries.
   - `residuals_by_position_bref.png`: residuals grouped by Basketball-Reference position.
   - `GBM_feature_importance.png` and `GBM_feature_importance.csv`:
     feature importances from the Gradient Boosting model.


Results:

The project produces:

- **Model comparison (target: salary in millions)**  
  From `results/model_comparison.csv`:
  - OLS: MAE ≈ **5.71M**, R² ≈ **0.59**
  - Ridge: MAE ≈ **5.64M**, R² ≈ **0.60**
  - Lasso: MAE ≈ **5.66M**, R² ≈ **0.60**
  - **GBM**: MAE ≈ **4.71M**, R² ≈ **0.68** (best overall)

- **Takeaways (high level)**
  - Tree-based GBM outperforms linear models on both error and explained variance.
  - Minutes, usage/efficiency metrics (e.g., WS, BPM) and certain shooting splits appear among
    the most important features for salary prediction.
  - Residual diagnostics suggest systematic under- or over-pay for some positions / contract types
    (e.g., rookie deals, max contracts), which can be described in more detail in the final report.


How to Run:

This section explains how to **reproduce the data loading, processing, and analysis**.

1. Clone the repository and set up the environment by running `git clone https://github.com/<your-username>/<repo-name>.git`,`cd <repo-name>`

  - Optionally create and activate a virtual environment (`python -m venv .venv` and `source .venv/bin/activate` or 
  `.venv\Scripts\activate` on Windows)

2. Install dependencies with `pip install -r requirements.txt`

3. Configure the balldontlie NBA API key by copying `src/env.example` to `src/.env` and setting `BALLDONTLIE_API_KEY=your_balldontlie_api_key_here`

  - The pipeline expects raw CSV files in `data/` which are provided and, if removed, must be manually re-exported from ESPN (salary tables) and Basketball-Reference (per-game and advanced stats). 

  - When `balldontlie_players_season_<season>_raw.csv` is missing, the loader will automatically use your API key to query `https://api.balldontlie.io/v1/players` and write the resulting CSV into `data/`. 

4. Run the full pipeline from the project root with `python src/main.py` (or `python -m src.main`)

  - This will load and clean the data, build the modeling dataset, train OLS, Ridge, Lasso, and Gradient Boosting models, 
  and save outputs to `results/`.
  
  - Optionally, you can run `python -m unittest src.tests` to perform a basic end-to-end sanity check of the pipeline.

