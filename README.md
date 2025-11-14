# Pay vs Play: Predicting NBA Salaries from On-Court Performance

This project studies how well NBA player performance lines up with pay.  
Using **2024–25 salary data** and the corresponding **Basketball-Reference stats**, 
we model both (a) base salary and (b) salary scaled to the cap as functions of age, 
position, minutes, and common efficiency measures (WS, BPM, 3P%, AST/TOV, etc.).

We compare simple linear models, regularized models, and tree-based models, 
report MAE and R², and highlight cases where pay seems misaligned with play 
(e.g., due to rookie scales and max contracts creating ceilings).

---

Data sources:

- **ESPN** salary data (CSV export)
- **Basketball-Reference** per-game and advanced stats (CSV exports)
- **balldontlie** `/players` API for player metadata (position, height, weight, team)

Models:

- Ordinary Least Squares (OLS)
- Ridge Regression
- Lasso Regression
- Gradient Boosting Regressor (GBM)

All scraped data are saved in the `data/` folder.  
Plots and model summaries are saved in the `results/` folder.

---

## Results

The project produces:

- **Descriptive plots**  
  - Salary vs. key stats (e.g., WS, BPM, points, minutes)
  - Residual plots by position
- **Model comparison (CSV)**  
  - Baseline OLS, Ridge, Lasso, Gradient Boosted Trees
  - 5-fold CV MAE and R²
- **Feature importance plots**  
  - Coefficients (for linear models)
  - Tree-based feature importances

