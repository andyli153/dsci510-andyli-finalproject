import os
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.model_selection import KFold, cross_validate

from config import RESULTS_DIR


def _ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def get_feature_target(
    df: pd.DataFrame,
    target: str = "salary_million",
    min_non_null_frac: float = 0.6,
) -> Tuple[pd.DataFrame, pd.Series, List[str]]:
    """
    Select features and target for modeling.

    - Start from a set of candidate features.
    - Add position dummies.
    - Drop features with too many NaNs (non-null fraction < min_non_null_frac).
    - Impute remaining NaNs with column means.
    """
    # Base numeric/stat features
    candidate_features = [
        # BRef per-game
        "Age_pg",
        "G_pg",
        "MP_pg",
        "PTS_pg",
        "AST_pg",
        "TRB_pg",
        "FG%_pg",
        "3P%_pg",
        # BRef advanced
        "PER_adv",
        "WS_adv",
        "WS/48_adv",
        "BPM_adv",
        "VORP_adv",
        "USG%_adv",
        # Engineered per-36
        "PTS_per36",
        "AST_per36",
        "TRB_per36",
        # Balldontlie /players features
        "bdl_height_total_inches",
        "bdl_weight_pounds",
    ]

    # Work on a copy
    df = df.copy()

    feature_cols: List[str] = [c for c in candidate_features if c in df.columns]

    # Encode positions:
    #  - BRef per-game position
    #  - Balldontlie position (bdl_position) if present
    if "Pos_pg" in df.columns:
        pos_dummies = pd.get_dummies(df["Pos_pg"], prefix="pos_bref")
        df = pd.concat([df, pos_dummies], axis=1)
        feature_cols.extend(list(pos_dummies.columns))

    if "bdl_position" in df.columns:
        bdl_pos_dummies = pd.get_dummies(df["bdl_position"], prefix="pos_bdl")
        df = pd.concat([df, bdl_pos_dummies], axis=1)
        feature_cols.extend(list(bdl_pos_dummies.columns))

    # Only keep columns that actually exist
    feature_cols = [c for c in feature_cols if c in df.columns]

    if target not in df.columns:
        raise ValueError(f"Target column '{target}' not found in dataframe.")

    # Drop features that are too sparse (too many NaNs)
    dense_cols = []
    dropped_sparse = []
    for c in feature_cols:
        non_null_frac = df[c].notna().mean()
        if non_null_frac >= min_non_null_frac:
            dense_cols.append(c)
        else:
            dropped_sparse.append(c)

    feature_cols = dense_cols
    if dropped_sparse:
        print(f"Dropping {len(dropped_sparse)} sparse features (non-null < {min_non_null_frac:.0%}):")
        print("  " + ", ".join(dropped_sparse))

    # Build X and y
    X = df[feature_cols].copy()
    y = df[target].copy()

    # Drop rows with missing target
    mask_y = ~y.isna()
    X = X[mask_y]
    y = y[mask_y]

    # Impute remaining NaNs in features with column means
    for c in feature_cols:
        # Ensure numeric for modeling
        X[c] = pd.to_numeric(X[c], errors="coerce")
        mean_val = X[c].mean()
        X[c] = X[c].fillna(mean_val)

    # Final sanity: drop any row that is still NaN everywhere (should not happen)
    mask_valid = ~X.isna().any(axis=1)
    X = X[mask_valid]
    y = y[mask_valid]

    print(f"Modeling with {X.shape[0]} players and {X.shape[1]} features.")
    return X, y, feature_cols


def run_models(df: pd.DataFrame, results_dir: str = RESULTS_DIR) -> pd.DataFrame:
    """
    Train several models and evaluate with 5-fold CV (MAE and R²).
    Save a CSV of summary metrics in results_dir.
    """
    _ensure_dir(results_dir)

    X, y, feature_cols = get_feature_target(df, target="salary_million")

    # Guard: need at least as many samples as CV splits
    if X.shape[0] < 5:
        print(f"Not enough samples for 5-fold CV (n_samples={X.shape[0]}). Aborting modeling.")
        return pd.DataFrame()

    models: Dict[str, object] = {
        "OLS": LinearRegression(),
        "Ridge": Ridge(alpha=10.0),
        "Lasso": Lasso(alpha=0.01, max_iter=10000),
        "GBM": GradientBoostingRegressor(random_state=42),
    }

    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    rows = []

    for name, model in models.items():
        print(f"\n=== {name} ===")
        cv_results = cross_validate(
            model,
            X,
            y,
            cv=cv,
            scoring=("neg_mean_absolute_error", "r2"),
            return_train_score=False,
        )
        mae = -cv_results["test_neg_mean_absolute_error"].mean()
        r2 = cv_results["test_r2"].mean()

        print(f"MAE (5-fold): {mae:.2f}")
        print(f"R² (5-fold): {r2:.3f}")

        rows.append({"model": name, "mae": mae, "r2": r2})

    results_df = pd.DataFrame(rows)
    results_path = os.path.join(results_dir, "model_comparison.csv")
    results_df.to_csv(results_path, index=False)
    print(f"\nSaved model comparison to {results_path}")

    # Choose best model by MAE
    best_model_name = results_df.sort_values("mae").iloc[0]["model"]
    print(f"\nBest model by MAE: {best_model_name}")
    best_model = models[best_model_name]
    best_model.fit(X, y)

    # Feature importance / coefficients
    if hasattr(best_model, "coef_"):
        coef = best_model.coef_
        imp_df = pd.DataFrame({"feature": feature_cols, "importance": coef})
    elif hasattr(best_model, "feature_importances_"):
        coef = best_model.feature_importances_
        imp_df = pd.DataFrame({"feature": feature_cols, "importance": coef})
    else:
        imp_df = pd.DataFrame({"feature": feature_cols, "importance": np.nan})

    imp_df = imp_df.sort_values("importance", key=lambda x: np.abs(x), ascending=False)
    imp_path = os.path.join(results_dir, f"{best_model_name}_feature_importance.csv")
    imp_df.to_csv(imp_path, index=False)
    print(f"Saved feature importances to {imp_path}")

    # Plot top features
    top_k = 20
    plot_df = imp_df.head(top_k)
    plt.figure(figsize=(10, 6))
    sns.barplot(data=plot_df, x="importance", y="feature")
    plt.title(f"Top {top_k} Feature Importance - {best_model_name}")
    plt.tight_layout()
    fi_png = os.path.join(results_dir, f"{best_model_name}_feature_importance.png")
    plt.savefig(fi_png)
    plt.close()
    print(f"Saved feature importance plot to {fi_png}")

    # Diagnostics
    y_pred = best_model.predict(X)
    _plot_diagnostics(df.loc[X.index], y, y_pred, results_dir)

    return results_df


def _plot_diagnostics(df_subset: pd.DataFrame, y_true: pd.Series, y_pred: np.ndarray, results_dir: str) -> None:
    # Predicted vs Actual
    plt.figure(figsize=(6, 6))
    plt.scatter(y_true, y_pred, alpha=0.6)
    lims = [min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())]
    plt.plot(lims, lims, "k--", linewidth=1)
    plt.xlabel("Actual Salary (million USD)")
    plt.ylabel("Predicted Salary (million USD)")
    plt.title("Predicted vs Actual Salary")
    plt.tight_layout()
    path = os.path.join(results_dir, "pred_vs_actual_salary.png")
    plt.savefig(path)
    plt.close()
    print(f"Saved {path}")

    # Residuals by position (BRef)
    residuals = y_true - y_pred
    if "Pos_pg" in df_subset.columns:
        plt.figure(figsize=(8, 4))
        sns.boxplot(x=df_subset["Pos_pg"], y=residuals)
        plt.axhline(0, color="k", linestyle="--", linewidth=1)
        plt.xlabel("Position (BRef)")
        plt.ylabel("Residual (Actual - Predicted, million USD)")
        plt.title("Residuals by Position (BRef)")
        plt.tight_layout()
        path = os.path.join(results_dir, "residuals_by_position_bref.png")
        plt.savefig(path)
        plt.close()
        print(f"Saved {path}")
