"""Vertinimo metrikos (MAE, RMSE, log-skalės R²) ir stratifikuota kryžminė validacija."""
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import StratifiedKFold

# Saugios log1p(Price) ribos, kad expm1 neperpildytų float64 (~€1.2B max)
LOG_PRICE_MIN = 0.0
LOG_PRICE_MAX = 21.0


def safe_expm1(y_pred_log: np.ndarray) -> np.ndarray:
    """Saugiai konvertuoja log1p prognozes atgal į EUR."""
    clipped = np.clip(np.asarray(y_pred_log, dtype=np.float64), LOG_PRICE_MIN, LOG_PRICE_MAX)
    return np.expm1(clipped)


def compute_metrics(y_true_eur: np.ndarray, y_pred_log: np.ndarray) -> dict:
    """Apskaičiuoja MAE (EUR), RMSE (EUR) ir log-skalės R²."""
    y_true_eur = np.asarray(y_true_eur, dtype=np.float64)
    y_pred_log = np.clip(np.asarray(y_pred_log, dtype=np.float64), LOG_PRICE_MIN, LOG_PRICE_MAX)

    y_true_log = np.log1p(y_true_eur)
    y_pred_eur = np.expm1(y_pred_log)

    return {
        "mae": float(mean_absolute_error(y_true_eur, y_pred_eur)),
        "rmse": float(root_mean_squared_error(y_true_eur, y_pred_eur)),
        "log_r2": float(r2_score(y_true_log, y_pred_log)),
    }


def make_stratified_folds(
    y_eur: np.ndarray,
    n_splits: int = 5,
    n_bins: int = 10,
    random_state: int = 0,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Sukuria deterministinius stratifikuotus CV padalijimus pagal log1p(Price) kvantilius."""
    y_log = np.log1p(np.asarray(y_eur, dtype=np.float64))
    bins = pd.qcut(y_log, q=n_bins, labels=False, duplicates="drop")
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    return list(skf.split(np.zeros(len(y_eur)), bins))


def aggregate_fold_metrics(fold_results: list[dict]) -> dict:
    """Apibendrina CV dalių metrikas (vidurkis ir standartinis nuokrypis)."""
    summary = {}
    for key in ("mae", "rmse", "log_r2"):
        vals = [r[key] for r in fold_results]
        summary[key] = {
            "mean": float(np.mean(vals)),
            "std": float(np.std(vals)),
            "folds": [float(v) for v in vals],
        }
    return summary


def format_metrics_line(summary: dict) -> str:
    """Formatuoja CV suvestinę lietuvių kalba."""
    mae_m, mae_s = summary["mae"]["mean"], summary["mae"]["std"]
    rmse_m, rmse_s = summary["rmse"]["mean"], summary["rmse"]["std"]
    r2_m, r2_s = summary["log_r2"]["mean"], summary["log_r2"]["std"]
    return (
        f"MAE: {mae_m:>10,.0f} ± {mae_s:>7,.0f} EUR | "
        f"RMSE: {rmse_m:>11,.0f} ± {rmse_s:>9,.0f} EUR | "
        f"Log R²: {r2_m:.4f} ± {r2_s:.4f}"
    )
