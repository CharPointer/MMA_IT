"""Lietuviškų eksperimentų palyginimo grafikų generavimas (MAE, RMSE, Log-skalės R²)."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

COLOR_TAB = "#FF8400"
COLOR_IMG = "#FF0000"
COLOR_ALT = "#DD8452"
COLOR_PUR = "#8172B3"

METRIC_SPECS = [
    ("mae", "MAE (EUR)"),
    ("rmse", "RMSE (EUR)"),
    ("log_r2", "Log-skalės R²"),
]


def _setup_style():
    plt.rcParams.update({
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.35,
        "grid.linestyle": "--",
        "font.size": 10,
    })


def _fmt_metric(m_key: str, val: float) -> str:
    if m_key == "log_r2":
        return f"{val:.3f}"
    if val >= 1_000_000:
        return f"{val / 1_000_000:.2f}M"
    return f"{val / 1_000:.0f}k"


def plot_grouped_comparison(
    records: list[dict],
    title: str,
    save_path: Path,
    group_labels: tuple[str, str] = ("Tik lenteliniai", "Lenteliniai + Vaizdai"),
):
    """
    Sugrupuotas 3 panelių grafikas (MAE, RMSE, Log-skalės R²), lyginantis
    kiekvieną modelį be vaizdų ir su vaizdais (su ± std paklaidų brūkšniais).
    """
    _setup_style()
    model_names = list(dict.fromkeys(r["model_label"] for r in records))
    lookup = {(r["model_label"], r["feature_label"]): r["metrics"] for r in records}

    x = np.arange(len(model_names))
    width = 0.38

    fig, axes = plt.subplots(1, 3, figsize=(18, 5.8))
    for ax, (m_key, ylabel) in zip(axes, METRIC_SPECS):
        ymax = 0.0
        for offset, feat_label, color in [
            (-width / 2, group_labels[0], COLOR_TAB),
            (width / 2, group_labels[1], COLOR_IMG),
        ]:
            means = [
                lookup[(m, feat_label)][m_key]["mean"] if (m, feat_label) in lookup else np.nan
                for m in model_names
            ]
            stds = [
                lookup[(m, feat_label)][m_key]["std"] if (m, feat_label) in lookup else 0.0
                for m in model_names
            ]
            bars = ax.bar(
                x + offset,
                means,
                width=width,
                yerr=stds,
                capsize=3.5,
                label=feat_label,
                color=color,
                alpha=0.88,
                edgecolor="black",
                linewidth=0.6,
            )
            for bar, val, sd in zip(bars, means, stds):
                if np.isnan(val):
                    continue
                top = val + sd
                ymax = max(ymax, top)
                ax.annotate(
                    _fmt_metric(m_key, val),
                    xy=(bar.get_x() + bar.get_width() / 2, top),
                    xytext=(0, 4),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=7.5,
                )

        ax.set_title(ylabel, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(model_names, rotation=24, ha="right")
        ax.set_axisbelow(True)
        if m_key == "log_r2":
            ymin = max(0.0, min(lookup[k][m_key]["mean"] for k in lookup) - 0.08)
            ax.set_ylim(ymin, min(1.03, max(1.0, ymax + 0.05)))
        else:
            ax.set_ylim(0, ymax * 1.15)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.94))
    fig.suptitle(title, fontsize=13, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.89])
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=160)
    plt.close(fig)


def plot_image_method_ablation(records: list[dict], title: str, save_path: Path):
    """Palygina skirtingus vaizdų pateikimo būdus (Be vaizdų vs. PCA-16 vs. Ridge-OOF)."""
    _setup_style()
    short_names = {
        "Tiesinė regresija (Ridge)": "Ridge",
        "Gradientinis stiprinimas (HGBR)": "HGBR",
        "Atsitiktinis miškas (RF)": "RF",
    }
    method_colors = {
        "none": COLOR_TAB,
        "pca": COLOR_ALT,
        "ridge_oof": COLOR_IMG,
        "attention": COLOR_PUR,
    }
    labels = [
        f"{short_names.get(r['model_label'], r['model_label'])}\n({r['feature_label']})"
        for r in records
    ]
    colors = [method_colors.get(r.get("image_method", "none"), COLOR_TAB) for r in records]
    x = np.arange(len(labels))

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.4))
    for ax, (m_key, ylabel) in zip(axes, METRIC_SPECS):
        means = [r["metrics"][m_key]["mean"] for r in records]
        stds = [r["metrics"][m_key]["std"] for r in records]
        bars = ax.bar(
            x, means, yerr=stds, capsize=4, color=colors, alpha=0.88,
            edgecolor="black", linewidth=0.6, width=0.56,
        )
        ymax = max(m + s for m, s in zip(means, stds))
        for bar, val, sd in zip(bars, means, stds):
            ax.annotate(
                _fmt_metric(m_key, val),
                xy=(bar.get_x() + bar.get_width() / 2, val + sd),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
            )
        ax.set_title(ylabel, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=0, ha="center", fontsize=8.5)
        ax.set_axisbelow(True)
        if m_key == "log_r2":
            ax.set_ylim(max(0.0, min(means) - 0.06), min(1.03, max(1.0, ymax + 0.05)))
        else:
            ax.set_ylim(0, ymax * 1.15)

    fig.suptitle(title, fontsize=13, fontweight="bold")
    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=160)
    plt.close(fig)


def plot_test_predictions(
    y_true_eur: np.ndarray,
    y_pred_log: np.ndarray,
    model_name: str,
    metrics: dict,
    save_path: Path,
):
    """Galutinio testavimo rinkinio grafikas: tikroji vs. prognozuota kaina (log skalėje) ir paklaidos."""
    _setup_style()
    y_true_log = np.log1p(y_true_eur)
    residuals = y_pred_log - y_true_log

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.2))

    ax1.scatter(y_true_log, y_pred_log, alpha=0.35, s=14, color=COLOR_TAB, edgecolors="none")
    lo = min(float(y_true_log.min()), float(y_pred_log.min()))
    hi = max(float(y_true_log.max()), float(y_pred_log.max()))
    ax1.plot([lo, hi], [lo, hi], color="#C44E52", linestyle="--", linewidth=1.6, label="Ideali prognozė")
    ax1.set_xlabel("Tikroji kaina: log(1 + EUR)")
    ax1.set_ylabel("Prognozuota kaina: log(1 + EUR)")
    ax1.set_title("Prognozės ir tikrosios kainos (log skalė)", fontweight="bold")
    ax1.legend(frameon=False)

    ax2.hist(residuals, bins=45, color=COLOR_IMG, alpha=0.82, edgecolor="black", linewidth=0.4)
    ax2.axvline(0.0, color="#C44E52", linestyle="--", linewidth=1.6)
    ax2.set_xlabel("Paklaida log skalėje: log(1 + ŷ) − log(1 + y)")
    ax2.set_ylabel("Objektų skaičius")
    ax2.set_title("Log-skalės paklaidų pasiskirstymas", fontweight="bold")

    subtitle = (
        f"{model_name} — Testavimo rinkinys | "
        f"MAE: {metrics['mae']:,.0f} EUR | "
        f"RMSE: {metrics['rmse']:,.0f} EUR | "
        f"Log R²: {metrics['log_r2']:.4f}"
    )
    fig.suptitle(subtitle, fontsize=12, fontweight="bold")
    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=160)
    plt.close(fig)
