"""
Vieninga 5 dalių stratifikuotos kryžminės validacijos eksperimentų sistema.

Palygina:
  1. PyTorch neuroninius tinklus (Mažas, Vidutinis, Didelis) be vaizdų ir su vaizdais (dėmesio telkimas)
  2. Tiesinę regresiją (Ridge), Atsitiktinį mišką (RF), Gradientinį stiprinimą (HGBR / LightGBM)
     be vaizdų ir su prižiūrimu vaizdų požymiu (Ridge-OOF)
  3. Vaizdų pateikimo palyginimą (Be vaizdų vs. PCA-16 vs. Ridge-OOF)

Visos metrikos (MAE, RMSE, Log-skalės R²) ir grafikai išvedami lietuvių kalba.
Testavimo rinkinys (testing_data.csv) čia NENAUDOJAMAS.

Pavyzdžiai:
    python experiments.py --suite all
    python experiments.py --suite nn --epochs 60
    python experiments.py --suite all --encoder siglip-base --emb-dir /kaggle/input/embs
    python experiments.py --suite all --fast
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ml.config import (
    ARTIFACTS_DIR,
    DEFAULT_EMB_DIR,
    DEFAULT_PCA_COMPONENTS,
    DEFAULT_TRAIN_CSV,
    ENCODER_SPECS,
    N_SPLITS,
    PLOTS_DIR,
    RANDOM_STATE,
)
from ml.embeddings import PropertyEmbeddingStore, load_cached_embeddings
from ml.features import (
    ContinuousOnlyScaler,
    OOFImageRidgeExtractor,
    PCAImageExtractor,
    get_tabular_columns,
)
from ml.metrics import (
    aggregate_fold_metrics,
    compute_metrics,
    format_metrics_line,
    make_stratified_folds,
)
from ml.models import (
    HAS_LIGHTGBM,
    NN_ARCHS,
    TABULAR_MODEL_LABELS,
    build_nn_estimator,
    build_tabular_estimator,
)
from ml.plotting import plot_grouped_comparison, plot_image_method_ablation

F_TAB = "Tik lenteliniai"
F_IMG = "Lenteliniai + Vaizdai"


def _run_tabular_cv(
    df: pd.DataFrame,
    tab_cols: list[str],
    folds: list[tuple[np.ndarray, np.ndarray]],
    model_key: str,
    store: PropertyEmbeddingStore,
    img_mode: str,
    fast: bool,
) -> dict:
    """Vykdo 5 dalių CV pasirinktam lenteliniam modeliui (be vaizdų, PCA arba Ridge-OOF)."""
    fold_metrics = []
    for tr_idx, va_idx in folds:
        tr, va = df.iloc[tr_idx], df.iloc[va_idx]
        y_tr = tr["logPrice"].to_numpy(dtype=np.float64)
        y_va_eur = va["Price"].to_numpy(dtype=np.float64)

        X_tr = tr[tab_cols].copy()
        X_va = va[tab_cols].copy()

        if img_mode == "ridge_oof":
            ext = OOFImageRidgeExtractor(random_state=RANDOM_STATE)
            img_tr = ext.fit_transform_train(tr["Reference"], y_tr, store.mean_emb)
            img_va = ext.transform(va["Reference"], store.mean_emb)
            X_tr = pd.concat([X_tr, img_tr], axis=1)
            X_va = pd.concat([X_va, img_va], axis=1)
        elif img_mode == "pca":
            ext = PCAImageExtractor(n_components=DEFAULT_PCA_COMPONENTS, random_state=RANDOM_STATE)
            img_tr = ext.fit_transform_train(tr["Reference"], y_tr, store.mean_emb)
            img_va = ext.transform(va["Reference"], store.mean_emb)
            X_tr = pd.concat([X_tr, img_tr], axis=1)
            X_va = pd.concat([X_va, img_va], axis=1)

        if model_key == "ridge":
            cont_cols = ["Bedrooms", "Bathrooms", "Indoor surface area", "Outdoor surface area"]
            if img_mode == "ridge_oof":
                cont_cols.append("img_ridge_log_price")
            elif img_mode == "pca":
                cont_cols.extend([f"img_{i}" for i in range(DEFAULT_PCA_COMPONENTS)])
            scaler = ContinuousOnlyScaler(continuous_cols=cont_cols)
            X_tr_arr = scaler.fit_transform(X_tr)
            X_va_arr = scaler.transform(X_va)
            model = build_tabular_estimator(model_key, fast=fast)
            model.fit(X_tr_arr, y_tr)
            pred_log = model.predict(X_va_arr)
        elif model_key == "lgbm":
            model = build_tabular_estimator(model_key, fast=fast)
            model.fit(X_tr.to_numpy(dtype=np.float32), y_tr)
            pred_log = model.predict(X_va.to_numpy(dtype=np.float32))
        else:
            model = build_tabular_estimator(model_key, fast=fast)
            model.fit(X_tr, y_tr)
            pred_log = model.predict(X_va)

        fold_metrics.append(compute_metrics(y_va_eur, pred_log))

    return aggregate_fold_metrics(fold_metrics)


def _run_nn_cv(
    df: pd.DataFrame,
    tab_cols: list[str],
    folds: list[tuple[np.ndarray, np.ndarray]],
    nn_key: str,
    store: PropertyEmbeddingStore,
    use_images: bool,
    epochs: int,
    patience: int,
    batch_size: int,
) -> dict:
    """Vykdo 5 dalių CV PyTorch neuroniniam tinklui (su dėmesio telkimu arba be vaizdų)."""
    fold_metrics = []
    all_bags = store.get_bags(df["Reference"]) if use_images else None

    for tr_idx, va_idx in folds:
        tr, va = df.iloc[tr_idx], df.iloc[va_idx]
        y_tr = tr["logPrice"].to_numpy(dtype=np.float32)
        y_va_log = va["logPrice"].to_numpy(dtype=np.float32)
        y_va_eur = va["Price"].to_numpy(dtype=np.float64)

        scaler = ContinuousOnlyScaler()
        X_tr = scaler.fit_transform(tr[tab_cols])
        X_va = scaler.transform(va[tab_cols])

        tr_bags = [all_bags[i] for i in tr_idx] if use_images else None
        va_bags = [all_bags[i] for i in va_idx] if use_images else None

        nn_model = build_nn_estimator(
            nn_key=nn_key,
            use_images=use_images,
            epochs=epochs,
            patience=patience,
            batch_size=batch_size,
        )
        nn_model.fit(
            X_tr, y_tr, img_bags=tr_bags,
            val_X_tab=X_va, val_y_log=y_va_log, val_img_bags=va_bags,
        )
        pred_log = nn_model.predict(X_va, img_bags=va_bags)
        fold_metrics.append(compute_metrics(y_va_eur, pred_log))

    return aggregate_fold_metrics(fold_metrics)


def main():
    parser = argparse.ArgumentParser(
        description="Vykdo 5 dalių stratifikuotos CV eksperimentus ir sukuria lietuviškus palyginimo grafikus."
    )
    parser.add_argument(
        "--suite",
        choices=["all", "nn", "tabular", "image_ablation"],
        default="all",
        help="Kurį eksperimentų rinkinį vykdyti.",
    )
    parser.add_argument("--train-csv", type=Path, default=DEFAULT_TRAIN_CSV)
    parser.add_argument("--emb-dir", type=Path, default=DEFAULT_EMB_DIR)
    parser.add_argument(
        "--encoder",
        choices=list(ENCODER_SPECS.keys()),
        default="clip-vit-b32",
    )
    parser.add_argument("--out-dir", type=Path, default=ARTIFACTS_DIR)
    parser.add_argument("--n-splits", type=int, default=N_SPLITS)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--fast", action="store_true", help="Greitas bandomasis režimas (mažiau epochų/medžių).")
    args = parser.parse_args()

    epochs = min(args.epochs, 12) if args.fast else args.epochs
    patience = min(args.patience, 4) if args.fast else args.patience
    n_splits = args.n_splits
    plots_dir = Path(args.out_dir) / "plots" if args.out_dir != ARTIFACTS_DIR else PLOTS_DIR

    print(f"* Kraunami mokymo duomenys: {args.train_csv}")
    df = pd.read_csv(args.train_csv)
    df["Reference"] = df["Reference"].astype(str)
    df["logPrice"] = np.log1p(df["Price"])
    tab_cols = get_tabular_columns(df)

    enc_name = ENCODER_SPECS[args.encoder]["display_name"]
    print(f"* Kraunami kešuoti vaizdų įterpimai ({enc_name})...")
    embs, valid, img_df = load_cached_embeddings(args.emb_dir, args.encoder)
    store = PropertyEmbeddingStore(embs, valid, img_df)
    n_with_img = int(store.has_images_mask(df["Reference"]).sum())
    print(
        f"  Eilutės: {len(df):,} | Lenteliniai požymiai: {len(tab_cols)} | "
        f"Objektai su nuotraukomis: {n_with_img:,}/{len(df):,} | Įterpimo dim.: {store.embed_dim}"
    )

    folds = make_stratified_folds(df["Price"].to_numpy(), n_splits=n_splits, random_state=RANDOM_STATE)
    print(f"* Pradedama {n_splits} dalių stratifikuota kryžminė validacija...\n", flush=True)

    all_records = []
    nn_records = []
    ablation_records = []

    if args.suite in ("all", "nn"):
        print("=== 1. NEURONINIŲ TINKLŲ DYDŽIŲ PALYGINIMAS (PyTorch) ===")
        for nn_key, cfg in NN_ARCHS.items():
            for use_images, feat_label in [(False, F_TAB), (True, F_IMG)]:
                summary = _run_nn_cv(
                    df, tab_cols, folds, nn_key, store,
                    use_images=use_images, epochs=epochs,
                    patience=patience, batch_size=args.batch_size,
                )
                rec = {
                    "family": "nn",
                    "model_key": nn_key,
                    "model_label": cfg["display_name"],
                    "feature_label": feat_label,
                    "image_method": "attention" if use_images else "none",
                    "metrics": summary,
                }
                nn_records.append(rec)
                all_records.append(rec)
                print(f"  {cfg['display_name']:28s} | {feat_label:21s} -> {format_metrics_line(summary)}")

        plot_grouped_comparison(
            nn_records,
            title=f"Neuroninių tinklų dydžių palyginimas ({n_splits} dalių CV, {enc_name})",
            save_path=plots_dir / "nn_dydziu_palyginimas.png",
        )
        print(f"  -> Grafikas išsaugotas: {plots_dir / 'nn_dydziu_palyginimas.png'}\n")

    if args.suite in ("all", "tabular"):
        print("=== 2. TIESINĖS REGRESIJOS IR MEDŽIŲ MODELIŲ PALYGINIMAS ===")
        tab_keys = ["ridge", "rf", "hgbr"]
        if HAS_LIGHTGBM:
            tab_keys.append("lgbm")

        for m_key in tab_keys:
            m_label = TABULAR_MODEL_LABELS[m_key]
            for img_mode, feat_label in [("none", F_TAB), ("ridge_oof", F_IMG)]:
                summary = _run_tabular_cv(
                    df, tab_cols, folds, m_key, store, img_mode=img_mode, fast=args.fast
                )
                rec = {
                    "family": "tabular",
                    "model_key": m_key,
                    "model_label": m_label,
                    "feature_label": feat_label,
                    "image_method": img_mode,
                    "metrics": summary,
                }
                all_records.append(rec)
                print(f"  {m_label:28s} | {feat_label:21s} -> {format_metrics_line(summary)}")
        print()

    if args.suite == "all" and all_records:
        plot_grouped_comparison(
            all_records,
            title=f"Visų modelių palyginimas ({n_splits} dalių CV, {enc_name})",
            save_path=plots_dir / "cv_modeliu_palyginimas.png",
        )
        print(f"* Bendras grafikas išsaugotas: {plots_dir / 'cv_modeliu_palyginimas.png'}")

    if args.suite in ("all", "image_ablation"):
        print("\n=== 3. VAIZDŲ PATEIKIMO BŪDŲ PALYGINIMAS (Be vaizdų vs. PCA-16 vs. Ridge-OOF) ===")
        for m_key in ("ridge", "hgbr"):
            m_label = TABULAR_MODEL_LABELS[m_key]
            for img_mode, feat_label in [
                ("none", "Be vaizdų"),
                ("pca", f"PCA-{DEFAULT_PCA_COMPONENTS}"),
                ("ridge_oof", "Ridge-OOF"),
            ]:
                summary = _run_tabular_cv(
                    df, tab_cols, folds, m_key, store, img_mode=img_mode, fast=args.fast
                )
                rec = {
                    "family": "ablation",
                    "model_key": m_key,
                    "model_label": m_label,
                    "feature_label": feat_label,
                    "image_method": img_mode,
                    "metrics": summary,
                }
                ablation_records.append(rec)
                print(f"  {m_label:28s} | {feat_label:12s} -> {format_metrics_line(summary)}")

        plot_image_method_ablation(
            ablation_records,
            title=f"Vaizdų požymių metodų palyginimas ({n_splits} dalių CV, {enc_name})",
            save_path=plots_dir / "vaizdu_metodu_palyginimas.png",
        )
        print(f"  -> Grafikas išsaugotas: {plots_dir / 'vaizdu_metodu_palyginimas.png'}")

    out_json = Path(args.out_dir) / f"cv_results_{args.encoder}.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "encoder": args.encoder,
        "n_splits": n_splits,
        "fast": args.fast,
        "results": all_records,
        "image_ablation": ablation_records,
    }
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n* Rezultatai išsaugoti: {out_json}")


if __name__ == "__main__":
    main()
