"""
Galutinis išsaugoto modelio įvertinimas ant atidėto testavimo rinkinio (testing_data.csv).
Šį skriptą naudokite tik pasirinkę geriausią modelį pagal kryžminės validacijos rezultatus.

Pavyzdys:
    python evaluate.py --model-path artifacts/best_model.joblib
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from inference import PricePredictor
from ml.config import (
    ARTIFACTS_DIR,
    DEFAULT_EMB_DIR,
    DEFAULT_TEST_CSV,
    ENCODER_SPECS,
    PLOTS_DIR,
)
from ml.embeddings import PropertyEmbeddingStore, load_cached_embeddings
from ml.metrics import compute_metrics
from ml.plotting import plot_test_predictions


def main():
    parser = argparse.ArgumentParser(
        description="Įvertina išsaugotą modelį ant galutinio testavimo rinkinio (testing_data.csv)."
    )
    parser.add_argument("--model-path", type=Path, default=ARTIFACTS_DIR / "best_model.joblib")
    parser.add_argument("--test-csv", type=Path, default=DEFAULT_TEST_CSV)
    parser.add_argument("--emb-dir", type=Path, default=DEFAULT_EMB_DIR)
    parser.add_argument("--out-dir", type=Path, default=ARTIFACTS_DIR)
    args = parser.parse_args()

    print(f"* Įkeliamas modelis: {args.model_path}")
    predictor = PricePredictor.load(args.model_path)
    print(
        f"  Modelis: {predictor.model_label} | Vaizdų metodas: {predictor.image_method} | "
        f"Koduotojas: {ENCODER_SPECS.get(predictor.encoder_key, {}).get('display_name', predictor.encoder_key)}"
    )

    print(f"* Kraunamas testavimo rinkinys: {args.test_csv}")
    test_df = pd.read_csv(args.test_csv)
    test_df["Reference"] = test_df["Reference"].astype(str)

    store = None
    if predictor.image_method != "none":
        embs, valid, img_df = load_cached_embeddings(args.emb_dir, predictor.encoder_key)
        store = PropertyEmbeddingStore(embs, valid, img_df)
        n_match = int(store.has_images_mask(test_df["Reference"]).sum())
        print(f"  Testavimo objektai su kešuotomis nuotraukomis: {n_match:,}/{len(test_df):,}")
        if n_match == 0:
            print(
                "  [!] ĮSPĖJIMAS: testavimo rinkiniui nerasta nė vieno kešuoto vaizdo įterpimo! "
                f"Paleiskite: python extract_embeddings.py --encoder {predictor.encoder_key}"
            )

    pred_log = predictor.predict_log_dataframe(test_df, store=store)
    y_true_eur = test_df["Price"].to_numpy(dtype=np.float64)
    metrics = compute_metrics(y_true_eur, pred_log)

    print("\n=== GALUTINIAI TESTAVIMO REZULTATAI ===")
    print(f"  MAE (EUR):      {metrics['mae']:>12,.0f} EUR")
    print(f"  RMSE (EUR):     {metrics['rmse']:>12,.0f} EUR")
    print(f"  Log-skalės R²:  {metrics['log_r2']:>12.4f}")

    out_dir = Path(args.out_dir)
    plots_dir = out_dir / "plots" if out_dir != ARTIFACTS_DIR else PLOTS_DIR
    plot_path = plots_dir / "test_prognozes_vs_tikros.png"
    plot_test_predictions(
        y_true_eur,
        pred_log,
        model_name=f"{predictor.model_label} ({predictor.image_method})",
        metrics=metrics,
        save_path=plot_path,
    )
    print(f"* Grafikas išsaugotas: {plot_path}")

    out_json = out_dir / "test_results.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(
        json.dumps(
            {
                "model_path": str(args.model_path),
                "model_key": predictor.model_key,
                "model_label": predictor.model_label,
                "image_method": predictor.image_method,
                "encoder_key": predictor.encoder_key,
                "n_test": len(test_df),
                "metrics": metrics,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"* Metrikos išsaugotos: {out_json}")


if __name__ == "__main__":
    main()
