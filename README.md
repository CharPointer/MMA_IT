# MMA_IT — Nekilnojamojo turto kainos regresija (Pietų Ispanija)

Universitetinis mašininio mokymo projektas (KTU), prognozuojantis nekilnojamojo turto kainas pagal lentelinius duomenis ir objektų nuotraukas.

## Projekto struktūra

```text
MMA_IT/
├── cleaning.py             # Duomenų valymas ir padalijimas į train/test
├── prepare.py              # Vieno įrašo paruošimas prognozavimui
├── inference.py            # Universalus prognozavimo sluoksnis (PricePredictor + app.py sąsaja)
├── extract_embeddings.py   # Visų (train + test) nuotraukų įterpimų išskyrimas (CLIP / SigLIP / DINOv2)
├── experiments.py          # 5 dalių stratifikuotos CV eksperimentai ir lietuviški grafikai
├── train.py                # Galutinio modelio mokymas ant viso training_data.csv ir išsaugojimas
├── evaluate.py             # Galutinis modelio įvertinimas ant testing_data.csv
├── app.py                  # Django žiniatinklio sąsaja
├── templates/              # HTML šablonai
└── ml/                     # Modeliavimo paketas (metrikos, NN, požymiai, grafikai)
```

## Darbo eiga (lokaliai ir Kaggle)

### 1. Duomenų paruošimas
```bash
python cleaning.py
```

### 2. Vaizdų įterpimų išskyrimas (rekomenduojama vykdyti Kaggle GPU aplinkoje)
Išskiria įterpimus tiek `training_data.csv`, tiek `testing_data.csv` objektams:
```bash
python extract_embeddings.py --encoder clip-vit-b32
# arba kiti koduotojai:
python extract_embeddings.py --encoder siglip-base
python extract_embeddings.py --encoder dinov2-base
```

### 3. Kryžminės validacijos eksperimentai ir grafikai (MAE, RMSE, Log-skalės R²)
```bash
python experiments.py --suite all --encoder clip-vit-b32
# Atskiri rinkiniai: --suite nn | --suite tabular | --suite image_ablation
# Greitas patikrinimas: --fast
```
Rezultatai ir lietuviški grafikai išsaugomi aplanke `artifacts/plots/`.

### 4. Galutinio modelio mokymas ir eksportavimas svetainei
```bash
python train.py --model hgbr --img-mode ridge_oof --encoder clip-vit-b32 --export-app-bundle
# arba multimodalinis PyTorch neuroninis tinklas:
python train.py --model nn_medium --img-mode attention --encoder siglip-base --export-app-bundle
```

### 5. Galutinis vertinimas testavimo rinkinyje (`testing_data.csv`)
```bash
python evaluate.py --model-path artifacts/best_model.joblib
```

### 6. Žiniatinklio programos paleidimas
```bash
python app.py runserver --noreload
```
