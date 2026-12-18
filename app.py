"""
Paleidimas:
    pip install -r requirements.txt
    python -m pip install tqdm
    python app.py runserver   
    http://127.0.0.1:8000
"""
import os
import sys
from pathlib import Path

import django
from django.conf import settings

BASE_DIR = Path(__file__).resolve().parent
sys.argv[0] = str(BASE_DIR / "app.py")   # kad serverio perkrovimas veiktų po chdir
os.chdir(BASE_DIR)                       # keliai skaičiuojami nuo šio aplanko
sys.path.insert(0, str(BASE_DIR))        # kad veiktų "import inference"

settings.configure(
    DEBUG=True,
    SECRET_KEY="pakeiskite-si-rakta",
    ALLOWED_HOSTS=["*"],
    ROOT_URLCONF=__name__,
    MIDDLEWARE=["django.middleware.csrf.CsrfViewMiddleware"],
    TEMPLATES=[{
        "BACKEND": "django.template.backends.django.DjangoTemplates",
        "DIRS": [BASE_DIR / "templates"],
    }],
    LANGUAGE_CODE="lt",
    USE_I18N=True,
    DATA_UPLOAD_MAX_MEMORY_SIZE=30 * 1024 * 1024,
)
django.setup()

import joblib
import pandas as pd
from django import forms
from django.http import JsonResponse
from django.shortcuts import render
from django.urls import path
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

from inference import predict as model_predict


# =====================================================================
# 1. MODELIS
# =====================================================================
MODEL_FILE = BASE_DIR / "model.joblib"
CLIP_NAME = "openai/clip-vit-base-patch32"

# prepare.py šių failų ieško šalia savęs
for name in ["training_data.csv", "training_params.json", "properties.csv"]:
    if not (BASE_DIR / name).exists():
        print(f"[!] Trūksta {name} – be jo prognozė neveiks (paleiskite cleaning.py).")

bundle = joblib.load(MODEL_FILE)
RANDOM_FOREST = bundle["model"]
PCA = bundle["pca"]
print(f"[OK] Modelis užkrautas: {MODEL_FILE.name}")

# CLIP užkraunamas vieną kartą (inference.py kitaip krautų jį kiekvienai užklausai)
CLIP_MODEL = CLIPModel.from_pretrained(CLIP_NAME).half().to("cpu").eval()
CLIP_PROC = CLIPProcessor.from_pretrained(CLIP_NAME)
print(f"[OK] CLIP užkrautas: {CLIP_NAME}")


def predict_price(data, photos):
    record = {
        "Location": data["location"],
        "Property type": data["type"],
        "Bedrooms": data["bedrooms"],
        "Bathrooms": data["bathrooms"],
        "Indoor surface area": data["indoor"],
        "Outdoor surface area": data["outdoor"],
        "Features": data["features"],
    }
    return float(model_predict(record, RANDOM_FOREST, PCA, images=photos or None,
                               clip_model=CLIP_MODEL, clip_proc=CLIP_PROC))


# =====================================================================
# 2. SĄRAŠAI ANKETAI (iš properties.csv)
# =====================================================================
CSV_FILE = BASE_DIR / "properties.csv"
if not CSV_FILE.exists():
    CSV_FILE = BASE_DIR / "data" / "properties.csv"

_csv = pd.read_csv(CSV_FILE, header=None, usecols=[1, 3, 8], names=["Location", "Title", "Features"])

LOCATIONS = sorted(_csv["Location"].dropna().unique())

# "3 Bedroom Apartment" -> "Apartment" (kaip cleaning.py)
_types = (_csv["Title"].str.replace(r"^\d+\s+Bedroom\s+", "", regex=True)
                       .str.replace(r"^\d+\s+", "", regex=True))
PROPERTY_TYPES = _types.value_counts().index.tolist()   # dažniausi pirmi

_features = _csv["Features"].dropna().str.split("|").explode().str.strip()
FEATURES = sorted(set(_features[_features != ""]))

del _csv, _types, _features


# =====================================================================
# 3. PUSLAPIAI
# =====================================================================
class PropertyForm(forms.Form):
    location = forms.ChoiceField(choices=[(l, l) for l in LOCATIONS])
    type = forms.ChoiceField(choices=[(t, t) for t in PROPERTY_TYPES])
    bedrooms = forms.IntegerField(min_value=0, max_value=50, required=False)
    bathrooms = forms.IntegerField(min_value=0, max_value=50, required=False)
    indoor = forms.FloatField(min_value=0, required=False)
    outdoor = forms.FloatField(min_value=0, required=False)
    features = forms.MultipleChoiceField(choices=[(f, f) for f in FEATURES], required=False)


def index(request):
    return render(request, "index.html", {
        "active": "index",
        "locations": LOCATIONS,
        "types": PROPERTY_TYPES,
        "features": FEATURES,
    })


def predict(request):
    if request.method != "POST":
        return JsonResponse({"ok": False}, status=405)

    form = PropertyForm(request.POST)
    if not form.is_valid():
        return JsonResponse({"ok": False, "errors": form.errors}, status=400)

    photos = []
    for f in request.FILES.getlist("photos"):
        try:
            img = Image.open(f)
            img.load()
            photos.append(img)
        except Exception:
            pass

    try:
        price = predict_price(form.cleaned_data, photos)
    except Exception as e:
        return JsonResponse({"ok": False, "errors": {"Modelis": [str(e)]}}, status=500)

    return JsonResponse({"ok": True, "price": round(price, -3), "n_photos": len(photos)})


def about(request):
    return render(request, "apie.html", {"active": "about"})


urlpatterns = [
    path("", index),
    path("predict/", predict),
    path("apie/", about),
]


if __name__ == "__main__":
    from django.core.management import execute_from_command_line
    execute_from_command_line(sys.argv)
